/* Terrain + recovery expert switching of the RBR1MIX models. See policy_switch.h. */
#include "policy_switch.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#define TICK_S 0.01f
#define RAD_TO_DEG 57.29578f
#define LONG_AGO 500                    /* expert_ticks at the start */
#define SELECTOR_MIN_TICKS 30           /* the selector may not leave recovery sooner */
#define MAX_FADE_TICKS 60

_Static_assert(sizeof(policy_switch_selector_t) == 25284 * sizeof(float), "file layout");

typedef struct {
    float pitch, roll, pitch_rate;      /* deg, deg/s */
    float lean, ahead;                  /* deg; 180 when upside down */
} attitude_t;

static int ticks(float seconds)
{
    return (int)(seconds * 100 + 0.5f);
}

bool policy_switch_has_selector(unsigned count)
{
    return count == 15 || count == 18;
}

bool policy_switch_init(policy_switch_t *s, const float *values, unsigned count)
{
    enum { SHORT = 14, FULL = sizeof(s->p) / sizeof(float) };
    unsigned n = policy_switch_has_selector(count) ? count - 1 : count;
    *s = (policy_switch_t){0};
    if ((n != SHORT && n != FULL) || (n != count && values[n] != SELECTOR_MIX_IN))
        return false;
    s->p.gate = (policy_gate_params_t){10, 35, 0.55f};
    for (int i = 0; i < 2 * POLICY_SWITCH_ACTIONS; ++i) {
        s->low[i / POLICY_SWITCH_ACTIONS][i % POLICY_SWITCH_ACTIONS] = -1;
        s->high[i / POLICY_SWITCH_ACTIONS][i % POLICY_SWITCH_ACTIONS] = 1;
    }
    memcpy(&s->p, values, n * sizeof(*values));
    policy_switch_reset(s);
    return policy_gate_valid(&s->p.gate);
}

/* The command arrives ramped: this ramp only smooths the start after the stick was locked, so it takes the faster rate. */
void policy_switch_limits(policy_switch_t *s, const speed_limits_t *limits)
{
    s->p.slew_vx = (float)fmax(limits->accel_vx, limits->decel_vx);
    s->p.slew_wz = (float)limits->accel_wz;
}

bool policy_switch_read_selector(policy_switch_t *s, FILE *file)
{
    s->selector = malloc(sizeof(*s->selector));
    if (!s->selector || fread(s->selector, sizeof(*s->selector), 1, file) != 1)
        return false;
    const float *v = s->selector->mean;
    for (size_t i = 0; i < sizeof(*s->selector) / sizeof(*v); ++i)
        if (!isfinite(v[i]))
            return false;
    return true;
}

void policy_switch_close(policy_switch_t *s)
{
    free(s->selector);
    s->selector = NULL;
}

void policy_switch_reset(policy_switch_t *s)
{
    policy_switch_t start = {.p = s->p, .selector = s->selector, .select = s->select, .select_user = s->select_user,
                             .gate.gz = -1, .expert_ticks = LONG_AGO, .fade_length = 1};
    memcpy(start.low, s->low, sizeof(s->low));
    memcpy(start.high, s->high, sizeof(s->high));
    *s = start;
}

static void ramp_command(policy_switch_t *s, const float *obs)
{
    if (s->locked) {
        s->vx = s->wz = 0;
        return;
    }
    float vx = obs[MIX_CMD_X] - s->vx, wz = obs[MIX_CMD_W] - s->wz;
    s->vx += s->p.slew_vx > 0 ? policy_mix_limit(vx, s->p.slew_vx * TICK_S) : vx;
    s->wz += s->p.slew_wz > 0 ? policy_mix_limit(wz, s->p.slew_wz * TICK_S) : wz;
}

static attitude_t attitude(const policy_switch_t *s, const float *obs)
{
    float gx = obs[MIX_GRAV], gy = obs[MIX_GRAV + 1];
    attitude_t a = {
        .pitch = atan2f(gx, sqrtf(fmaxf(1 - gx * gx, 0))) * RAD_TO_DEG,
        .roll = atan2f(gy, sqrtf(fmaxf(1 - gy * gy, 0))) * RAD_TO_DEG,
        .pitch_rate = obs[MIX_GYRO + 1] * RAD_TO_DEG,
    };
    a.lean = hypotf(a.pitch, a.roll);
    a.ahead = fabsf(a.pitch + s->p.ahead_s * a.pitch_rate);
    return a;
}

static int rule(const policy_switch_t *s, const float *obs, const attitude_t *a)
{
    const policy_switch_params_t *p = &s->p;
    bool falling = a->pitch * a->pitch_rate > 0;                    /* moving away from upright */
    if (s->expert == POLICY_EXPERT_TERRAIN) {
        float lean = s->gate.gz > 0 ? 180 : a->lean;
        return lean > p->trip_deg || (falling && a->ahead > p->ahead_deg);
    }
    bool back = s->expert_ticks >= ticks(p->min_recovery_s) && fabsf(obs[MIX_CMD_X]) <= p->max_stick && s->gate.on &&
                s->gate_ticks >= ticks(p->calm_s) &&
                fabsf(obs[MIX_ODOM_V]) < p->back_speed;
    return back ? POLICY_EXPERT_TERRAIN : POLICY_EXPERT_RECOVERY;
}

/* -1 (safe) .. 1. Terrain: how close to the rule's fall limits, 0 = on the limit. Recovery: 1 until the robot is
 * upright and slow, then falling with the time it stays so. */
static float risk(const policy_switch_t *s, const float *obs, const attitude_t *a)
{
    const policy_switch_params_t *p = &s->p;
    float r;
    if (s->expert == POLICY_EXPERT_TERRAIN) {
        float ahead = a->pitch * a->pitch_rate > 0 ? a->ahead / p->ahead_deg : 0;
        r = (fmaxf(a->lean / p->trip_deg, ahead) - 1) * 2;
    } else if (s->gate.on && fabsf(obs[MIX_ODOM_V]) < p->back_speed) {
        r = (p->calm_s * 100 - s->gate_ticks) / 50;
    } else {
        r = 1;
    }
    return policy_mix_limit(r, 1);
}

static void layer(const float *w, const float *b, const float *in, size_t width, float *out, size_t height, bool elu)
{
    for (size_t j = 0; j < height; ++j) {
        const float *row = w + j * width;
        float z = b[j];
        size_t i = 0;
#ifdef __ARM_NEON
        float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
        for (; i + 16 <= width; i += 16) {
            __builtin_prefetch(row + i + 64);
            s0 = vmlaq_f32(s0, vld1q_f32(row + i), vld1q_f32(in + i));
            s1 = vmlaq_f32(s1, vld1q_f32(row + i + 4), vld1q_f32(in + i + 4));
            s2 = vmlaq_f32(s2, vld1q_f32(row + i + 8), vld1q_f32(in + i + 8));
            s3 = vmlaq_f32(s3, vld1q_f32(row + i + 12), vld1q_f32(in + i + 12));
        }
        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        float32x2_t pair = vadd_f32(vget_low_f32(s0), vget_high_f32(s0));
        z += vget_lane_f32(vpadd_f32(pair, pair), 0);
#endif
        for (; i < width; ++i)
            z += row[i] * in[i];
        out[j] = elu && z < 0 ? expm1f(z) : z;
    }
}

static void selector_run(const policy_switch_selector_t *net, float x[SELECTOR_MIX_IN], float out[2])
{
    float h0[SELECTOR_MIX_H0], h1[SELECTOR_MIX_H1];
    for (size_t i = 0; i < SELECTOR_MIX_IN; ++i)
        x[i] = (x[i] - net->mean[i]) * net->scale[i];
    layer(net->w0[0], net->b0, x, SELECTOR_MIX_IN, h0, SELECTOR_MIX_H0, true);
    layer(net->w1[0], net->b1, h0, SELECTOR_MIX_H0, h1, SELECTOR_MIX_H1, true);
    layer(net->w2[0], net->b2, h1, SELECTOR_MIX_H1, out, 2, false);
}

static int select_expert(const policy_switch_t *s, const float *obs, const attitude_t *a, float *fade_change)
{
    float stick = s->locked ? obs[MIX_CMD_X] : s->vx, r = risk(s, obs, a);
    bool hold = s->expert == POLICY_EXPERT_RECOVERY &&
                (fabsf(stick) > s->p.max_stick || s->expert_ticks < SELECTOR_MIN_TICKS);

    float x[SELECTOR_MIX_IN], out[2];
    memcpy(x, s->history[POLICY_EXPERT_TERRAIN].frame, POLICY_MIX_STACK * sizeof(*x));
    memcpy(x + POLICY_MIX_STACK, obs + POLICY_MIX_STACK, (POLICY_MIX_OBS - POLICY_MIX_STACK) * sizeof(*x));
    float *extra = x + POLICY_MIX_OBS;
    memcpy(extra, s->history[POLICY_EXPERT_RECOVERY].frame[0] + MIX_ODOM_X, 4 * sizeof(*x));
    extra[4] = s->expert;
    extra[5] = fminf(s->expert_ticks / 100.0f, 5);
    extra[6] = fminf(s->gate_ticks / 100.0f, 2);
    extra[7] = r;
    extra[8] = s->locked;
    extra[9] = hold;
    extra[10] = stick * 0.5f;
    extra[11] = s->fade_left / 30;
    extra[12] = a->pitch / 30;
    extra[13] = a->ahead / 30;
    memcpy(extra + 14, s->last, sizeof(s->last));
    if (s->select)
        s->select(s->select_user, x, out);
    else
        selector_run(s->selector, x, out);

    *fade_change = out[1] * 0.2f;
    if (out[0] + r > 0 || hold)
        return POLICY_EXPERT_RECOVERY;
    /* never back to terrain before the robot is upright */
    return s->expert == POLICY_EXPERT_RECOVERY && !s->gate.on ? POLICY_EXPERT_RECOVERY : POLICY_EXPERT_TERRAIN;
}

static void update_lock(policy_switch_t *s, const float *obs)
{
    if (s->expert == POLICY_EXPERT_RECOVERY) {
        s->locked = true;
        s->released = false;
        return;
    }
    if (fabsf(obs[MIX_CMD_X]) < s->p.release_stick && fabsf(obs[MIX_CMD_W]) < s->p.release_stick)
        s->released = true;
    if (s->locked && !s->changed && s->released && s->p.release_s >= 0 && s->expert_ticks >= s->p.release_s * 100)
        s->locked = false;
}

int policy_switch_choose(policy_switch_t *s, const float obs[POLICY_MIX_OBS], float input[POLICY_MIX_OBS])
{
    float frame[POLICY_MIX_FRAME];
    policy_gate_gravity(&s->gate, obs);
    ramp_command(s, obs);

    if (s->expert == POLICY_EXPERT_RECOVERY)
        s->odom[POLICY_EXPERT_TERRAIN] = (policy_odom_t){0};
    policy_odom_step(&s->odom[POLICY_EXPERT_TERRAIN], obs, s->gate.gz, s->p.wheel_radius, s->vx, s->wz, frame);
    policy_history_push(&s->history[POLICY_EXPERT_TERRAIN], frame);

    policy_gate_update(&s->gate, &s->p.gate, obs, &s->odom[POLICY_EXPERT_RECOVERY]);
    s->gate_ticks = s->gate.on ? s->gate_ticks + 1 : 0;
    policy_odom_step(&s->odom[POLICY_EXPERT_RECOVERY], obs, s->gate.gz, s->p.wheel_radius, 0, 0, frame);
    policy_gate_push(&s->gate, &s->history[POLICY_EXPERT_RECOVERY], frame);

    attitude_t a = attitude(s, obs);
    float fade_change = 0;
    int next = s->selector || s->select ? select_expert(s, obs, &a, &fade_change) : rule(s, obs, &a);
    s->changed = next != s->expert;
    s->expert = next;
    update_lock(s, obs);
    if (s->changed) {
        float fade_s = next == POLICY_EXPERT_RECOVERY ? s->p.fade_go_s : s->p.fade_back_s;
        s->fade_length = s->fade_left = fminf(fmaxf((fade_s + fade_change) * 100, 1), MAX_FADE_TICKS);
        s->expert_ticks = 0;
    } else {
        s->fade_left = s->fade_left > 1 ? s->fade_left - 1 : 0;
        ++s->expert_ticks;
    }
    policy_mix_input(&s->history[next], obs, input);
    return next;
}

void policy_switch_blend(policy_switch_t *s, double actions[POLICY_SWITCH_ACTIONS])
{
    for (int i = 0; i < POLICY_SWITCH_ACTIONS; ++i) {
        float a = fminf(fmaxf((float)actions[i], s->low[s->expert][i]), s->high[s->expert][i]);
        if (s->changed)
            s->offset[i] = s->last[i] - a;
        s->last[i] = fminf(fmaxf(a + s->fade_left / s->fade_length * s->offset[i], fminf(s->low[0][i], s->low[1][i])),
                           fmaxf(s->high[0][i], s->high[1][i]));
        actions[i] = s->last[i];
    }
}
