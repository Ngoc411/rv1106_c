/* Upright gate, odometry and the drive-and-recover command filter of the RBR1MIX models. See policy_drive.h. */
#include "policy_drive.h"

#include <math.h>
#include <string.h>

#define TICK_S 0.01f
#define GATE_KEEP_GZ (-0.95105654f)     /* -cos 18 deg */
#define GATE_KEEP_RATE 1.5f
#define GATE_FADE 0.04f                 /* weight per tick */
#define COAST_TICKS 25                  /* gate on for longer than this: odom_v is faded in, use it */
#define STILL 1e-6f
#define TRIM_TICKS 50                   /* standing for longer than this: correct the tilt */
#define TRIM_TILT_SIN 0.14f             /* and leaning less than this (8 deg) */

float policy_mix_limit(float value, float bound)
{
    return value < -bound ? -bound : value > bound ? bound : value;
}

bool policy_gate_valid(const policy_gate_params_t *p)
{
    return p->deg >= 2 && p->deg <= 18 && p->ticks >= 1 && p->ticks <= 500 && p->rate > 0 && p->rate <= 1.5f;
}

void policy_gate_gravity(policy_gate_t *g, const float *obs)
{
    float gx = obs[MIX_GRAV], gy = obs[MIX_GRAV + 1], z2 = 1 - gx * gx - gy * gy;
    float size = z2 > 0 ? sqrtf(z2) : 0;
    float predicted = g->gz + (obs[MIX_GYRO + 1] * gx - obs[MIX_GYRO] * gy) * TICK_S;
    g->gz = predicted > 0 ? size : -size;
}

void policy_gate_update(policy_gate_t *g, const policy_gate_params_t *p, const float *obs, policy_odom_t *odom)
{
    float rate = hypotf(obs[MIX_GYRO], obs[MIX_GYRO + 1]);
    int ticks = (int)p->ticks;
    if (-g->gz < cosf(p->deg * (float)(M_PI / 180)) || rate >= p->rate)
        g->upright_ticks = 0;
    else if (g->upright_ticks < ticks)
        ++g->upright_ticks;
    bool was_on = g->on;
    g->on = g->upright_ticks >= ticks || (was_on && g->gz <= GATE_KEEP_GZ && rate < GATE_KEEP_RATE);
    if (!g->on) {
        g->weight = 0;
        odom->have_motion = false;
        odom->wheel_angle = odom->yaw = odom->yaw_ref = 0;
    } else {
        g->weight = fminf(g->weight + GATE_FADE, 1);
    }
    if (!g->on || !was_on)
        odom->have_odom = false;            /* the distance starts at 0 on this tick */
}

void policy_odom_step(policy_odom_t *o, const float *obs, float gz, float wheel_radius, float vx, float wz,
                      float frame[POLICY_MIX_FRAME])
{
    if (o->have_odom) {
        o->wheel_angle += o->wheel_speed * TICK_S;
        o->yaw += obs[MIX_GYRO + 2] * TICK_S;
    }
    o->wheel_speed = (obs[MIX_VEL + 4] + obs[MIX_VEL + 5]) * 0.5f;
    float x = wheel_radius * (o->wheel_angle + atan2f(obs[MIX_GRAV], -gz) -
                              (obs[MIX_POS] + obs[MIX_POS + 1]) * 0.5f +
                              (obs[MIX_POS + 2] + obs[MIX_POS + 3]) * 0.5f);
    if (!o->have_odom)
        o->origin = x;
    o->have_odom = true;
    x -= o->origin;

    if (o->have_motion)
        o->yaw_ref += o->previous_wz * TICK_S;
    bool stopped = fabsf(vx) < STILL;
    if (stopped && (!o->have_motion || fabsf(o->previous_vx) >= STILL))
        o->stop_origin = x;
    o->have_motion = true;
    o->previous_vx = vx;
    o->previous_wz = wz;

    memcpy(frame, obs, POLICY_MIX_FRAME * sizeof(*frame));
    frame[MIX_ODOM_X] = stopped ? x - o->stop_origin : 0;
    frame[MIX_SIN_YAW] = sinf(o->yaw - o->yaw_ref);
    frame[MIX_COS_YAW] = cosf(o->yaw - o->yaw_ref);
    frame[MIX_CMD_X] = vx;
    frame[MIX_CMD_W] = wz;
}

void policy_history_push(policy_history_t *h, const float frame[POLICY_MIX_FRAME])
{
    for (int f = POLICY_MIX_HISTORY - 1; f > 0; --f)
        memcpy(h->frame[f], h->filled ? h->frame[f - 1] : frame, sizeof(h->frame[f]));
    memcpy(h->frame[0], frame, sizeof(h->frame[0]));
    h->filled = true;
}

void policy_gate_push(const policy_gate_t *g, policy_history_t *h, float frame[POLICY_MIX_FRAME])
{
    frame[MIX_ODOM_X] *= g->weight;
    frame[MIX_ODOM_V] *= g->weight;
    frame[MIX_SIN_YAW] *= g->weight;
    frame[MIX_COS_YAW] = 1 + g->weight * (frame[MIX_COS_YAW] - 1);
    policy_history_push(h, frame);
    for (int f = 0; !g->on && f < POLICY_MIX_HISTORY; ++f) {
        h->frame[f][MIX_ODOM_X] = h->frame[f][MIX_ODOM_V] = h->frame[f][MIX_SIN_YAW] = 0;
        h->frame[f][MIX_COS_YAW] = 1;
    }
}

void policy_mix_input(const policy_history_t *h, const float *obs, float input[POLICY_MIX_OBS])
{
    memcpy(input, h->frame, sizeof(h->frame));
    memcpy(input + POLICY_MIX_STACK, obs + POLICY_MIX_STACK, (POLICY_MIX_OBS - 1 - POLICY_MIX_STACK) * sizeof(*input));
    input[POLICY_MIX_OBS - 1] = 0;
}

/* ---- drive and recover ------------------------------------------------------------------------------------ */

bool policy_drive_init(policy_drive_t *d, const float *values, unsigned count)
{
    enum { SHORT = 12, TRIM = sizeof(d->p) / sizeof(float), FULL = TRIM - 4 };
    if (count != SHORT && count != FULL && count != TRIM)
        return false;
    *d = (policy_drive_t){0};
    memcpy(&d->p, values, count * sizeof(*values));
    if (count == SHORT) {
        d->p.coast_step = d->p.vx_step;
        d->p.gate = (policy_gate_params_t){10, 35, 0.55f};
    }
    policy_drive_reset(d);
    const policy_drive_params_t *p = &d->p;
    return policy_gate_valid(&p->gate) && p->trim_kp >= 0 && p->trim_ki >= 0 && p->trim_rate >= 0 &&
           p->trim_max >= 0 && p->trim_max <= 3;
}

/* The command arrives ramped: these steps only smooth the start after a fall, so they take the faster rate. */
void policy_drive_limits(policy_drive_t *d, const speed_limits_t *limits)
{
    double accel_vx = fmax(limits->accel_vx, limits->decel_vx);
    d->p.vx_max = (float)limits->vx;
    d->p.wz_max = (float)limits->wz;
    d->p.vx_step = accel_vx > 0 ? (float)(accel_vx * TICK_S) : INFINITY;
    d->p.wz_step = limits->accel_wz > 0 ? (float)(limits->accel_wz * TICK_S) : INFINITY;
}

void policy_drive_reset(policy_drive_t *d)
{
    *d = (policy_drive_t){.p = d->p, .gate.gz = -1, .blocked = true};
}

static void slew_command(policy_drive_t *d, float vx, float wz)
{
    d->vx += policy_mix_limit(vx - d->vx, d->blocked ? d->p.coast_step : d->p.vx_step);
    d->wz += policy_mix_limit(wz - d->wz, d->p.wz_step);
}

static void drive(policy_drive_t *d, const float *obs)
{
    const policy_drive_params_t *p = &d->p;
    float vx = policy_mix_limit(obs[MIX_CMD_X], p->vx_max), wz = policy_mix_limit(obs[MIX_CMD_W], p->wz_max);
    float speed = fmaxf(fabsf(vx), fabsf(d->vx));
    if (p->centri > 0 && speed * fabsf(wz) > p->centri)
        wz = policy_mix_limit(wz, p->centri / speed);
    slew_command(d, vx, wz);
}

static void block(policy_drive_t *d)
{
    d->blocked = true;
    d->coasting = d->released = false;
    d->vx = d->wz = 0;
}

/* calm_ticks < 0: command 0 while fallen, then at once the stick's speed, at most min_coast, and the ramp from there */
static void filter_command_at_once(policy_drive_t *d, const float *obs, float tilt)
{
    const policy_drive_params_t *p = &d->p;
    if (!d->blocked && (tilt > p->trip_sin || d->off_ticks >= (int)p->shut_ticks))
        block(d);
    if (!d->blocked) {
        drive(d, obs);
        return;
    }
    d->vx = d->wz = 0;
    if (d->gate.on && tilt <= p->trip_sin) {
        d->blocked = false;
        d->vx = policy_mix_limit(policy_mix_limit(obs[MIX_CMD_X], p->vx_max), p->min_coast > 0 ? p->min_coast : 0.5f);
    }
}

/* Uses the gate and the frame of the previous tick, as in training. */
static void filter_command(policy_drive_t *d, const float *obs)
{
    const policy_drive_params_t *p = &d->p;
    const float *last = d->history.frame[0];
    float tilt = hypotf(last[MIX_GRAV], last[MIX_GRAV + 1]);
    d->on_ticks = d->gate.on ? d->on_ticks + 1 : 0;
    d->off_ticks = d->gate.on ? 0 : d->off_ticks + 1;
    if (p->calm_ticks < 0) {
        filter_command_at_once(d, obs, tilt);
        return;
    }

    if (!d->blocked) {
        if (tilt <= p->trip_sin && d->off_ticks < (int)p->shut_ticks) {
            drive(d, obs);
            return;
        }
        block(d);
    } else if (d->coasting && tilt > p->trip_sin) {
        block(d);
    }

    bool start = !d->coasting && d->on_ticks > COAST_TICKS;
    if (start) {
        float speed = last[MIX_ODOM_V] * p->odom_to_real;
        d->vx = fabsf(speed) > p->min_coast ? policy_mix_limit(speed, p->vx_max) : 0;
        d->coasting = true;
    }
    if (d->coasting && fabsf(obs[MIX_CMD_X]) < p->release_stick && fabsf(obs[MIX_CMD_W]) < p->release_stick)
        d->released = true;
    if (start)
        return;
    if (d->coasting && fabsf(d->vx) < STILL && fabsf(d->wz) < STILL && d->on_ticks >= (int)p->calm_ticks &&
        d->released) {
        d->blocked = false;
        drive(d, obs);
        return;
    }
    slew_command(d, 0, 0);
}

static void trim_tilt(policy_drive_t *d, float input[POLICY_MIX_OBS])
{
    const policy_drive_params_t *p = &d->p;
    if (!(p->trim_max > 0))
        return;
    bool still = d->gate.on && fabsf(input[MIX_CMD_X]) < STILL && fabsf(input[MIX_CMD_W]) < STILL &&
                 hypotf(input[MIX_GRAV], input[MIX_GRAV + 1]) < TRIM_TILT_SIN;
    d->still_ticks = still ? d->still_ticks + 1 : 0;
    if (d->still_ticks > TRIM_TICKS) {
        float away = input[MIX_ODOM_X] * p->odom_to_real;
        d->trim_sum = policy_mix_limit(d->trim_sum + p->trim_ki * away * TICK_S, p->trim_max);
        float target = policy_mix_limit(p->trim_kp * away + d->trim_sum, p->trim_max);
        d->trim += policy_mix_limit(target - d->trim, p->trim_rate * TICK_S);
    }
    for (int f = 0; f < POLICY_MIX_HISTORY; ++f)
        input[f * POLICY_MIX_FRAME + MIX_GRAV] += d->trim * (float)(M_PI / 180);
}

void policy_drive_step(policy_drive_t *d, const float obs[POLICY_MIX_OBS], float input[POLICY_MIX_OBS])
{
    policy_gate_gravity(&d->gate, obs);
    if (d->started)
        filter_command(d, obs);
    d->started = true;
    policy_gate_update(&d->gate, &d->p.gate, obs, &d->odom);

    float frame[POLICY_MIX_FRAME];
    const float *v = obs + MIX_VEL;
    policy_odom_step(&d->odom, obs, d->gate.gz, d->p.wheel_radius, d->vx, d->wz, frame);
    frame[MIX_ODOM_V] = d->p.wheel_radius * (obs[MIX_GYRO + 1] + (v[4] + v[5]) * 0.5f - (v[0] + v[1]) * 0.5f +
                                             (v[2] + v[3]) * 0.5f);
    policy_gate_push(&d->gate, &d->history, frame);
    policy_mix_input(&d->history, obs, input);
    if (d->gate.on && !d->blocked)
        input[POLICY_MIX_OBS - 1] = obs[POLICY_MIX_OBS - 1];
    trim_tilt(d, input);
}
