#include "policy_mlp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define POLICY_ZERO_INPUT ((size_t)-1)    /* a stack order entry: the model input is always 0 */

const int POLICY_JOINT_SIGN[ESP_ACTION_COUNT] = {-1, 1, 1, -1, 1, -1};
const double POLICY_COUNTS_PER_RAD = 16384 / (2 * M_PI);
static const double rpm_per_rad_s = 60 / (2 * M_PI);
static const double gear_ratio[ESP_ACTION_COUNT] = GEAR_RATIOS;
static const double wheel_radius = MODEL_WHEEL_RADIUS_M;

#define ODOM OBS_NEEDS_ODOM
#define CMD OBS_NEEDS_COMMAND
#define MOTION (OBS_NEEDS_MOTION | ODOM | CMD)
const obs_definition_t POLICY_TERMS[OBS_TERM_COUNT] = {
    [OBS_GYRO] = {"base_ang_vel", 3, 0, {"gyro_x", "gyro_y", "gyro_z"}},
    [OBS_GRAVITY] = {"projected_gravity", 3, 0, {"grav_x", "grav_y", "grav_z"}},
    [OBS_GRAVITY_XY] = {"projected_gravity_xy", 2, 0, {"grav_x", "grav_y"}},
    [OBS_PITCH_RATE] = {"pitch_rate", 1, 0, {"pitch_rate"}},
    [OBS_YAW_RATE] = {"yaw_rate", 1, 0, {"yaw_rate"}},
    [OBS_JOINT_POS] = {"joint_pos", 4, 0, {"pos_left_hip", "pos_right_hip", "pos_left_knee", "pos_right_knee"}},
    [OBS_JOINT_VEL] = {"joint_vel", 6, 0, {"vel_left_hip", "vel_right_hip", "vel_left_knee",
                                          "vel_right_knee", "vel_left_wheel", "vel_right_wheel"}},
    [OBS_LAST_ACTION] = {"last_action", 0, 0, {NULL}},
    [OBS_LAST_FILTERED] = {"last_action_filtered", 0, OBS_NEEDS_FILTER, {NULL}},
    [OBS_ODOM_X] = {"odom_x", 1, ODOM, {"odom_x"}},
    [OBS_ODOM_V] = {"odom_v", 1, ODOM, {"odom_v"}},
    [OBS_YAW] = {"yaw", 1, ODOM, {"yaw"}},
    [OBS_YAW_SIN_COS] = {"yaw_sin_cos", 2, ODOM, {"sin_yaw", "cos_yaw"}},
    [OBS_PITCH_ERROR] = {"pitch_error", 1, ODOM, {"pitch_error"}},
    [OBS_HIP_ERROR] = {"hip_error", 1, ODOM, {"hip_error"}},
    [OBS_KNEE_ERROR] = {"knee_error", 1, ODOM, {"knee_error"}},
    [OBS_HIP_RATE] = {"hip_rate", 1, ODOM, {"hip_rate"}},
    [OBS_KNEE_RATE] = {"knee_rate", 1, ODOM, {"knee_rate"}},
    [OBS_COMMAND] = {"velocity_command", 2, CMD, {"cmd_vx", "cmd_wz"}},
    [OBS_COMMAND_XYZ] = {"velocity_command_xyz", 3, CMD, {"cmd_vx", "cmd_vy", "cmd_wz"}},
    [OBS_HEIGHT] = {"height_command", 1, 0, {"cmd_height"}},
    [OBS_STOP_X] = {"odom_x_since_stop", 1, MOTION, {"odom_x"}},
    [OBS_YAW_ERROR] = {"yaw_error_sin_cos", 2, MOTION, {"sin_yaw", "cos_yaw"}},
    [OBS_LAST_WHEEL_HIP_FILTERED] = {"last_wheel_hip_filtered", 4, OBS_NEEDS_FILTER,
                                     {"last_af0", "last_af1", "last_af2", "last_af3"}},
    [OBS_HEIGHT_INPUT] = {"height_input", 1, OBS_NEEDS_HEIGHT, {"height_input"}},
    [OBS_LAST_KNEE_FILTERED] = {"last_knee_filtered", 2, OBS_NEEDS_FILTER, {"last_af4", "last_af5"}},
    [OBS_LAST_RAW] = {"last_action_raw", 0, 0, {NULL}},
    [OBS_CONSTANT] = {"constant", 0, 0, {NULL}},
};
#undef ODOM
#undef CMD
#undef MOTION

static void column_name(const obs_term_t *term, size_t sub, char *out, size_t size)
{
    if (term->custom)
        sub = term->select[sub];
    const char *column = sub < ESP_ACTION_COUNT ? POLICY_TERMS[term->kind].columns[sub] : NULL;
    if (column)
        snprintf(out, size, "%s", column);
    else
        snprintf(out, size, "%s%zu", term->kind == OBS_CONSTANT ? "const" : term->kind == OBS_LAST_RAW ? "last_raw" :
                 term->kind == OBS_LAST_FILTERED ? "last_af" : "last_a", sub);
}

void policy_obs_columns(const policy_config_t *cfg, size_t i, char *out, size_t size)
{
    char name[48];
    size_t target = 0;
    while (cfg->terms[target].start + cfg->terms[target].width <= i)
        ++target;
    column_name(cfg->terms + target, i - cfg->terms[target].start, name, sizeof(name));
    for (size_t t = 0; t <= target; ++t) {
        const obs_term_t *term = cfg->terms + t;
        for (size_t j = 0; j < term->width && term->start + j < i; ++j) {
            char prior[48];
            column_name(term, j, prior, sizeof(prior));
            if (strcmp(prior, name) == 0) {
                snprintf(out, size, "%s_%zu", name, i);
                return;
            }
        }
    }
    snprintf(out, size, "%s", name);
}

double policy_clamp(double value, double low, double high)
{
    return value < low ? low : value > high ? high : value;
}

typedef struct {
    double q[4], w[ESP_ACTION_COUNT];
    double pitch, hip, knee, hip_w, knee_w, x, v, vx, wz;
} observation_t;

static void odometry(const policy_config_t *cfg, policy_obs_t *s, observation_t *obs,
                     const double gyro[3], const double gravity[3], double now)
{
    if (s->have_odom) {
        double dt = cfg->measured_dt ? now - s->previous_time : cfg->period;
        s->wheel_angle += s->wheel_speed * dt;
        s->yaw += gyro[2] * dt;
    }
    s->previous_time = now;
    s->wheel_speed = (obs->w[4] + obs->w[5]) * 0.5;
    obs->pitch = atan2(gravity[0], -gravity[2]);
    obs->hip = (obs->q[0] + obs->q[1]) * 0.5;
    obs->knee = (obs->q[2] + obs->q[3]) * 0.5;
    obs->hip_w = (obs->w[0] + obs->w[1]) * 0.5;
    obs->knee_w = (obs->w[2] + obs->w[3]) * 0.5;
    double x = wheel_radius * (s->wheel_angle + obs->pitch - obs->hip + obs->knee);
    if (!s->have_odom)
        s->odom_origin = x;
    s->have_odom = true;
    obs->x = x - s->odom_origin;
    obs->v = wheel_radius * (s->wheel_speed + gyro[1] - obs->hip_w + obs->knee_w);
}

static void motion(const policy_config_t *cfg, policy_obs_t *s, const observation_t *obs)
{
    if (s->have_motion) {
        s->yaw_ref += s->previous_wz * cfg->period;
        if (obs->vx == 0 && s->previous_vx != 0)
            s->stop_origin = obs->x;
    }
    s->have_motion = true;
    s->previous_vx = obs->vx;
    s->previous_wz = obs->wz;
}

/* obs.odom_gate (recovery20 README): off at the start. On after enable_ticks consecutive ticks with tilt <=
 * enable_max_tilt_deg and |pitch/roll rate| < enable_rate: odometry and heading rebased, weight 0 -> 1 over
 * slew_s (dt / slew_s per tick, from the enabling tick on). Off when tilt > keep_max_tilt_deg or the rate >=
 * keep_rate: the history is masked. Returns the weight of this tick's odometry columns (0 = off). */
static double odom_gate(const policy_config_t *cfg, policy_obs_t *s, const double gyro[3], const double gravity[3])
{
    const policy_odom_gate_t *g = &cfg->gate;
    double tilt = atan2(hypot(gravity[0], gravity[1]), -gravity[2]) * (180 / M_PI);
    double rate = hypot(gyro[0], gyro[1]);
    s->mask_history = false;
    if (s->gate_on && (tilt > g->keep_tilt_deg || rate >= g->keep_rate)) {
        s->gate_on = false;
        s->gate_count = 0;
        s->mask_history = true;
    }
    if (!s->gate_on) {
        s->gate_count = tilt <= g->enable_tilt_deg && rate < g->enable_rate ? s->gate_count + 1 : 0;
        if (s->gate_count < g->enable_ticks)
            return 0;
        /* rebase: odometry() restarts its origin, the heading error starts at 0 */
        s->gate_on = true;
        s->gate_ticks = 0;
        s->have_odom = s->have_motion = false;
        s->yaw = s->yaw_ref = s->stop_origin = 0;
    }
    ++s->gate_ticks;
    return fmin(1, s->gate_ticks * cfg->period / g->slew_s);
}

static double frame_clock(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline void frame_phase(double *times, size_t phase, double *start)
{
    if (times) {
        double end = frame_clock();
        times[phase] = end - *start;
        *start = end;
    }
}

static inline bool term_gated(const policy_config_t *cfg, const obs_term_t *t)
{
    return cfg->gate.on && !t->context && t->start == cfg->odom_cols[1];
}

static void build_frame(const policy_config_t *cfg, policy_obs_t *s, const int16_t feedback[ESP_FEEDBACK_COUNT],
                        const double gyro[3], const double gravity[3], const double cmd[CMD_COUNT],
                        const double *last_action, double now, double *frame, double *phase_times)
{
    double phase_start = phase_times ? frame_clock() : 0;
    observation_t obs = {0};
    for (size_t i = 0; i < 4; ++i)
        obs.q[i] = POLICY_JOINT_SIGN[i] * feedback[i] / POLICY_COUNTS_PER_RAD;
    for (size_t i = 0; i < ESP_ACTION_COUNT; ++i)
        obs.w[i] = POLICY_JOINT_SIGN[i] * feedback[4 + i] / rpm_per_rad_s / gear_ratio[i];
    frame_phase(phase_times, OBS_TIME_JOINTS, &phase_start);
    if (cfg->needs & OBS_NEEDS_COMMAND) {
        obs.vx = policy_clamp(cmd[CMD_VX], -cfg->limits.vx, cfg->limits.vx);
        obs.wz = policy_clamp(cmd[CMD_WZ], -cfg->limits.wz, cfg->limits.wz);
    }
    frame_phase(phase_times, OBS_TIME_COMMAND, &phase_start);
    double gate_weight = 1;
    if (cfg->gate.on)
        gate_weight = odom_gate(cfg, s, gyro, gravity);
    if (cfg->needs & OBS_NEEDS_ODOM)
        odometry(cfg, s, &obs, gyro, gravity, now);
    if (cfg->needs & OBS_NEEDS_MOTION)
        motion(cfg, s, &obs);
    frame_phase(phase_times, OBS_TIME_ODOMETRY, &phase_start);
    if (cfg->needs & OBS_NEEDS_FILTER)
        for (size_t i = 0; i < cfg->n_actions; ++i)
            s->filtered[i] += cfg->alpha[i] * (last_action[i] - s->filtered[i]);
    if (cfg->needs & OBS_NEEDS_HEIGHT) {
        /* as the trainer's run_6500.py: start at neutral, slew toward the target every step */
        const policy_height_t *h = &cfg->height;
        double target = s->height_target_mm > 0 ? s->height_target_mm : h->neutral_mm;
        target = policy_clamp(target, h->min_mm, h->max_mm);
        if (!s->have_height)
            s->height_mm = h->neutral_mm;
        s->have_height = true;
        double step = h->rate_mm_s * cfg->period;
        s->height_mm += policy_clamp(target - s->height_mm, -step, step);
    }

    frame_phase(phase_times, OBS_TIME_ACTION_HISTORY, &phase_start);

    for (size_t i = 0; i < cfg->n_terms; ++i) {
        const obs_term_t *t = cfg->terms + i;
        double source[POLICY_TERM_MAX], *out = t->custom ? source : frame + t->start;
        switch (t->kind) {
        case OBS_GYRO:
            memcpy(out, gyro, t->source * sizeof(double));
            break;
        case OBS_GRAVITY:
        case OBS_GRAVITY_XY:
            memcpy(out, gravity, t->source * sizeof(double));
            break;
        case OBS_PITCH_RATE: out[0] = gyro[1]; break;
        case OBS_YAW_RATE: out[0] = gyro[2]; break;
        case OBS_JOINT_POS:
            for (size_t j = 0; j < t->source; ++j)
                out[j] = obs.q[j] - t->reference[j];
            break;
        case OBS_JOINT_VEL:
            memcpy(out, obs.w, t->source * sizeof(double));
            break;
        case OBS_LAST_ACTION:
        case OBS_LAST_FILTERED:
        case OBS_LAST_WHEEL_HIP_FILTERED:
            memcpy(out, t->kind == OBS_LAST_ACTION ? last_action : s->filtered, t->source * sizeof(double));
            break;
        case OBS_LAST_KNEE_FILTERED:          /* actions 4, 5 (left_knee, right_knee): checked by the config */
            memcpy(out, s->filtered + 4, 2 * sizeof(double));
            break;
        case OBS_HEIGHT_INPUT:
            out[0] = (s->height_mm - cfg->height.neutral_mm) / cfg->height.scale_mm;
            break;
        case OBS_ODOM_X: out[0] = obs.x; break;
        case OBS_ODOM_V: out[0] = (term_gated(cfg, t) ? gate_weight : 1) * obs.v; break;
        case OBS_YAW: out[0] = s->yaw; break;
        case OBS_YAW_SIN_COS: out[0] = sin(s->yaw); out[1] = cos(s->yaw); break;
        case OBS_PITCH_ERROR: out[0] = obs.pitch - t->reference[0]; break;
        case OBS_HIP_ERROR: out[0] = obs.hip - t->reference[0]; break;
        case OBS_KNEE_ERROR: out[0] = obs.knee - t->reference[0]; break;
        case OBS_HIP_RATE: out[0] = obs.hip_w; break;
        case OBS_KNEE_RATE: out[0] = obs.knee_w; break;
        case OBS_COMMAND: out[0] = obs.vx; out[1] = obs.wz; break;
        case OBS_COMMAND_XYZ: out[0] = obs.vx; out[1] = 0; out[2] = obs.wz; break;
        case OBS_HEIGHT: out[0] = t->reference[0]; break;
        case OBS_STOP_X: out[0] = gate_weight * (obs.vx == 0 ? obs.x - s->stop_origin : 0); break;
        case OBS_YAW_ERROR:     /* gate off: sin 0, cos 1; fading in: w sin, 1 + w (cos - 1) */
            out[0] = gate_weight * sin(s->yaw - s->yaw_ref);
            out[1] = gate_weight == 1 ? cos(s->yaw - s->yaw_ref) : 1 + gate_weight * (cos(s->yaw - s->yaw_ref) - 1);
            break;
        case OBS_LAST_RAW:
            memcpy(out, s->raw_action, t->source * sizeof(double));
            break;
        case OBS_CONSTANT:
            memcpy(out, t->constant, t->source * sizeof(double));
            break;
        case OBS_TERM_COUNT: break;
        }
        if (t->custom)
            for (size_t j = 0; j < t->width; ++j)
                frame[t->start + j] = policy_clamp(source[t->select[j]], t->clip[0], t->clip[1]) * t->scale[j];
        frame_phase(phase_times, OBS_TIME_SHARED_COUNT + i, &phase_start);
    }
}

void policy_frame(const policy_config_t *cfg, policy_obs_t *s, const int16_t feedback[ESP_FEEDBACK_COUNT],
                  const double gyro[3], const double gravity[3], const double cmd[CMD_COUNT],
                  const double *last_action, double now, double *frame)
{
    build_frame(cfg, s, feedback, gyro, gravity, cmd, last_action, now, frame, NULL);
}

void policy_frame_timed(const policy_config_t *cfg, policy_obs_t *s, const int16_t feedback[ESP_FEEDBACK_COUNT],
                        const double gyro[3], const double gravity[3], const double cmd[CMD_COUNT],
                        const double *last_action, double now, double *frame, double *phase_times)
{
    build_frame(cfg, s, feedback, gyro, gravity, cmd, last_action, now, frame, phase_times);
}

void policy_smooth(const policy_config_t *cfg, const double *action, double *filtered)
{
    if (!cfg->smooth) {
        memcpy(filtered, action, cfg->n_actions * sizeof(*filtered));
        return;
    }
    for (size_t i = 0; i < cfg->n_actions; ++i)
        filtered[i] += cfg->alpha[i] * (action[i] - filtered[i]);
}

void policy_motors(const policy_config_t *cfg, const double *action, int16_t out[ESP_ACTION_COUNT])
{
    double target[ESP_ACTION_COUNT] = {0};
    memcpy(target, cfg->pose, sizeof(cfg->pose));
    if (action)
        for (size_t i = 0; i < cfg->n_actions; ++i)
            target[cfg->joint[i]] += (action[i] < 0 ? cfg->scale_neg[i] : cfg->scale[i]) * action[i];
    for (size_t j = 0; j < ESP_ACTION_COUNT; ++j) {
        double units = j < 4 ? POLICY_COUNTS_PER_RAD : rpm_per_rad_s;
        double scaled = nearbyint(POLICY_JOINT_SIGN[j] * target[j] * units);
        out[j] = (int16_t)(j < 4 ? policy_clamp(scaled, INT16_MIN, INT16_MAX) :
                          policy_clamp(scaled, -MAX_WHEEL_RPM, MAX_WHEEL_RPM));
    }
}

void policy_hold(const int16_t *feedback, int16_t out[ESP_ACTION_COUNT])
{
    memcpy(out, feedback, 4 * sizeof(*out));
    out[4] = out[5] = 0;
}

int policy_stack_init(policy_stack_t *s, const policy_config_t *cfg)
{
    *s = (policy_stack_t){0};
    if (cfg->mean)
        s->frames = malloc(cfg->n_frame * cfg->history * sizeof(*s->frames));
    else
        s->quantized = malloc(cfg->n_obs * sizeof(*s->quantized));
    s->order = malloc(cfg->n_obs * sizeof(*s->order));
    if ((!s->frames && !s->quantized) || !s->order) {
        policy_stack_free(s);
        return -1;
    }
    size_t out = 0;
    if (cfg->layout == POLICY_LAYOUT_KNEE109) {
        /* README of pose100_2499_va_recovery20: obs[0:100] the 4 frames newest first, obs[100:108] their
         * [LK, RK] filter states in the same order, obs[108] the height input: obs.context, else 0 */
        size_t at = 0;
        for (size_t f = 0; f < 4; ++f)
            for (size_t i = 0; i < 25; ++i)
                s->order[at++] = (cfg->history - 1 - f) * cfg->n_frame + i;
        for (size_t f = 0; f < 4; ++f)
            for (size_t i = 25; i < 27; ++i)
                s->order[at++] = (cfg->history - 1 - f) * cfg->n_frame + i;
        s->order[at++] = POLICY_ZERO_INPUT;         /* not used with obs.context: see input_value */
        return at == cfg->n_obs ? 0 : (policy_stack_free(s), -1);
    }
    if (cfg->layout == POLICY_LAYOUT_COMPACT132) {
        /* frame slots: 0-24 the RBR1 frame (9-14 joint_vel, 18 cos heading error, 19-22 wheel/hip filter
         * states), 25-26 the knee filter states; frame f = 0 is the newest (policy_config checks the terms) */
        static const unsigned char older[12] = {9, 10, 11, 12, 13, 14, 19, 20, 21, 22, 25, 26};
        size_t at = 0;
#define COMPACT_SLOT(f, i) ((cfg->history - 1 - (f)) * cfg->n_frame + (i))
        for (size_t f = 0; f < 4; ++f)
            for (size_t i = 0; i < 25; ++i)
                s->order[at++] = f == 3 && i == 18 ? POLICY_ZERO_INPUT : COMPACT_SLOT(f, i);
        for (size_t f = 0; f < 4; ++f)
            for (size_t i = 25; i < 27; ++i)
                s->order[at++] = COMPACT_SLOT(f, i);
        for (size_t f = 4; f < 6; ++f)
            for (size_t i = 0; i < 12; ++i)
                s->order[at++] = COMPACT_SLOT(f, older[i]);
#undef COMPACT_SLOT
        return at == cfg->n_obs ? 0 : (policy_stack_free(s), -1);
    }
    size_t groups = cfg->frame_major ? 1 : cfg->n_terms;
    for (size_t g = 0; g < groups; ++g) {
        if (!cfg->frame_major && cfg->terms[g].context)
            continue;                       /* obs.context values follow the history */
        size_t start = cfg->frame_major ? 0 : cfg->terms[g].start;
        size_t width = cfg->frame_major ? cfg->n_frame : cfg->terms[g].width;
        for (size_t f = 0; f < cfg->history; ++f) {
            size_t slot = cfg->newest_first ? cfg->history - 1 - f : f;
            for (size_t i = 0; i < width; ++i)
                s->order[out++] = slot * cfg->n_frame + start + i;
        }
    }
    return 0;
}

void policy_stack_free(policy_stack_t *s)
{
    free(s->frames);
    free(s->quantized);
    free(s->order);
    *s = (policy_stack_t){0};
}

static inline size_t stack_index(size_t start, size_t offset, size_t length)
{
    size_t index = start + offset;
    return index < length ? index : index - length;
}

static void append_frame(policy_stack_t *s, const policy_config_t *cfg, const double *frame, size_t offset)
{
    double *slot = s->frames + offset;
    if (cfg->pre_scale) {
        for (size_t i = 0; i < cfg->n_frame; ++i)
            slot[i] = frame[i] / cfg->pre_scale[i];
    } else {
        memcpy(slot, frame, cfg->n_frame * sizeof(*slot));
    }
    if (!s->initialized)
        for (size_t f = 0; f < s->newest; ++f)
            memcpy(s->frames + f * cfg->n_frame, slot, cfg->n_frame * sizeof(*slot));
}

/* obs.odom_gate went off: the odometry columns of every frame in the history read "off" */
static void mask_history(policy_stack_t *s, const policy_config_t *cfg)
{
    if (!s->mask_odom || !s->frames)
        return;
    for (size_t f = 0; f < cfg->history; ++f) {
        double *slot = s->frames + f * cfg->n_frame;
        slot[cfg->odom_cols[0]] = slot[cfg->odom_cols[1]] = slot[cfg->odom_cols[2]] = 0;
        slot[cfg->odom_cols[3]] = 1;
    }
}

static inline double history_value(const policy_stack_t *s, const policy_config_t *cfg, size_t oldest, size_t i)
{
    size_t at = s->order[i];
    return at == POLICY_ZERO_INPUT ? 0 : s->frames[stack_index(oldest, at, cfg->n_frame * cfg->history)];
}

/* model input i: a stacked history value, or after the history (n_frame x history) an obs.context value */
static inline double input_value(const policy_stack_t *s, const policy_config_t *cfg, const double *frame,
                                 size_t oldest, size_t i)
{
    size_t stacked = cfg->n_obs - cfg->n_context;
    return i < stacked ? history_value(s, cfg, oldest, i) : frame[cfg->n_frame + i - stacked];
}

int policy_stack_float(policy_stack_t *s, const policy_config_t *cfg, const double *frame, float *out)
{
    for (size_t i = 0; i < cfg->n_values; ++i)
        if (!isfinite(frame[i]))
            return -1;
    s->newest = s->initialized ? stack_index(s->newest, 1, cfg->history) : cfg->history - 1;
    append_frame(s, cfg, frame, s->newest * cfg->n_frame);
    mask_history(s, cfg);
    size_t oldest = stack_index(s->newest, 1, cfg->history) * cfg->n_frame;
    for (size_t i = 0; i < cfg->n_obs; ++i) {
        double value = input_value(s, cfg, frame, oldest, i);
        out[i] = (float)((value - cfg->mean[i]) / cfg->divisor[i]);
        if (!isfinite(out[i]))
            return -1;
    }
    s->initialized = true;
    return 0;
}

static inline int16_t quantized_value(double value, int32_t zero, double low, double high)
{
    if (value <= low)
        return INT16_MIN;
    if (value >= high)
        return INT16_MAX;
    return (int16_t)(nearbyint(value) + zero);
}

static inline double tensor_units(double value, double scale, double reciprocal)
{
    return reciprocal ? value * reciprocal : value / scale;
}

int policy_quantize(policy_stack_t *s, const policy_config_t *cfg, const double *frame,
                    double scale, int32_t zero, int16_t *out)
{
    for (size_t i = 0; i < cfg->n_values; ++i)
        if (!isfinite(frame[i]))
            return -1;
    if (s->scale != scale) {
        int exponent;
        /* Division by a power of two is identical to multiplication by its
         * exact reciprocal. Keep affine scales on the division path. */
        double reciprocal = frexp(scale, &exponent) == .5 ? 1 / scale : 0;
        s->reciprocal = isfinite(reciprocal) ? reciprocal : 0;
        s->scale = scale;
    }
    double reciprocal = s->reciprocal;
    double low = (double)INT16_MIN - zero, high = (double)INT16_MAX - zero;
    s->newest = s->initialized ? stack_index(s->newest, 1, cfg->history) : cfg->history - 1;
    size_t offset = s->newest * cfg->n_frame;
    size_t oldest = stack_index(s->newest, 1, cfg->history) * cfg->n_frame;
    if (cfg->mean) {
        append_frame(s, cfg, frame, offset);
        mask_history(s, cfg);
        for (size_t i = 0; i < cfg->n_obs; ++i) {
            double value = input_value(s, cfg, frame, oldest, i);
            value = (value - cfg->mean[i]) / cfg->divisor[i];
            out[i] = quantized_value(tensor_units(value, scale, reciprocal), zero, low, high);
        }
    } else {
        int16_t *slot = s->quantized + offset;
        for (size_t i = 0; i < cfg->n_frame; ++i) {
            double value = cfg->pre_scale ? frame[i] / cfg->pre_scale[i] : frame[i];
            slot[i] = quantized_value(tensor_units(value, scale, reciprocal), zero, low, high);
        }
        if (!s->initialized)
            for (size_t f = 0; f < s->newest; ++f)
                memcpy(s->quantized + f * cfg->n_frame, slot, cfg->n_frame * sizeof(*slot));
        size_t stacked = cfg->n_obs - cfg->n_context;
        for (size_t i = 0; i < stacked; ++i)
            out[i] = s->quantized[stack_index(oldest, s->order[i], stacked)];
        for (size_t i = stacked; i < cfg->n_obs; ++i)
            out[i] = quantized_value(tensor_units(frame[cfg->n_frame + i - stacked], scale, reciprocal), zero, low, high);
    }
    s->initialized = true;
    bool saturated = false;
    for (size_t i = 0; i < cfg->n_obs; ++i)
        saturated |= out[i] == INT16_MIN || out[i] == INT16_MAX;
    return saturated;
}

void policy_dequantize(const policy_config_t *cfg, const int16_t *raw, double scale,
                       int32_t zero, double *output, double *action)
{
    for (size_t i = 0; i < cfg->n_actions; ++i) {
        output[i] = ((double)raw[i] - zero) * scale;
        action[i] = policy_clamp(output[i], cfg->clip_lo[i], cfg->clip_hi[i]);
    }
}

void policy_normalize(const policy_config_t *cfg, const float *obs, float *out)
{
    for (size_t i = 0; i < cfg->n_obs; ++i)
        out[i] = cfg->mean ? (float)((obs[i] - cfg->mean[i]) / cfg->divisor[i]) : obs[i];
}

void policy_normalize_quantized(const policy_config_t *cfg, const float *obs, double scale, int32_t zero,
                                int16_t *out)
{
    for (size_t i = 0; i < cfg->n_obs; ++i) {
        double value = cfg->mean ? (obs[i] - cfg->mean[i]) / cfg->divisor[i] : obs[i];
        out[i] = quantized_value(value / scale, zero, (double)INT16_MIN - zero, (double)INT16_MAX - zero);
    }
}
