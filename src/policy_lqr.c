#include "policy_lqr.h"
#include "policy_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HOLD_GAINS, FRONT_GAINS, REAR_GAINS };
enum { RECOVERY, HANDOVER, HOLD };

#define RAD(deg) ((deg) * (M_PI / 180.0))
static const double wheel_limit = MAX_WHEEL_RPM * M_PI / 1800;
static const double wheel_rad_s = MAX_WHEEL_RPM * M_PI / 30;

typedef struct {
    int mode, direction, ready;
    unsigned long tick, transitions;
    double blend, anchor, pitch, g[3], gyro[3], hip[2];
    double reference_x, reference_yaw, velocity[2];
    bool active;
} lqr_state_t;

struct policy_lqr {
    double gain[3][4][10], hip_scale, clip;
    double quiet_front, quiet_rear;
    double anticipation, stop_accel, phase_follow, surface_gain, inner, inner_span;
    bool rear_only, wide_geometric;
    double wide_pitch, wide_asym, wide_rate;
    double rear_pitch, rear_rate, rear_follow, rear_hip, rear_hip_rate, rear_slew, rear_velocity, rear_max_ref;
    bool rear_velocity_gate;
    double front_pitch, front_rate, front_hip, front_stopping;
    bool motion;
    double dv[2], radius, track;
    lqr_state_t s;
};

static const json_value_t *field(const json_doc_t *doc, const char *group, const char *key)
{
    const json_value_t *root = doc->values;
    return json_get(doc, group ? json_get(doc, root, group) : root, key);
}

static double number(const json_doc_t *doc, const char *group, const char *key, double fallback, bool *ok)
{
    const json_value_t *v = field(doc, group, key);
    if (!v && isfinite(fallback))
        return fallback;
    if (!json_is(v, JSON_NUMBER)) {
        *ok = false;
        return 0;
    }
    return v->number;
}

static bool boolean(const json_doc_t *doc, const char *group, const char *key, bool fallback, bool *ok)
{
    const json_value_t *v = field(doc, group, key);
    if (!v)
        return fallback;
    if (!json_is(v, JSON_BOOL)) {
        *ok = false;
        return false;
    }
    return v->boolean;
}

static bool gains(policy_lqr_t *l, const json_doc_t *doc)
{
    const char *name[] = {"hold", "front", "rear"};
    for (size_t k = 0; k < 3; ++k) {
        const json_value_t *matrix = field(doc, name[k], "K");
        if (!json_is(matrix, JSON_ARRAY) || matrix->count != 4)
            return false;
        for (size_t i = 0; i < 4; ++i) {
            const json_value_t *row = json_at(doc, matrix, i);
            if (!json_is(row, JSON_ARRAY) || row->count != 12)
                return false;
            for (size_t j = 0; j < 12; ++j) {
                const json_value_t *v = json_at(doc, row, j);
                if (!json_is(v, JSON_NUMBER))
                    return false;
                if (j < 10)
                    l->gain[k][i][j] = v->number;
            }
        }
    }
    return true;
}

static bool parameters(policy_lqr_t *l, const json_doc_t *doc)
{
    bool ok = true;
#define REQUIRED(group, key) number(doc, group, key, NAN, &ok)
#define DEFAULT(group, key, fallback) number(doc, group, key, fallback, &ok)
    l->hip_scale = REQUIRED(NULL, "hip_scale_rad");
    double quiet = DEFAULT("gyro_recovery", "quiet_correction", .02);
    l->quiet_front = DEFAULT("gyro_recovery", "quiet_correction_front", quiet);
    l->quiet_rear = DEFAULT("gyro_recovery", "quiet_correction_rear", quiet);
    l->anticipation = REQUIRED("phase_recovery", "anticipation_s");
    l->stop_accel = REQUIRED("phase_recovery", "stop_accel_rad_s2");
    l->phase_follow = REQUIRED("phase_recovery", "wheel_follow");
    l->surface_gain = REQUIRED("phase_recovery", "surface_gain");
    double inner = REQUIRED("capture_blend", "inner_deg");
    l->inner = RAD(inner);
    l->inner_span = RAD(REQUIRED("capture_blend", "outer_deg") - inner);
    l->rear_only = boolean(doc, "capture_blend", "rear_only", true, &ok);
    const json_value_t *wide = field(doc, "wide_hip", "mode");
    l->wide_geometric = json_string_is(wide, "geometric");
    if (!l->wide_geometric && !json_string_is(wide, "lqr"))
        return false;
    l->wide_pitch = REQUIRED("wide_hip", "pitch_gain");
    l->wide_asym = REQUIRED("wide_hip", "asymmetry_gain");
    l->wide_rate = REQUIRED("wide_hip", "rate_gain");
    l->rear_pitch = REQUIRED("rear_shape", "pitch_gain");
    l->rear_rate = REQUIRED("rear_shape", "rate_gain");
    l->rear_follow = REQUIRED("rear_shape", "wheel_follow");
    l->rear_hip = REQUIRED("rear_shape", "hip_weight");
    l->rear_hip_rate = REQUIRED("rear_shape", "hip_rate_weight");
    l->rear_slew = RAD(REQUIRED("rear_shape", "hip_slew_deg_s")) * .01;
    l->rear_velocity = DEFAULT("rear_shape", "velocity_gain", 0);
    l->rear_max_ref = RAD(DEFAULT("rear_shape", "max_reference_deg", 20));
    l->rear_velocity_gate = boolean(doc, "rear_shape", "velocity_capture_gate", false, &ok);
    l->front_pitch = REQUIRED("front_shape", "pitch_gain");
    l->front_rate = REQUIRED("front_shape", "rate_gain");
    l->front_hip = REQUIRED("front_shape", "hip_weight");
    l->front_stopping = DEFAULT("front_shape", "stopping_gain", 0);
    l->motion = json_get(doc, doc->values, "motion") != NULL;
    if (l->motion) {
        l->dv[0] = REQUIRED("motion", "linear_accel") * .01;
        l->dv[1] = REQUIRED("motion", "yaw_accel") * .01;
        l->radius = REQUIRED("motion", "wheel_radius");
        l->track = REQUIRED("motion", "track_width");
        ok = ok && l->radius > 0 && l->dv[0] >= 0 && l->dv[1] >= 0;
    }
#undef REQUIRED
#undef DEFAULT
    return ok && l->stop_accel > 0 && l->inner_span > 0 && l->rear_pitch != 0 &&
           fabs(l->hip_scale - RAD(40)) < 1e-9;
}

static bool layout(const policy_config_t *cfg, const policy_lqr_t *l)
{
    const obs_kind_t terms[] = {OBS_GYRO, OBS_GRAVITY, OBS_JOINT_POS, OBS_JOINT_VEL, OBS_ODOM_X,
                                OBS_ODOM_V, OBS_YAW_SIN_COS, OBS_LAST_ACTION, OBS_COMMAND};
    if (cfg->n_terms != 8u + l->motion || cfg->n_actions != 4)
        return false;
    for (size_t i = 0; i < cfg->n_terms; ++i)
        if (cfg->terms[i].kind != terms[i])
            return false;
    return cfg->joint[0] == 0 && cfg->joint[1] == 1 && cfg->joint[2] == 4 && cfg->joint[3] == 5 &&
           fabs(cfg->scale[0] - l->hip_scale) <= 1e-12 && fabs(cfg->scale[1] - l->hip_scale) <= 1e-12;
}

policy_lqr_t *policy_lqr_open(const policy_config_t *cfg, char error[POLICY_ERROR_SIZE])
{
    json_doc_t doc;
    if (json_read(&doc, cfg->model_path, error, POLICY_ERROR_SIZE) != 0)
        return NULL;
    policy_lqr_t *l = calloc(1, sizeof(*l));
    const char *message = NULL;
    if (!l)
        message = "cannot allocate LQR controller";
    else if (!json_string_is(field(&doc, NULL, "controller_kind"), "front_shape"))
        message = "LQR controller_kind must be front_shape";
    else if (!gains(l, &doc) || !parameters(l, &doc))
        message = "invalid LQR parameters or gains (requires three 4x12 matrices and a 40 degree hip scale)";
    else if (!layout(cfg, l))
        message = "LQR observation terms, joint order or hip scales do not match the controller";
    json_free(&doc);
    if (message) {
        snprintf(error, POLICY_ERROR_SIZE, "%s", message);
        free(l);
        return NULL;
    }
    l->clip = cfg->clip;
    policy_lqr_reset(l);
    return l;
}

void policy_lqr_close(policy_lqr_t *l)
{
    free(l);
}

void policy_lqr_reset(policy_lqr_t *l)
{
    l->s = (lqr_state_t){.mode = -1};
}

static double f32(double x)
{
    return (float)x;
}

static double sinc(double x)
{
    double y = M_PI * (x != 0 ? x : 1e-20);
    return sin(y) / y;
}

static void cross(const double *a, const double *b, double out[3])
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static double norm(const double *v)
{
    return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static double dot(const double *a, const double *b)
{
    double sum = 0;
    for (size_t i = 0; i < 10; ++i)
        sum += a[i] * b[i];
    return sum;
}

static double unit(double x)
{
    return policy_clamp(x, 0, 1);
}

static double wheel(double x)
{
    return f32(policy_clamp(x, -wheel_limit, wheel_limit));
}

static bool gravity(policy_lqr_t *l, const double *f)
{
    lqr_state_t *s = &l->s;
    if (s->tick == 0) {
        memcpy(s->g, f + 3, sizeof(s->g));
    } else {
        double ang[3], cr[3], cr2[3];
        for (size_t i = 0; i < 3; ++i)
            ang[i] = -(s->gyro[i] + f[i]) * .005;
        double theta = norm(ang), a = sinc(theta / M_PI), v = sinc(theta / (2 * M_PI));
        double b = .5 * (v * v);
        cross(ang, s->g, cr);
        cross(ang, cr, cr2);
        for (size_t i = 0; i < 3; ++i)
            s->g[i] += a * cr[i] + b * cr2[i];
        if (norm(f) < .5 && fabs(f[17]) < .12) {
            double alpha = s->direction >= 0 ? l->quiet_front : l->quiet_rear;
            for (size_t i = 0; i < 3; ++i)
                s->g[i] += alpha * (f[i + 3] - s->g[i]);
        }
        double n = norm(s->g);
        if (!isfinite(n) || n <= 0)
            return false;
        for (size_t i = 0; i < 3; ++i)
            s->g[i] /= n;
    }
    memcpy(s->gyro, f, sizeof(s->gyro));
    s->pitch = atan2(s->g[0], -s->g[2]);
    return true;
}

static void update_mode(lqr_state_t *s, const double *f)
{
    double p = s->pitch, roll = atan2(-s->g[1], -s->g[2]);
    bool slow = fabs(p) < RAD(3) && fabs(roll) < RAD(3) && fabs(f[1]) < .5 &&
                fabs(f[6] - f[7]) < RAD(5);
    if (s->mode < 0) {
        s->mode = slow ? HOLD : RECOVERY;
        s->blend = slow ? 1 : 0;
        s->anchor = f[16];
        s->direction = p >= 0 ? 1 : -1;
    }
    int before = s->mode;
    if (s->mode != RECOVERY && (fabs(p) > RAD(10) || fabs(roll) > RAD(8) || fabs(f[1]) > 2.5)) {
        s->mode = RECOVERY;
        s->ready = 0;
        s->blend = 0;
        s->direction = p >= 0 ? 1 : -1;
    }
    s->ready = s->mode == RECOVERY && slow ? s->ready + 1 : 0;
    if (s->mode == RECOVERY && s->ready >= 8) {
        s->mode = HANDOVER;
        s->anchor = f[16];
    }
    if (s->mode == HANDOVER) {
        s->blend = fmin(1, s->blend + 1.0 / 30);
        if (s->blend >= 1 - 1e-12)
            s->mode = HOLD;
    }
    s->transitions += s->mode != before;
}

static void shaped_recovery(policy_lqr_t *l, const double *f, double *out)
{
    lqr_state_t *s = &l->s;
    double p = s->pitch, w = f[1], bl = s->blend;
    double yaw = atan2(f[18], f[19]), yaw_adjust = 2 * yaw + .3 * f[2];
    double wheel_speed = (f[14] + f[15]) * .5, mean_hip = (f[6] + f[7]) * .5;
    double mean_hip_rate = (f[10] + f[11]) * .5;
    const double (*kh)[10] = l->gain[HOLD_GAINS];
    const double (*k)[10] = l->gain[s->direction >= 0 ? FRONT_GAINS : REAR_GAINS];
    double state[] = {f[16] - s->anchor, p, f[6], f[7], yaw, f[17], w, f[10], f[11], f[2]};
    double rec[] = {0, p, f[6], f[7], yaw * unit((RAD(20) - fabs(p)) / RAD(12)),
                    f[17], w, f[10], f[11], f[2]};
    double capture[4];
    for (size_t i = 0; i < 4; ++i)
        capture[i] = -dot(k[i], rec);
    for (size_t i = 2; i < 4; ++i) {
        double u = capture[i] * (1 - bl) + (-dot(kh[i], state)) * bl;
        out[i] = f32(policy_clamp(u, -wheel_rad_s, wheel_rad_s) / 60);
    }

    /* Capture blend, then the hold observer's correction using measured pitch. */
    double surface = sin(p) + l->anticipation * w + w * fabs(w) / (2 * l->stop_accel);
    double common = l->phase_follow * wheel_speed + l->surface_gain * surface;
    double region = l->rear_only && s->direction >= 0 ? 1 : unit((fabs(p) - l->inner) / l->inner_span);
    double weight = region * (1 - bl);
    double pm = atan2(f[3], -f[5]);
    for (size_t i = 2; i < 4; ++i) {
        double turn = i == 2 ? yaw_adjust : -yaw_adjust;
        out[i] = wheel(f32((common + turn) / 60 * weight + out[i] * (1 - weight)));
        double correction = -(pm - p) * kh[i][1] * bl;
        out[i] = wheel(f32(out[i] + correction / 60));
    }

    /* Wide hip stage replaces the hybrid hip output. */
    double hips[] = {capture[0], capture[1]}, scale = l->hip_scale;
    if (l->wide_geometric) {
        double ref = policy_clamp(l->wide_pitch * p, -scale, scale), diff = f[6] - f[7];
        hips[0] = ref - l->wide_asym * diff - l->wide_rate * f[10];
        hips[1] = ref + l->wide_asym * diff - l->wide_rate * f[11];
    }
    state[1] = pm;
    for (size_t i = 0; i < 2; ++i)
        out[i] = f32(policy_clamp(hips[i] * (1 - bl) + (-dot(kh[i], state)) * bl, -scale, scale) / scale);

    /* Rear and front wheel surfaces have different lean and rate gains. */
    bool rear = s->direction < 0;
    double lean = p - l->rear_hip * mean_hip, rate = w - l->rear_hip_rate * mean_hip_rate;
    double desired = policy_clamp(-l->rear_velocity * f[17] / l->rear_pitch, -l->rear_max_ref, l->rear_max_ref);
    common = l->rear_follow * wheel_speed + l->rear_pitch * (sin(lean) - sin(desired)) + l->rear_rate * rate;
    double angle_region = fmax(unit((fabs(p) - RAD(3)) / RAD(7)), unit((fabs(w) - .3) / .7));
    double velocity_region = unit((fabs(f[17]) - .08) / .12);
    region = l->rear_velocity_gate ? fmax(angle_region, velocity_region) : angle_region;
    weight = (rear ? 1 : 0) * (1 - bl) * region;
    out[2] = wheel(weight * ((common + yaw_adjust) / 60) + (1 - weight) * out[2]);
    out[3] = wheel(weight * ((common - yaw_adjust) / 60) + (1 - weight) * out[3]);

    for (size_t i = 0; i < 2; ++i) {
        double target = f32(out[i] * f32(scale));
        if (s->tick == 0)
            s->hip[i] = f[6 + i];
        if (rear && bl < 1) {
            target = s->hip[i] + policy_clamp(target - s->hip[i], -l->rear_slew, l->rear_slew);
            out[i] = f32(policy_clamp(target / scale, -1, 1));
        }
        s->hip[i] = target;
    }

    lean = p - l->front_hip * mean_hip;
    rate = w - l->front_hip * mean_hip_rate;
    common = wheel_speed + l->front_pitch * sin(lean) + l->front_rate * rate;
    common += l->front_stopping * rate * fabs(rate);
    weight = (rear ? 0 : 1) * (1 - bl) * fmax(angle_region, velocity_region);
    out[2] = wheel(weight * ((common + yaw_adjust) / 60) + (1 - weight) * out[2]);
    out[3] = wheel(weight * ((common - yaw_adjust) / 60) + (1 - weight) * out[3]);
}

static void commanded_motion(policy_lqr_t *l, const double *f, double *out)
{
    lqr_state_t *s = &l->s;
    double yaw = atan2(f[18], f[19]);
    s->active = s->tick * .01 >= 5 && s->mode == HOLD;
    double v = s->active ? policy_clamp(f[24], -.5, .5) : 0;
    double w = s->active ? policy_clamp(f[25], -1, 1) : 0;
    s->velocity[0] += policy_clamp(v - s->velocity[0], -l->dv[0], l->dv[0]);
    s->velocity[1] += policy_clamp(w - s->velocity[1], -l->dv[1], l->dv[1]);
    if (!s->active) {
        s->reference_x = f[16];
        s->reference_yaw = yaw;
        return;
    }
    s->reference_x = policy_clamp(s->reference_x + s->velocity[0] * .01, f[16] - .15, f[16] + .15);
    s->reference_yaw += s->velocity[1] * .01;
    double e = yaw - s->reference_yaw;
    double x[] = {f[16] - s->reference_x, atan2(f[3], -f[5]), f[6], f[7], atan2(sin(e), cos(e)),
                  f[17] - s->velocity[0], f[1], f[10], f[11], f[2] - s->velocity[1]};
    double u[4];
    for (size_t i = 0; i < 4; ++i)
        u[i] = -dot(l->gain[HOLD_GAINS][i], x);
    u[2] += s->velocity[0] / l->radius - s->velocity[1] * l->track / (2 * l->radius);
    u[3] += s->velocity[0] / l->radius + s->velocity[1] * l->track / (2 * l->radius);
    out[0] = f32(policy_clamp(u[0] / l->hip_scale, -1, 1));
    out[1] = f32(policy_clamp(u[1] / l->hip_scale, -1, 1));
    out[2] = wheel(u[2] / 60);
    out[3] = wheel(u[3] / 60);
}

int policy_lqr_step(policy_lqr_t *l, const double *f, double *action)
{
    for (size_t i = 0; i < 24u + 2u * l->motion; ++i)
        if (!isfinite(f[i]))
            return -1;
    if (!gravity(l, f))
        return -1;
    update_mode(&l->s, f);
    shaped_recovery(l, f, action);
    if (l->motion)
        commanded_motion(l, f, action);
    ++l->s.tick;
    for (size_t i = 0; i < 4; ++i) {
        if (!isfinite(action[i]))
            return -1;
        action[i] = policy_clamp(action[i], -l->clip, l->clip);
    }
    return 0;
}

void policy_lqr_status(const policy_lqr_t *l, policy_lqr_status_t *status)
{
    const lqr_state_t *s = &l->s;
    *status = (policy_lqr_status_t){
        s->mode, s->direction, s->blend, s->pitch, {s->velocity[0], s->velocity[1]},
        s->transitions, l->motion, s->active
    };
}
