#ifndef POLICY_MLP_H
#define POLICY_MLP_H

#include <limits.h>

#include "command.h"
#include "config/robot.h"
#include "esp_link.h"

#define POLICY_ERROR_SIZE 512

typedef enum {
    OBS_GYRO, OBS_GRAVITY, OBS_GRAVITY_XY, OBS_PITCH_RATE, OBS_YAW_RATE,
    OBS_JOINT_POS, OBS_JOINT_VEL, OBS_LAST_ACTION, OBS_LAST_FILTERED,
    OBS_ODOM_X, OBS_ODOM_V, OBS_YAW, OBS_YAW_SIN_COS, OBS_PITCH_ERROR,
    OBS_HIP_ERROR, OBS_KNEE_ERROR, OBS_HIP_RATE, OBS_KNEE_RATE,
    OBS_COMMAND, OBS_COMMAND_XYZ, OBS_HEIGHT, OBS_STOP_X, OBS_YAW_ERROR,
    OBS_LAST_WHEEL_HIP_FILTERED, OBS_HEIGHT_INPUT, OBS_LAST_KNEE_FILTERED,
    OBS_LAST_RAW, OBS_CONSTANT, OBS_TERM_COUNT
} obs_kind_t;

enum { OBS_NEEDS_COMMAND = 1, OBS_NEEDS_ODOM = 2, OBS_NEEDS_MOTION = 4,
       OBS_NEEDS_FILTER = 8, OBS_NEEDS_HEIGHT = 16 };

/* Live body-height command (obs term height_input): a target in mm from the height receiver, slewed every
 * policy step; the observation is (slewed - neutral) / scale. */
typedef struct {
    double neutral_mm, scale_mm;
    double min_mm, max_mm, rate_mm_s;   /* config/limits.h, unless the term has limits_mm, rate_mm_s */
} policy_height_t;

/* obs.odom_gate (recovery models): odometry columns off ([0, 0, 0, 1]) until the body has been level and still
 * for enable_ticks ticks; then rebased and faded in over slew_s; off again (and masked in the whole history) when
 * the tilt or the pitch/roll rate passes the keep limits */
typedef struct {
    bool on;
    double enable_tilt_deg, enable_rate, keep_tilt_deg, keep_rate, slew_s;
    unsigned enable_ticks;
} policy_odom_gate_t;

/* obs.layout: how the frames of the history become the model input */
typedef enum {
    POLICY_LAYOUT_PLAIN,          /* every frame value of every history frame (frame_major / term-major) */
    POLICY_LAYOUT_COMPACT132,     /* stand132: see policy_stack_init */
    POLICY_LAYOUT_KNEE109         /* pose100 2499 / recovery20: 4 x 25, 4 knee pairs, 1 zero (height input) */
} policy_layout_t;

typedef struct {
    const char *name;
    size_t width;                 /* zero means one value per action (constant: as many as its list) */
    unsigned needs;
    const char *columns[ESP_ACTION_COUNT];
} obs_definition_t;

extern const obs_definition_t POLICY_TERMS[OBS_TERM_COUNT];
extern const int POLICY_JOINT_SIGN[ESP_ACTION_COUNT];
extern const double POLICY_COUNTS_PER_RAD;

enum { POLICY_TERM_MAX = 32 };    /* the most values of one term */
typedef struct {
    obs_kind_t kind;
    size_t start, width;          /* in the frame buffer: frame terms first, then obs.context terms */
    size_t source;                /* values the term has before "select" (width without it) */
    bool context;                 /* appended once after the history instead of stacked per frame */
    double reference[4];
    /* "select", "clip", "scale" of the term, in this order: value[i] = clip(source[select[i]]) * scale[i] */
    bool custom;
    unsigned char select[POLICY_TERM_MAX];
    double clip[2], scale[POLICY_TERM_MAX];
    double constant[POLICY_TERM_MAX];     /* the constant term */
} obs_term_t;

typedef struct {
    char path[PATH_MAX], model_path[PATH_MAX], about[256];
    /* policy.alternate / policy.selector (CPU only): a second actor and the first-tick selector between them */
    char alt_path[PATH_MAX], selector_path[PATH_MAX];
    double selector_min_pitch_deg;
    bool lqr, cpu;
    bool npu;                     /* type "npu_multi": policy_npu.h; the backend normalizes the inputs */
    bool rknn;                    /* type "rknn": policy_rknn.h; the names of its tensors, all optional */
    char rknn_input[64], rknn_output[64], rknn_states[4][2][64];
    size_t n_rknn_states;
    int npu_expert;               /* policy_npu_expert_t, set by policy_npu_select */
    double rate, period;
    double joint_zero[2], pose[4];
    size_t n_actions;
    int joint[ESP_ACTION_COUNT];
    /* target = pose + scale * action, or scale_neg * action for a negative action (two-slope CAD mapping;
     * scale_neg = scale unless the action sets it) */
    double scale[ESP_ACTION_COUNT], scale_neg[ESP_ACTION_COUNT], clip, alpha[ESP_ACTION_COUNT];
    double clip_lo[ESP_ACTION_COUNT], clip_hi[ESP_ACTION_COUNT];   /* per action: its "clip", else +-action_clip */
    bool filter, smooth;
    esp_gains_t gains[ESP_ACTION_COUNT];
    bool commands;
    speed_limits_t limits;        /* set by the runner: config/limits.h, --max-speed */
    double trained_vx[2], trained_wz[2];    /* commands.vx_range / wz_range: only for the startup note */
    policy_height_t height;
    bool frame_major, newest_first, measured_dt;
    /* obs.layout "compact132": 6 frames of the 25 RBR1 values + 2 knee filter states, packed newest first as
     * 4 full 25-value frames (100), their 4 knee pairs (8), then 2 older records of joint_vel, the wheel/hip
     * filter states and the knee pair (2 x 12); input 93 (oldest full frame's cos heading error) is zero.
     * "knee109": 4 frames of the same 27 values: 4 x 25, the 4 knee pairs, then input 108 = the one obs.context value
     * (height_input), or 0 without obs.context */
    policy_layout_t layout;
    policy_odom_gate_t gate;
    size_t odom_cols[4];          /* frame index of odom_x_since_stop, odom_v, sin and cos yaw error (gate) */
    /* n_frame values per stacked frame; n_context values appended once after the history;
     * the frame buffer holds n_values = n_frame + n_context; the model input is n_obs values */
    size_t n_terms, n_frame, n_context, n_values, n_obs, history;
    unsigned needs;
    obs_term_t *terms;
    double *pre_scale, *mean, *divisor;
} policy_config_t;

/* arg: a policy.json or its folder, as given, under here, or by the folder's name in here/models/ or here/models/GROUP/ */
int policy_resolve(const char *arg, const char *here, char path[PATH_MAX]);
int policy_config_load(policy_config_t *cfg, const char *path, char error[POLICY_ERROR_SIZE]);
void policy_config_free(policy_config_t *cfg);
void policy_obs_columns(const policy_config_t *cfg, size_t i, char *out, size_t size);

typedef struct {
    bool have_odom, have_motion;
    double previous_time, wheel_angle, wheel_speed, yaw, odom_origin;
    double yaw_ref, stop_origin, previous_vx, previous_wz;
    double filtered[ESP_ACTION_COUNT];
    double raw_action[ESP_ACTION_COUNT];  /* set by the runner: the last network output, before the clip */
    bool gate_on, mask_history;   /* obs.odom_gate: odometry on; it went off this tick (mask the history) */
    unsigned gate_count, gate_ticks;  /* level/still ticks while off; ticks since it went on */
    bool have_height;
    double height_target_mm;      /* set by the runner; 0 = the neutral height */
    double height_mm;             /* the slewed height */
} policy_obs_t;

void policy_frame(const policy_config_t *cfg, policy_obs_t *state,
                  const int16_t feedback[ESP_FEEDBACK_COUNT], const double gyro[3],
                  const double gravity[3], const double cmd[CMD_COUNT], const double *last_action,
                  double now, double *frame);
enum { OBS_TIME_JOINTS, OBS_TIME_COMMAND, OBS_TIME_ODOMETRY, OBS_TIME_ACTION_HISTORY, OBS_TIME_SHARED_COUNT };
/* Seconds for the shared preparation stages above, then one per configured observation term. */
void policy_frame_timed(const policy_config_t *cfg, policy_obs_t *state,
                        const int16_t feedback[ESP_FEEDBACK_COUNT], const double gyro[3],
                        const double gravity[3], const double cmd[CMD_COUNT], const double *last_action,
                        double now, double *frame, double *phase_times);
void policy_smooth(const policy_config_t *cfg, const double *action, double *filtered);
void policy_motors(const policy_config_t *cfg, const double *action, int16_t out[ESP_ACTION_COUNT]);
void policy_hold(const int16_t *feedback, int16_t out[ESP_ACTION_COUNT]);
double policy_clamp(double value, double low, double high);

typedef struct {
    bool initialized;
    bool mask_odom;               /* set before stacking: overwrite the odom columns of every history frame */
    size_t newest;
    double *frames;
    int16_t *quantized;
    size_t *order;
    double scale, reciprocal;
} policy_stack_t;

int policy_stack_init(policy_stack_t *stack, const policy_config_t *cfg);
void policy_stack_free(policy_stack_t *stack);
int policy_stack_float(policy_stack_t *stack, const policy_config_t *cfg, const double *frame, float *out);
int policy_quantize(policy_stack_t *stack, const policy_config_t *cfg, const double *frame,
                    double scale, int32_t zero, int16_t *out);
/* output: the network's values; action: the same after the clip of each action */
void policy_dequantize(const policy_config_t *cfg, const int16_t *raw, double scale,
                       int32_t zero, double *output, double *action);
/* n_obs model inputs before the normalizer (a test case) -> what the network gets; no history */
void policy_normalize(const policy_config_t *cfg, const float *obs, float *out);
void policy_normalize_quantized(const policy_config_t *cfg, const float *obs, double scale, int32_t zero,
                                int16_t *out);

#endif
