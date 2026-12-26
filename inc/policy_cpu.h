#ifndef POLICY_CPU_H
#define POLICY_CPU_H

#include "policy_mlp.h"

/* Folded RBR1 actor exported by tools/export_policy_cpu.py: four newest-first 25-value frames, optionally
 * followed by obs.context values (e.g. the height input: 101), or the compact132 (132) / knee109 (109) layouts, -> 4 actions
 * (wheels, hips) or 6 (+ knees). The yaw branch reads the first 25 inputs (the newest frame) in both. */
enum { POLICY_CPU_FRAME = 25, POLICY_CPU_MAX_OBS = 132, POLICY_CPU_MAX_ACTIONS = ESP_ACTION_COUNT };
typedef struct policy_cpu policy_cpu_t;

/* Which weights files policy_cpu_open accepts: the folded MLPs (RBR1F32, the default) or only the GRU actors
 * (RBR1GRU, run_policy_gru_cpu). Call before opening. */
typedef enum { POLICY_CPU_MLP, POLICY_CPU_GRU } policy_cpu_kind_t;
void policy_cpu_require(policy_cpu_kind_t kind);
bool policy_cpu_is_gru(const policy_cpu_t *model);

policy_cpu_t *policy_cpu_open(const policy_config_t *cfg, char error[POLICY_ERROR_SIZE]);
/* the same with another weights file of the same shape (policy.alternate) */
policy_cpu_t *policy_cpu_open_file(const policy_config_t *cfg, const char *path, char error[POLICY_ERROR_SIZE]);
void policy_cpu_close(policy_cpu_t *model);
/* obs: the model's n_obs inputs; actions: its n_actions outputs (the sizes policy_cpu_open checked).
 * A GRU model also advances its hidden state: call once per control tick. */
void policy_cpu_run(policy_cpu_t *model, const float *obs, double *actions);
/* The state update of a torch.nn.GRU with h hidden values, given the gate sums [3 h], gates r, z, n:
 * wi = Wi x + bi, wh = Wh state + bh. */
void policy_gru_update(const float *wi, const float *wh, float *state, size_t h);

/* For a command hook: the open RBR1MIX model has fallen or is getting up; it drives again only after the command has
 * been near 0. False for the other models. */
bool policy_cpu_locked(void);

/* recovery20: the first-tick selector between policy.path (base) and policy.alternate (policy.selector) */
typedef struct policy_selector policy_selector_t;
policy_selector_t *policy_selector_open(const policy_config_t *cfg, char error[POLICY_ERROR_SIZE]);
void policy_selector_close(policy_selector_t *selector);
/* frame: the newest raw frame; base, alt: both actors' raw (unclipped) actions; out: the 6 forecasts.
 * Returns 1 for the alternate, 0 for the base. */
int policy_selector_choose(const policy_selector_t *selector, const double *frame, const double *base,
                           const double *alt, double out[6], double *score);

int run_with_camera_main(int argc, char **argv, int (*cpu_runner)(int, char **));
int run_policy_cpu_main(int argc, char **argv);

/* Called by run_policy_cpu_main's control loop once per cycle with feedback, just before the observation
 * frame is built: it may replace the operator command (cmd[CMD_VX], cmd[CMD_WZ]), e.g. the follow model of
 * run_policy_mlp_follow. now: CLOCK_MONOTONIC seconds when the motor feedback and the IMU were in. */
typedef void (*policy_command_hook_t)(void *user, const policy_config_t *cfg, double now,
                                      const int16_t feedback[ESP_FEEDBACK_COUNT], const double gyro[3],
                                      const double gravity[3], double cmd[CMD_COUNT]);
void run_policy_set_command_hook(policy_command_hook_t hook, void *user);
/* The model run_policy_cpu_main loads without --model (config/runner.h). */
void run_policy_set_default_model(const char *folder);
/* The limits run_policy_cpu_main uses instead of DRIVE_LIMITS (config/limits.h); --max-speed still goes on top. */
void run_policy_set_limits(const speed_limits_t *limits);

#endif
