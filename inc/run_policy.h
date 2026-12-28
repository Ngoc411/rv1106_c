/* The policy runner (run_policy.c). Every run_policy_* program is this one with another default model: each runs every
 * policy.json type (cpu, rknn, npu_multi, lqr). */
#ifndef RUN_POLICY_H
#define RUN_POLICY_H

#include "policy_mlp.h"

int run_policy_main(int argc, char **argv);
int run_with_camera_main(int argc, char **argv, int (*runner)(int, char **));

/* Called by run_policy_main's control loop once per cycle with feedback, just before the observation
 * frame is built: it may replace the operator command (cmd[CMD_VX], cmd[CMD_WZ]), e.g. the follow model of
 * run_policy_mlp_follow. now: CLOCK_MONOTONIC seconds when the motor feedback and the IMU were in. */
typedef void (*policy_command_hook_t)(void *user, const policy_config_t *cfg, double now,
                                      const int16_t feedback[ESP_FEEDBACK_COUNT], const double gyro[3],
                                      const double gravity[3], double cmd[CMD_COUNT]);
void run_policy_set_command_hook(policy_command_hook_t hook, void *user);
/* The model run_policy_main loads without --model (config/runner.h). */
void run_policy_set_default_model(const char *folder);
/* The limits run_policy_main uses instead of DRIVE_LIMITS (config/limits.h); --max-speed still goes on top. */
void run_policy_set_limits(const speed_limits_t *limits);

#endif
