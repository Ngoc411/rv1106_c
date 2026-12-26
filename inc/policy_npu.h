#ifndef POLICY_NPU_H
#define POLICY_NPU_H

#include "policy_mlp.h"

/* policy.json type "npu_multi": the split GRU folders in models/rknn/ (..._npu), run by run_policy_gru_npu.
 *
 *   motion_gates.rknn, recovery_gates.rknn   int16: input[109], state[256] -> the six gate sums [256] of a GRU
 *   motion_mlp.rknn, recovery_mlp.rknn       int16: state[256] -> actions[6]
 *   selector.rknn                            int16: [129] -> [2], which GRU runs (policy_switch.h)
 *   npu_policy.bin                           "RBR1NPU\1", float32: the 17 switch parameters of policy_switch.h, then
 *                                            mean and 1 / std of the motion [109], recovery [109], selector [129] input
 *
 * The NPU does the matrix products; the sigmoids, the tanh and the GRU state stay on the CPU in float32. */
typedef enum {
    POLICY_NPU_MULTI,             /* the selector picks motion or recovery on every tick */
    POLICY_NPU_MOTION,            /* only the driving GRU; it does not get up after a fall */
    POLICY_NPU_RECOVERY           /* only the get-up GRU; the command is always 0 */
} policy_npu_expert_t;

typedef struct policy_npu policy_npu_t;

/* After policy_config_load. One expert alone needs what the switch does for it in multi mode, so this sets the
 * command ramp (motion) or the zero command and the odometry gate (recovery) in cfg from npu_policy.bin.
 * In every mode the actions are clipped to -1 .. 1. */
int policy_npu_select(policy_config_t *cfg, policy_npu_expert_t expert, char error[POLICY_ERROR_SIZE]);

/* library: librknnmrt.so, NULL = the board's. Loads only the networks of cfg's expert. */
policy_npu_t *policy_npu_open(const policy_config_t *cfg, const char *library, char error[POLICY_ERROR_SIZE]);
void policy_npu_close(policy_npu_t *model);
void policy_npu_describe(const policy_npu_t *model, char *text, size_t size);
/* One 10 ms tick: the 109 raw inputs -> 6 actions. When supplied, phases receives the seconds of all input syncs,
 * NPU runs and output syncs of the tick. -1: the NPU failed, the actions are not valid. */
int policy_npu_run(policy_npu_t *model, const float *obs, double *actions, char error[POLICY_ERROR_SIZE],
                   double phases[3]);
/* Replays the folder's test_case.bin (recorded inputs with float32 answers) in multi mode and prints PASS or FAIL. */
int policy_npu_replay(policy_npu_t *model, const char *path);

#endif
