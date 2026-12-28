/* Settings of the policy runner that are not limits: default models, start-up checks, command port. */
#ifndef CONFIG_RUNNER_H
#define CONFIG_RUNNER_H

/* the model each program loads without --model */
#define MODEL_MLP_CPU "models/rbr1_6699_cpu"            /* run_policy_mlp_cpu, run_with_camera_rl-cpu, the MLP follow ones */
#define MODEL_MLP_RKNN "hwq14c2000_recovery4n_v1_20261202"                          /* run_policy_mlp */
#define MODEL_GRU "models/balance/rbr1_w100_gru256_stand_nodelay_0plus600_600_cpu"          /* run_policy_gru_cpu */
#define MODEL_GRU_SWITCH "models/motion/rbr1_oldbody_bigwheel_multiexpert600_terrain6500_recovery14600_cpu"
                                                        /* run_policy_gru_switch_cpu, run_policy_gru_follow_alg */
#define MODEL_GRU_NPU "models/rknn/rbr1_oldbody_bigwheel_multiexpert400_motion3500_recovery14600_npu"

#define INIT_TOL_DEG 10                 /* start-up: a joint may be this far from the start pose */
#define INIT_FEEDBACK_TRIES 5
#define GAINS_TRIES 3
#define LOST_STOP_S 0.2                 /* no motor feedback for this long: stop */

#define UDP_PORT 9870                   /* --command-source udp, and gamepad_blt */
#define UDP_TIMEOUT_S 0.5               /* no packet for this long: command 0 */

#endif
