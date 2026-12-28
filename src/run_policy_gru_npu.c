/*
 * run_policy_gru_npu: the policy runner for the split GRU models on the NPU (policy.json type "npu_multi"), by default
 * models/rknn/rbr1_oldbody_bigwheel_multiexpert400_motion3500_recovery14600_npu.
 *
 *   run_policy_gru_npu                      multi-expert: a trained selector picks motion or recovery each 10 ms tick.
 *                                           After a fall the stick is locked; let go of it to drive again
 *   run_policy_gru_npu --expert motion      only the driving GRU
 *   run_policy_gru_npu --expert recovery    only the get-up GRU, command 0
 *   run_policy_gru_npu --check              no motors: load the networks and replay the folder's test_case.bin
 *
 * Observation, gains, gamepad, logging and the other options are the same as run_policy_gru_switch_cpu (see --help).
 * The board has one NPU: a camera program with YOLO running at the same time delays the control loop.
 * The files of a model folder and how it runs: policy_npu.h.
 * With --model it runs every other model folder too (cpu, rknn, lqr), as all run_policy_* programs.
 */
#include "config/runner.h"
#include "run_policy.h"

int main(int argc, char **argv)
{
    run_policy_set_default_model(MODEL_GRU_NPU);
    return run_policy_main(argc, argv);
}
