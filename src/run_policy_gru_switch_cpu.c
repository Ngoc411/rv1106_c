/*
 * run_policy_gru_switch_cpu: the CPU runner for the "RBR1MIX\1" policy.f32 models, by default the terrain + recovery
 * multi-expert models/motion/rbr1_oldbody_bigwheel_multiexpert600_terrain6500_recovery14600_cpu.
 *
 * Two GRUs are in that file: terrain (drives) and recovery (gets up). Each 10 ms tick a small trained selector picks
 * the one that runs. After a fall the stick is locked; let go of it to drive again. How it works: policy_switch.h.
 *
 * It also runs the rule-switched and the drive-and-recover models (policy_drive.h) and plain GRU models. Observation,
 * gains, gamepad, logging and every option are the same as run_policy_gru_cpu (see --help).
 */
#include "config/runner.h"
#include "policy_cpu.h"

int main(int argc, char **argv)
{
    policy_cpu_require(POLICY_CPU_GRU);
    run_policy_set_default_model(MODEL_GRU_SWITCH);
    return run_policy_cpu_main(argc, argv);
}
