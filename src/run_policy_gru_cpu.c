/*
 * run_policy_gru_cpu: the CPU runner (run_policy_mlp_cpu) for the GRU actors, "RBR1GRU\1" policy.f32
 * (models/rbr1_w100_gru256_*_cpu): host_normalization.json -> torch.nn.GRU 109 -> 256, one step per control
 * tick, hidden state zero at start -> actor MLP 256 -> 256 -> 256 -> 128 (ELU) -> 6 actions. Observation,
 * actions, gains, gamepad, logging and every option are the same as run_policy_mlp_cpu (see --help).
 * It also runs the "RBR1MIX\1" models; run_policy_gru_switch_cpu is the same program with one of those as default.
 * The weights layout is in policy_cpu.c. It runs only GRU models; run_policy_mlp_cpu refuses them.
 */
#include "config/runner.h"
#include "policy_cpu.h"

int main(int argc, char **argv)
{
    policy_cpu_require(POLICY_CPU_GRU);
    run_policy_set_default_model(MODEL_GRU);
    return run_policy_cpu_main(argc, argv);
}
