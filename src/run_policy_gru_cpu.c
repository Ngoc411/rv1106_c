/* run_policy_gru_cpu: the policy runner (run_policy.c); without --model it loads MODEL_GRU of config/runner.h.
 * It runs every model folder: the type in policy.json (cpu, rknn, npu_multi, lqr) picks CPU or NPU. */
#include "config/runner.h"
#include "run_policy.h"

int main(int argc, char **argv)
{
    run_policy_set_default_model(MODEL_GRU);
    return run_policy_main(argc, argv);
}
