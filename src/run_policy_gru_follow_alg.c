/*
 * run_policy_gru_follow_alg: balances with a GRU model as run_policy_gru_switch_cpu does, and follows one person with
 * two PID controllers on the camera image. The program is follow_alg.c; its settings are in inc/config/ (see --help).
 */
#include "config/runner.h"
#include "follow_alg.h"

int main(int argc, char **argv)
{
    return follow_alg_main(argc, argv, POLICY_CPU_GRU, MODEL_GRU_SWITCH);
}
