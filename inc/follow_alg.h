/* Balance with a CPU policy and follow one person with two PID controllers. See follow_alg.c. */
#ifndef FOLLOW_ALG_H
#define FOLLOW_ALG_H

#include "policy_cpu.h"
#include "run_policy.h"

/* kind: the weights files to accept; model: the balance model without --model. Returns the exit code. */
int follow_alg_main(int argc, char **argv, const char *model);

#endif
