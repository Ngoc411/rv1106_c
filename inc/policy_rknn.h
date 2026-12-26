#ifndef POLICY_RKNN_H
#define POLICY_RKNN_H

#include "policy_mlp.h"

typedef struct policy_rknn policy_rknn_t;

policy_rknn_t *policy_rknn_open(const policy_config_t *cfg, const char *library,
                                char error[POLICY_ERROR_SIZE]);
void policy_rknn_close(policy_rknn_t *model);
void policy_rknn_describe(const policy_rknn_t *model, char *text, size_t size);
int16_t *policy_rknn_input(policy_rknn_t *model, double *scale, int32_t *zero);
const int16_t *policy_rknn_output(const policy_rknn_t *model, double *scale, int32_t *zero);
/* When supplied, phases receives seconds for input sync, the RKNN call and output sync. */
int policy_rknn_run(policy_rknn_t *model, char error[POLICY_ERROR_SIZE], double phases[3]);

#endif
