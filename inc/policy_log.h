#ifndef POLICY_LOG_H
#define POLICY_LOG_H

#include <stdio.h>

#include "policy_lqr.h"

typedef enum { LOG_INPUT_NONE, LOG_INPUT_CSV, LOG_INPUT_BINARY } policy_log_input_t;

typedef struct {
    FILE *csv, *binary;
    char path[PATH_MAX];
    size_t rows, flush_every;
    float *binary_row;
    policy_log_input_t input;
    const policy_config_t *cfg;
} policy_log_t;

void policy_log_open(policy_log_t *log, const char *folder, const policy_config_t *cfg,
                     policy_log_input_t input, const policy_lqr_t *lqr, const char *model,
                     const char *imu, const char *source, const char *program);
void policy_log_cycle(policy_log_t *log, double time, size_t step, bool fb_ok, const char *sent,
                      const int16_t *feedback, const double *frame, const double *action,
                      const double *smoothed, const int16_t *motor, const int16_t *raw_input,
                      double input_scale, int32_t input_zero, const float *float_input, const policy_lqr_t *lqr);
void policy_log_close(policy_log_t *log);

#endif
