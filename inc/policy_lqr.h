#ifndef POLICY_LQR_H
#define POLICY_LQR_H

#include "policy_mlp.h"

typedef struct policy_lqr policy_lqr_t;

typedef struct {
    int mode, direction;
    double blend, pitch, velocity[2];
    unsigned long transitions;
    bool motion, active;
} policy_lqr_status_t;

policy_lqr_t *policy_lqr_open(const policy_config_t *cfg, char error[POLICY_ERROR_SIZE]);
void policy_lqr_close(policy_lqr_t *lqr);
void policy_lqr_reset(policy_lqr_t *lqr);
int policy_lqr_step(policy_lqr_t *lqr, const double *frame, double *action);
void policy_lqr_status(const policy_lqr_t *lqr, policy_lqr_status_t *status);

#endif
