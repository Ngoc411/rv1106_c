#ifndef POLICY_CPU_H
#define POLICY_CPU_H

#include "policy_mlp.h"

/* policy.json type "cpu": float32 weights, run on the CPU. The header of the file says what it is (policy_cpu.c):
 * a folded RBR1 MLP (RBR1F32), a GRU + MLP (RBR1GRU), GRUs with a switch or a command filter (RBR1MIX), or any stack
 * of dense, GRU and LSTM layers (RBR1NET). The observation may have any layout with the inputs of the file; only
 * RBR1MIX needs layout knee109, 6 actions and 100 Hz. */
enum { POLICY_CPU_FRAME = 25, POLICY_CPU_MAX_OBS = 1024, POLICY_CPU_MAX_ACTIONS = ESP_ACTION_COUNT };
typedef struct policy_cpu policy_cpu_t;

const char *policy_cpu_name(const policy_cpu_t *model);
/* States and switches as after opening */
void policy_cpu_reset(policy_cpu_t *model);

policy_cpu_t *policy_cpu_open(const policy_config_t *cfg, char error[POLICY_ERROR_SIZE]);
/* the same with another weights file of the same shape (policy.alternate) */
policy_cpu_t *policy_cpu_open_file(const policy_config_t *cfg, const char *path, char error[POLICY_ERROR_SIZE]);
void policy_cpu_close(policy_cpu_t *model);
/* obs: the model's n_obs inputs; actions: its n_actions outputs (the sizes policy_cpu_open checked).
 * A model with states (GRU, LSTM) also advances them: call once per control tick. */
void policy_cpu_run(policy_cpu_t *model, const float *obs, double *actions);
/* The state update of a torch.nn.GRU with h hidden values, given the gate sums [3 h], gates r, z, n:
 * wi = Wi x + bi, wh = Wh state + bh. */
void policy_gru_update(const float *wi, const float *wh, float *state, size_t h);

/* For a command hook: the open RBR1MIX model has fallen or is getting up; it drives again only after the command has
 * been near 0. False for the other models. */
bool policy_cpu_locked(void);

/* recovery20: the first-tick selector between policy.path (base) and policy.alternate (policy.selector) */
typedef struct policy_selector policy_selector_t;
policy_selector_t *policy_selector_open(const policy_config_t *cfg, char error[POLICY_ERROR_SIZE]);
void policy_selector_close(policy_selector_t *selector);
/* frame: the newest raw frame; base, alt: both actors' raw (unclipped) actions; out: the 6 forecasts.
 * Returns 1 for the alternate, 0 for the base. */
int policy_selector_choose(const policy_selector_t *selector, const double *frame, const double *base,
                           const double *alt, double out[6], double *score);

#endif
