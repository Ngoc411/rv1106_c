#ifndef POLICY_RKNN_H
#define POLICY_RKNN_H

#include "policy_mlp.h"

/* policy.json type "rknn": one .rknn, int16, any number of inputs and outputs.
 *
 *   observation input   the input named policy.input, else "obs" / "input" / "observation", else the only one with
 *                       n_obs values
 *   action output       the output named policy.output, else "action" / "actions" / "output", else the only one with
 *                       n_actions values
 *   states              every other input is a state (GRU h, LSTM h and c, ...): zero at the start, then each tick it
 *                       gets the output of the last one. The pairs are policy.states [["h", "h_next"], ...], else the
 *                       output named NAME_next / NAME_out / next_NAME / NAMEn, else the only other one of its size
 *   other outputs       get a buffer and are ignored
 * A model with one input and one output needs no names. */
typedef struct policy_rknn policy_rknn_t;

policy_rknn_t *policy_rknn_open(const policy_config_t *cfg, const char *library,
                                char error[POLICY_ERROR_SIZE]);
void policy_rknn_close(policy_rknn_t *model);
void policy_rknn_describe(const policy_rknn_t *model, char *text, size_t size);
int16_t *policy_rknn_input(policy_rknn_t *model, double *scale, int32_t *zero);
const int16_t *policy_rknn_output(const policy_rknn_t *model, double *scale, int32_t *zero);
/* The states back to zero, as after opening */
void policy_rknn_reset(policy_rknn_t *model);
/* One tick; it also advances the states. When supplied, phases receives seconds for input sync, the RKNN call and
 * output sync. */
int policy_rknn_run(policy_rknn_t *model, char error[POLICY_ERROR_SIZE], double phases[3]);

#endif
