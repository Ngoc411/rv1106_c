#ifndef POLICY_SWITCH_H
#define POLICY_SWITCH_H

#include "policy_drive.h"

#include <stdio.h>

/* The terrain + recovery kind of "RBR1MIX\1": two GRUs, one of them runs each tick.
 *
 *   terrain   drives. Sees the ramped stick command and odometry that is always on.
 *   recovery  gets up. Sees command 0 and odometry behind the upright gate. While it runs, and until release_s
 *             after it with the stick let go, the stick is locked (command 0).
 *
 * The choice is a rule (14 or 17 parameters) or a trained selector (15 or 18: the last one is its input count, 129),
 * an MLP 129 -> 128 -> 64 (ELU) -> 2. Selector: recovery when output 0 + risk > 0, output 1 changes the fade time.
 * With select set, that callback runs the network instead of the weights here (policy_npu.c).
 * After a change the GRU that takes over starts with its hidden state at zero and the actions fade over. */
enum { POLICY_EXPERT_TERRAIN, POLICY_EXPERT_RECOVERY };
enum { POLICY_SWITCH_ACTIONS = 6, SELECTOR_MIX_IN = 129, SELECTOR_MIX_H0 = 128, SELECTOR_MIX_H1 = 64 };

typedef struct {                            /* file order; switch_rule.json is the readable copy */
    float wheel_radius;
    float trip_deg, ahead_s, ahead_deg;     /* fallen: lean over trip_deg, or over ahead_deg in ahead_s */
    float calm_s, back_speed, min_recovery_s, max_stick;            /* back to terrain */
    float fade_go_s, fade_back_s;           /* to recovery, to terrain */
    float slew_vx, slew_wz;                 /* m/s^2, rad/s^2; replaced by config/limits.h */
    float release_s, release_stick;
    policy_gate_params_t gate;              /* only in 17- and 18-value files */
} policy_switch_params_t;

typedef struct {                            /* file order; y = W x + b */
    float mean[SELECTOR_MIX_IN], scale[SELECTOR_MIX_IN];
    float w0[SELECTOR_MIX_H0][SELECTOR_MIX_IN], b0[SELECTOR_MIX_H0];
    float w1[SELECTOR_MIX_H1][SELECTOR_MIX_H0], b1[SELECTOR_MIX_H1];
    float w2[2][SELECTOR_MIX_H1], b2[2];
} policy_switch_selector_t;

typedef struct {
    policy_switch_params_t p;
    policy_switch_selector_t *selector;     /* NULL: the rule, unless select is set */
    void (*select)(void *user, const float input[SELECTOR_MIX_IN], float output[2]);    /* input not normalized */
    void *select_user;
    policy_gate_t gate;
    policy_odom_t odom[2];                  /* per expert */
    policy_history_t history[2];
    int expert;
    bool locked, released;                  /* the stick */
    int expert_ticks, gate_ticks;           /* since the last change; gate on */
    float vx, wz;                           /* the ramped command */
    bool changed;
    float fade_left, fade_length;           /* ticks */
    float last[POLICY_SWITCH_ACTIONS], offset[POLICY_SWITCH_ACTIONS];
    float low[2][POLICY_SWITCH_ACTIONS], high[2][POLICY_SWITCH_ACTIONS];    /* action limits per expert, -1 .. 1 unless
                                                                             * the file gives the driver's */
} policy_switch_t;

/* 14, 15, 17 or 18 values of the file. False: not such a model or out of range. */
bool policy_switch_init(policy_switch_t *s, const float *values, unsigned count);
/* Replaces the file's command ramp (slew_vx, slew_wz). */
void policy_switch_limits(policy_switch_t *s, const speed_limits_t *limits);
/* True if the file continues with a selector after the two GRUs (count 15 or 18). */
bool policy_switch_has_selector(unsigned count);
bool policy_switch_read_selector(policy_switch_t *s, FILE *file);
void policy_switch_close(policy_switch_t *s);
void policy_switch_reset(policy_switch_t *s);

/* One tick: choose() gives the expert to run and its input; when s->changed, zero that expert's hidden state first.
 * Then blend() on its raw actions. */
int policy_switch_choose(policy_switch_t *s, const float obs[POLICY_MIX_OBS], float input[POLICY_MIX_OBS]);
void policy_switch_blend(policy_switch_t *s, double actions[POLICY_SWITCH_ACTIONS]);

#endif
