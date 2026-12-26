/* Runs ONE of two GRU policies (terrain or recovery) at 100 Hz and decides which one by a hand-written rule.
 * Input: the 109 numbers the runner builds for the terrain model (newest frame first). Both input histories are rebuilt here. */
#ifndef SWITCH_POLICY_H
#define SWITCH_POLICY_H
#include "gru_policy.h"
typedef struct {                /* all of it can be changed in the policy file without a rebuild */
    float wheel_radius;         /* odometry radius of the training [m] */
    float trip_deg;             /* lean that calls recovery */
    float ahead_s, ahead_deg;   /* lean expected ahead_s from now that calls recovery */
    float calm_s, back_speed;   /* back to terrain: level and quiet this long, and slower than this [m/s] */
    float min_recovery_s;       /* shortest stay in recovery */
    float max_stick;            /* no return while the stick asks for more [m/s] */
    float fade_go_s, fade_back_s; /* the command difference at a change fades out over this time */
    float slew_vx, slew_wz;     /* command ramp [m/s^2, rad/s^2]; 0 = none */
    float release_s, release_stick; /* driving allowed again: terrain steady this long and the stick was let go; release_s < 0 = never */
    float gate_deg, gate_ticks, gate_rate; /* speed signal back (and return to terrain possible): lean below, for so many ticks, slower than [rad/s]; files without them: 10, 35, 0.55 */
} switch_params;
typedef struct {                /* one network that drives and gets up; units per tick (10 ms) where it says step or ticks */
    float wheel_radius, odom_to_real, trip_sin, shut_ticks, calm_ticks, min_coast, vx_max, wz_max, vx_step, wz_step, release_stick, centri, coast_step, gate_deg, gate_ticks, gate_rate; /* the last 4 may be missing: vx_step, 10, 35, 0.55 */
} drive_params;
#define SEL_IN 129
#define SEL_1 128
#define SEL_2 64
typedef struct { float mean[SEL_IN], inv_std[SEL_IN], w1[SEL_1][SEL_IN], b1[SEL_1], w2[SEL_2][SEL_1], b2[SEL_2], w3[2][SEL_2], b3[2]; } selector_net;
typedef struct { float angle, yaw, origin, prev_wheel, desired, stop, prev_vx, prev_wz; int ready, cready; float hist[100]; int filled; } switch_track;
typedef struct {
    gru_policy net[2];          /* 0 terrain, 1 recovery */
    switch_params p;
    switch_track t[2];
    float gz, cmd[2], last[8], off[8], fade, fade_all, weight, lean, ahead;
    drive_params d; float in[109]; selector_net *sel; int one, coasted, open_ticks, shut; int mode, hold, let_go, since, calm, streak, enabled, started; unsigned changes;
} switch_policy;
#include <stdio.h>
int gru_load_stream(gru_policy *p, FILE *f);
void gru_elu(float *v, unsigned n);
int switch_load(switch_policy *s, FILE *f); /* after the 8 magic bytes RBR1MIX\1; 0 = ok */
void switch_reset(switch_policy *s);
void switch_step(switch_policy *s, const float *obs, float *action);
#endif
