#ifndef POLICY_DRIVE_H
#define POLICY_DRIVE_H

#include "config/limits.h"

#include <stdbool.h>

/* What runs in front of the GRUs of a "RBR1MIX\1" policy.f32, once per 10 ms control tick. This file has the parts
 * both kinds share (upright gate, odometry with its own four-frame history) and the drive-and-recover kind, one GRU
 * behind a command filter. policy_switch.h has the terrain + recovery kind.
 *
 * obs is the knee109 layout: 4 frames x 25 newest first, 4 x 2 knee filter states, 0. */
enum { POLICY_MIX_OBS = 109, POLICY_MIX_FRAME = 25, POLICY_MIX_HISTORY = 4, POLICY_MIX_STACK = 100 };
/* values of one frame */
enum { MIX_GYRO = 0, MIX_GRAV = 3, MIX_POS = 5, MIX_VEL = 9, MIX_ODOM_X = 15, MIX_ODOM_V, MIX_SIN_YAW, MIX_COS_YAW,
       MIX_CMD_X = 23, MIX_CMD_W = 24 };

/* On after `ticks` ticks in a row leaning less than `deg` and turning (pitch, roll) slower than `rate`; off when it
 * leans over 18 deg or turns at 1.5 rad/s. weight fades the odometry in over 25 ticks. */
typedef struct {
    float deg, ticks, rate;                 /* file order */
} policy_gate_params_t;

typedef struct {
    float gz;                               /* gravity z, its sign tracked with the gyro */
    bool on;
    int upright_ticks;
    float weight;
} policy_gate_t;

typedef struct {
    bool have_odom, have_motion;
    float wheel_angle, wheel_speed, yaw, yaw_ref, origin, stop_origin, previous_vx, previous_wz;
} policy_odom_t;

typedef struct {
    bool filled;
    float frame[POLICY_MIX_HISTORY][POLICY_MIX_FRAME];              /* newest first */
} policy_history_t;

bool policy_gate_valid(const policy_gate_params_t *p);
void policy_gate_gravity(policy_gate_t *g, const float *obs);
/* Also restarts odom while the gate is off and when it goes on. */
void policy_gate_update(policy_gate_t *g, const policy_gate_params_t *p, const float *obs, policy_odom_t *odom);
/* frame: the newest frame of obs with distance, heading and command computed for the command (vx, wz). */
void policy_odom_step(policy_odom_t *o, const float *obs, float gz, float wheel_radius, float vx, float wz,
                      float frame[POLICY_MIX_FRAME]);
/* Scales the four odometry values with the gate and adds the frame; gate off: they are 0 0 0 1 in every frame. */
void policy_gate_push(const policy_gate_t *g, policy_history_t *h, float frame[POLICY_MIX_FRAME]);
void policy_history_push(policy_history_t *h, const float frame[POLICY_MIX_FRAME]);
/* The GRU input: the history, then the knee values of obs, then 0. */
void policy_mix_input(const policy_history_t *h, const float *obs, float input[POLICY_MIX_OBS]);
float policy_mix_limit(float value, float bound);

/* ---- drive and recover ----
 * Blocked at the start and after a fall (tilt over trip_sin, or the gate off for shut_ticks): the command is 0. Once
 * the gate is back it starts from the measured speed and ramps to 0 with coast_step; driving is allowed again after
 * calm_ticks with the stick let go. calm_ticks < 0: no waiting, it drives again on the first tick with the gate on.
 * The last input (108) is the height of obs, 0 while blocked or with the gate off. */
typedef struct {                            /* file order; drive_filter.json is the readable copy */
    float wheel_radius, odom_to_real;       /* odom_v * odom_to_real = real speed (the real wheel is bigger) */
    float trip_sin, shut_ticks, calm_ticks, min_coast;
    float vx_max, wz_max, vx_step, wz_step; /* steps are per tick; replaced by config/limits.h */
    float release_stick, centri;            /* centri: limit on |vx| |wz|, m/s^2 */
    float coast_step;                       /* from here on only in 16-value files */
    policy_gate_params_t gate;
    /* only in 20-value files. Standing with command 0 but rolling away means that the measured tilt is a little
     * wrong: turn the tilt that the network sees until the robot stays in place. Gains in deg per m and deg per m s,
     * rate in deg/s, max in deg (0 = off). The gate and the fall detection keep the measured tilt. */
    float trim_kp, trim_ki, trim_rate, trim_max;
} policy_drive_params_t;

typedef struct {
    policy_drive_params_t p;
    bool started;
    policy_gate_t gate;
    policy_odom_t odom;
    policy_history_t history;
    bool blocked, coasting, released;
    int on_ticks, off_ticks;                /* since the gate last changed */
    float vx, wz;                           /* the filtered command */
    int still_ticks;                        /* upright with command 0 */
    float trim, trim_sum;                   /* deg */
} policy_drive_t;

/* values: the count floats of the file. False: not a drive model or out of range. */
bool policy_drive_init(policy_drive_t *d, const float *values, unsigned count);
/* Replaces the file's vx_max, wz_max, vx_step and wz_step. */
void policy_drive_limits(policy_drive_t *d, const speed_limits_t *limits);
void policy_drive_reset(policy_drive_t *d);
void policy_drive_step(policy_drive_t *d, const float obs[POLICY_MIX_OBS], float input[POLICY_MIX_OBS]);

#endif
