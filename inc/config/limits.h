/*
 * All speed, acceleration and height limits. Every run_policy* program uses these; none has its own.
 *
 * The limits in a model's files (policy.json vx_range, wz_range, vx_slew, wz_slew, height range_mm, slew_mm_s, and the
 * same values in policy.f32) are NOT used.
 * --max-speed M/S on the command line replaces the *_MAX_VX below for that run.
 */
#ifndef CONFIG_LIMITS_H
#define CONFIG_LIMITS_H

/* ---- driving with the gamepad or UDP ---- */
#define DRIVE_MAX_VX 3.0                /* m/s, forward and backward, at full stick */
#define DRIVE_MAX_WZ 3.0                /* rad/s, left and right, at full stick */
#define DRIVE_ACCEL_VX 0.75             /* m/s^2 speeding up (0 = no ramp) */
#define DRIVE_DECEL_VX 0.75             /* m/s^2 slowing down */
#define DRIVE_ACCEL_WZ 3.0              /* rad/s^2 */
#define DRIVE_MAX_VY 0.0                /* m/s: no model is trained to move sideways */

/* the PS4 controller (gamepad_blt) sends its own full-stick speed over UDP; the limits above still apply after it */
#define PS4_MAX_VX 1.0                  /* m/s */
#define PS4_MAX_WZ 1.0                  /* rad/s */

/* ---- following a person: run_policy_gru_follow_alg, run_policy_mlp_follow_alg ---- */
#define FOLLOW_MAX_VX 3.0
#define FOLLOW_MAX_WZ 1.0
#define FOLLOW_ACCEL_VX 0.35
#define FOLLOW_DECEL_VX 1.25
#define FOLLOW_ACCEL_WZ 3.0

/* ---- following with the trained network: run_policy_mlp_follow ----
 * The network was trained with exactly these and gives at most +-1 m/s, +-1 rad/s: only lower them. */
#define FOLLOW_NET_MAX_VX 1.0
#define FOLLOW_NET_MAX_WZ 1.0
#define FOLLOW_NET_ACCEL_VX 0.5
#define FOLLOW_NET_DECEL_VX 0.5
#define FOLLOW_NET_ACCEL_WZ 2.0

/* ---- body height (models with a height input) ---- */
#define HEIGHT_MIN_MM 85.0
#define HEIGHT_MAX_MM 110.0
#define HEIGHT_RATE_MM_S 25.0           /* mm/s */

/* ---- motors ---- */
#define MAX_WHEEL_RPM 1000              /* 1000 rpm on the 50 mm wheel = 5.2 m/s; was 572 (3.0 m/s) until 2026-12-28 */

/* The limits of one run, handed to the command sources, the model and the follow controllers. */
typedef struct {
    double vx, wz;                      /* m/s, rad/s: the command stays within +- this */
    double accel_vx, decel_vx;          /* m/s^2 speeding up, slowing down */
    double accel_wz;                    /* rad/s^2 */
} speed_limits_t;

#define DRIVE_LIMITS ((speed_limits_t){DRIVE_MAX_VX, DRIVE_MAX_WZ, DRIVE_ACCEL_VX, DRIVE_DECEL_VX, DRIVE_ACCEL_WZ})
#define FOLLOW_LIMITS ((speed_limits_t){FOLLOW_MAX_VX, FOLLOW_MAX_WZ, FOLLOW_ACCEL_VX, FOLLOW_DECEL_VX, \
                                        FOLLOW_ACCEL_WZ})
#define FOLLOW_NET_LIMITS ((speed_limits_t){FOLLOW_NET_MAX_VX, FOLLOW_NET_MAX_WZ, FOLLOW_NET_ACCEL_VX, \
                                            FOLLOW_NET_DECEL_VX, FOLLOW_NET_ACCEL_WZ})

#endif
