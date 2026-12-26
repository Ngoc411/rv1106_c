/* Settings of the person-following programs. Speeds and accelerations are in limits.h, the camera in camera.h. */
#ifndef CONFIG_FOLLOW_H
#define CONFIG_FOLLOW_H

/* ================ PID following: run_policy_gru_follow_alg, run_policy_mlp_follow_alg ================ */
#define FOLLOW_PERIOD 0.02              /* s: controller update, 50 Hz */
#define KEEP_DISTANCE 2.0               /* m, --keep-distance */
#define FOLLOW_YOLO_FPS 15              /* --yolo-fps */

/* PID gains: --wz-kp/--wz-ki/--wz-kd and --vx-kp/--vx-ki/--vx-kd set them for one run.
 * Errors in pixels (the frame-to-frame derivative of YOLO boxes is noisy: keep KD small).
 *   wz: ex = image centre x - foot x        (+ = person left of centre -> turn left)
 *   vx: ey = keep-distance line y - foot y  (+ = feet above the line = person farther -> forward)
 * P alone leaves a steady offset while the person moves (the robot trails); I removes it, about KP/KI s after it
 * appears. */
#define WZ_KP 0.004                     /* rad/s per px (~2.7 rad/s per rad of angle, f ~669 px) */
#define WZ_KI 0.001                     /* rad/s per px.s (offset gone in ~4 s) */
#define WZ_KD 0.0                       /* rad/s per px/s */
#define VX_KP 0.012                     /* m/s per px (near 2 m one px is ~3 cm: ~0.4 m/s per m) */
#define VX_KI 0.001                     /* m/s per px.s (offset gone in ~12 s) */
#define VX_KD 0.0                       /* m/s per px/s: 0.02 turned 1 px of box jitter into ~0.3 m/s */

#define DEAD_ZONE 0.2                   /* m, --dead-zone: a person who stays within +- this of the keep distance
                                         * does not move the robot (0 = off) */
#define DEAD_ZONE_STOP 0.4              /* once moving, drive on until within this share of the dead zone */

/* Output low-pass filters, per FOLLOW_PERIOD: y += alpha (x - y); 1 = off, smaller = smoother but later
 * (--follow-vx-alpha, --follow-wz-alpha). */
#define VX_ALPHA 0.3                    /* ~2.8 Hz cutoff */
#define WZ_ALPHA 0.3                    /* ~2.8 Hz cutoff */

#define MEASUREMENT_TIMEOUT 0.3         /* s: newest camera frame older than this -> stop */
#define LOST_HOLD 0.5                   /* s: a lost target keeps the integrals this long */

/* The body tilt freed of the robot's own acceleration (true_tilt in follow_alg.c) */
#define TILT_W 0.7                      /* rad/s: how fast the gyro tilt is pulled to the corrected gravity */
#define TILT_SNAP 0.14                  /* rad: further apart than this (a fall, a pick-up) = take the gravity */
#define TILT_BIAS_MAX 0.052             /* rad/s: largest gyro error learned */

/* ================ trained follow network: run_policy_mlp_follow ================
 * The values the network was trained with (handoff README, env.yaml). Other values do not match the network. */
#define FOLLOW_NET_MODEL "models/trackingRL_2500_follow"
#define FOLLOW_NET_PERIOD 0.05          /* s: 20 Hz */
#define FOLLOW_NET_VX_SCALE 1.0         /* m/s of output 1 */
#define FOLLOW_NET_WZ_SCALE 1.0         /* rad/s of output 1 */
#define FOLLOW_NET_YOLO_FPS 10
#define FOLLOW_NET_ALPHA 1.0            /* output low-pass per tick (--follow-vx-alpha, --follow-wz-alpha); 1 = off */
#define FOLLOW_SEARCH_S 3.0             /* training ended an episode after 3 s without the target: stop */
#define TARGET_DISTANCE 2.0             /* m: the reference row on the floor */
#define TARGET_DEPTH_HALF 0.25          /* m: rows at 1.75 m and 2.25 m scale ey */
#define TARGET_IMAGE_HALF_WIDTH 0.08    /* of the image width: scales ex */
#define DETECTOR_TIMEOUT_S 1.0          /* no camera report for this long: the target counts as not visible */

#endif
