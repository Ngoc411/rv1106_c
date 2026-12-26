/* The robot's measurements. */
#ifndef CONFIG_ROBOT_H
#define CONFIG_ROBOT_H

#define WHEEL_RADIUS_M 0.050            /* the real wheel */

/* The wheel radius the balance models were trained with. It is part of what they learned, not a measurement: keep it
 * at this value whatever wheel is mounted. */
#define MODEL_WHEEL_RADIUS_M 0.0355

/* motor turns per joint turn: left hip, right hip, left knee, right knee, left wheel, right wheel */
#define GEAR_RATIOS {7.5, 7.5, 9.0, 9.0, 1.0, 1.0}

/* Legs, for the camera height (joint 3 carries the camera) */
#define LEG_LINK_MM 100.0               /* both links */
#define HIP_ZERO_DEG 134.5              /* hip angle = this - joint position */
#define KNEE_ZERO_DEG (25.0 - 180.0)    /* knee angle = joint position + this */
#define JOINT3_X_MM 98.67               /* joint 3 from the end of the links, body frame */
#define JOINT3_Z_MM 75.63

#endif
