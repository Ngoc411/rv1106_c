/*
 * The IMU values that are measured ONCE and kept in flash: accelerometer bias and scale, gyro scale, how the IMU sits
 * in the robot (level), and a spare gyro bias. They are in a small text file with a CRC,
 *     <folder above build/>/imu_calib.txt          (on the board: /root/rv1106_c/imu_calib.txt)
 * written only by the commands of the mpu9265 tool: accel_cal, gyro_scale_cal, level_cal, gyro_cal.
 *
 * What changes at every power-on is NOT here: the gyro bias is measured at each start and kept in RAM (mpu_open), and
 * the first roll and pitch come from the accelerometer.
 */
#ifndef IMU_CALIB_H
#define IMU_CALIB_H

#include <stddef.h>

typedef struct {
    double accel_bias_g[3];     /* chip axes: true = scale * (reading - bias) */
    double accel_scale[3];
    double gyro_scale[3];       /* chip axes: true = scale * (reading - gyro bias) */
    double level_gravity[3];    /* body axes: the calibrated gravity direction in the robot's level pose */
    double gyro_bias_dps[3];    /* chip axes: the spare, used only when the robot moves during the start */
} imu_calib_t;

/* The values used while there is no file. */
extern const imu_calib_t IMU_CALIB_DEFAULT;

/* The file's path (static text). */
const char *imu_calib_path(void);

/* Read the file. 1 = read, 0 = there is none (*c = the defaults), -1 = damaged or unreadable (*c = the defaults, the
 * reason in err). */
int imu_calib_load(imu_calib_t *c, const char *path, char *err, size_t errlen);

/* Replace the file: a new file is written completely, then renamed over the old one. 0, or -1 with err. */
int imu_calib_save(const imu_calib_t *c, const char *path, char *err, size_t errlen);

/* Accelerometer bias and scale from the mean readings (g, chip axes) with each of the 6 sides up. The sides need not
 * be exact: only the length of every reading must be 1 g. 0, or -1 with err. */
int imu_calib_six_sides(const double side[6][3], double bias_g[3], double scale[3], char *err, size_t errlen);

#endif
