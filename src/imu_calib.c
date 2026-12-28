/* The IMU calibration file. See imu_calib.h. */
#define _GNU_SOURCE
#include "imu_calib.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define FILE_MAX 2048

const imu_calib_t IMU_CALIB_DEFAULT = {
    .accel_scale = {1, 1, 1},
    .gyro_scale = {1, 1, 1},
    .level_gravity = {-0.03291, -0.00457, -0.99945},    /* 2026-12-25, level_cal */
    .gyro_bias_dps = {0.4197, 13.7512, -1.0309},        /* 2026-12-25, gyro_cal, 30.7 C */
};

/* the lines of the file, in order */
static const struct {
    const char *name;
    size_t offset;
    double low, high;           /* accepted values */
} FIELDS[] = {
    {"accel_bias_g", offsetof(imu_calib_t, accel_bias_g), -.3, .3},
    {"accel_scale", offsetof(imu_calib_t, accel_scale), .9, 1.1},
    {"gyro_scale", offsetof(imu_calib_t, gyro_scale), .9, 1.1},
    {"level_gravity", offsetof(imu_calib_t, level_gravity), -1, 1},
    {"gyro_bias_dps", offsetof(imu_calib_t, gyro_bias_dps), -30, 30},
};
enum { FIELD_COUNT = sizeof(FIELDS) / sizeof(*FIELDS) };

static uint32_t crc32(const char *data, size_t n)
{
    uint32_t crc = 0xFFFFFFFFu;
    while (n--) {
        crc ^= (uint8_t)*data++;
        for (int i = 0; i < 8; ++i)
            crc = crc >> 1 ^ (crc & 1 ? 0xEDB88320u : 0);
    }
    return ~crc;
}

const char *imu_calib_path(void)
{
    static char path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - sizeof("/imu_calib.txt"));
    path[n > 0 ? n : 0] = 0;
    char *slash = strrchr(path, '/');
    if (!slash)
        return "imu_calib.txt";
    *slash = 0;
    slash = strrchr(path, '/');
    if (slash && strncmp(slash + 1, "build", 5) == 0)
        *slash = 0;
    strcat(path, "/imu_calib.txt");
    return path;
}

static bool valid(const imu_calib_t *c)
{
    for (int f = 0; f < FIELD_COUNT; ++f) {
        const double *v = (const double *)((const char *)c + FIELDS[f].offset);
        for (int i = 0; i < 3; ++i)
            if (!(v[i] >= FIELDS[f].low && v[i] <= FIELDS[f].high))
                return false;
    }
    const double *g = c->level_gravity;
    return fabs(sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) - 1) < .01;
}

static int damaged(imu_calib_t *c, char *err, size_t errlen, const char *path, const char *why)
{
    *c = IMU_CALIB_DEFAULT;
    snprintf(err, errlen, "%.100s: %.60s", path, why);
    return -1;
}

int imu_calib_load(imu_calib_t *c, const char *path, char *err, size_t errlen)
{
    *c = IMU_CALIB_DEFAULT;
    FILE *f = fopen(path, "rb");
    if (!f)
        return errno == ENOENT ? 0 : damaged(c, err, errlen, path, strerror(errno));
    char text[FILE_MAX];
    size_t n = fread(text, 1, sizeof(text) - 1, f);
    bool bad = ferror(f);
    fclose(f);
    text[n] = 0;
    char *tail = strstr(text, "crc32 ");
    unsigned long crc;
    if (bad || !tail || sscanf(tail, "crc32 %lx", &crc) != 1 || crc32(text, (size_t)(tail - text)) != crc)
        return damaged(c, err, errlen, path, "damaged (wrong CRC)");
    for (int k = 0; k < FIELD_COUNT; ++k) {
        char name[32];
        snprintf(name, sizeof(name), "\n%s ", FIELDS[k].name);
        const char *line = strstr(text, name);
        double *v = (double *)((char *)c + FIELDS[k].offset);
        if (!line || sscanf(line + strlen(name), "%lf %lf %lf", v, v + 1, v + 2) != 3)
            return damaged(c, err, errlen, path, "a value is missing");
    }
    return valid(c) ? 1 : damaged(c, err, errlen, path, "a value is out of range");
}

int imu_calib_save(const imu_calib_t *c, const char *path, char *err, size_t errlen)
{
    if (!valid(c)) {
        snprintf(err, errlen, "a value is out of range, nothing saved");
        return -1;
    }
    char text[FILE_MAX], temp[PATH_MAX];
    size_t n = (size_t)snprintf(text, sizeof(text), "# IMU calibration, written by the mpu9265 tool. Do not edit: "
                                                    "the CRC would no longer match.\n");
    for (int k = 0; k < FIELD_COUNT; ++k) {
        const double *v = (const double *)((const char *)c + FIELDS[k].offset);
        n += (size_t)snprintf(text + n, sizeof(text) - n, "%s %.6f %.6f %.6f\n", FIELDS[k].name, v[0], v[1], v[2]);
    }
    n += (size_t)snprintf(text + n, sizeof(text) - n, "crc32 %08lx\n", (unsigned long)crc32(text, n));
    if (snprintf(temp, sizeof(temp), "%s.new", path) >= (int)sizeof(temp)) {
        snprintf(err, errlen, "path too long");
        return -1;
    }
    /* on the flash before the rename: after a power cut there is the old file or the new one, never half of one */
    int fd = open(temp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    bool ok = fd >= 0 && write(fd, text, n) == (ssize_t)n && fsync(fd) == 0;
    if (fd >= 0)
        ok = close(fd) == 0 && ok;
    if (!ok || rename(temp, path) != 0) {
        snprintf(err, errlen, "%.100s: %.60s", path, strerror(errno));
        return -1;
    }
    return 0;
}

/* a x = b by elimination; false if there is no single solution */
static bool solve6(double a[6][7], double x[6])
{
    for (int c = 0; c < 6; ++c) {
        int p = c;
        for (int r = c + 1; r < 6; ++r)
            if (fabs(a[r][c]) > fabs(a[p][c]))
                p = r;
        if (fabs(a[p][c]) < 1e-6)
            return false;
        for (int k = 0; k < 7; ++k) {
            double t = a[c][k];
            a[c][k] = a[p][k];
            a[p][k] = t;
        }
        for (int r = 0; r < 6; ++r) {
            double m = r == c ? 0 : a[r][c] / a[c][c];
            for (int k = c; k < 7; ++k)
                a[r][k] -= m * a[c][k];
        }
    }
    for (int i = 0; i < 6; ++i)
        x[i] = a[i][6] / a[i][i];
    return true;
}

/* Newton steps on |scale (reading - bias)|^2 = 1 for the 6 readings */
int imu_calib_six_sides(const double side[6][3], double bias_g[3], double scale[3], char *err, size_t errlen)
{
    double x[6] = {0, 0, 0, 1, 1, 1}, step = 1;
    for (int n = 0; n < 20 && step > 1e-9; ++n) {
        double a[6][7], d[6];
        for (int r = 0; r < 6; ++r) {
            a[r][6] = 1;
            for (int i = 0; i < 3; ++i) {
                double u = side[r][i] - x[i], v = x[3 + i] * u;
                a[r][i] = -2 * x[3 + i] * v;
                a[r][3 + i] = 2 * u * v;
                a[r][6] -= v * v;
            }
        }
        if (!solve6(a, d)) {
            snprintf(err, errlen, "the 6 readings are too much alike");
            return -1;
        }
        step = 0;
        for (int i = 0; i < 6; ++i) {
            x[i] += d[i];
            step = fmax(step, fabs(d[i]));
        }
    }
    memcpy(bias_g, x, 3 * sizeof(*x));
    memcpy(scale, x + 3, 3 * sizeof(*x));
    imu_calib_t check = IMU_CALIB_DEFAULT;
    memcpy(check.accel_bias_g, bias_g, sizeof(check.accel_bias_g));
    memcpy(check.accel_scale, scale, sizeof(check.accel_scale));
    if (step > 1e-9 || !valid(&check)) {
        snprintf(err, errlen, "the result is not possible (bias over 0.3 g or scale off by over 10 %%): measure again");
        return -1;
    }
    return 0;
}
