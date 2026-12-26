/*
 * MPU-6500 IMU over SPI. C port of MPU9265.py (sections 2-6). See mpu9265.h.
 */
#define _GNU_SOURCE
#include "mpu9265.h"

#include <errno.h>
#include <math.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define FIFO_BUF ((MPU_FIFO_MAX_BACKLOG + 6) * MPU_FIFO_FRAME)     /* largest FIFO burst, bytes */

/* ============================== helpers ============================= */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void sleep_s(double s)
{
    if (s <= 0)
        return;
    struct timespec ts;
    ts.tv_sec = (time_t)s;
    ts.tv_nsec = (long)((s - (double)ts.tv_sec) * 1e9);
    while (nanosleep(&ts, &ts) < 0 && errno == EINTR)
        ;
}

__attribute__((format(printf, 2, 3)))
static int fail(mpu_t *imu, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(imu->error, sizeof imu->error, fmt, ap);
    va_end(ap);
    return -1;
}

static int fail_spi(mpu_t *imu)
{
    return fail(imu, "%s: %s", imu->spi.device, strerror(errno));
}

static double radians(double deg)
{
    return deg * M_PI / 180.0;
}

static double clamp1(double v)
{
    return v < -1.0 ? -1.0 : v > 1.0 ? 1.0 : v;
}

static void unit(const double v[3], double out[3])
{
    double n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n <= 1e-9) {
        out[0] = 0.0;
        out[1] = 0.0;
        out[2] = -1.0;
        return;
    }
    for (int i = 0; i < 3; i++)
        out[i] = clamp1(v[i] / n);
}

/* 7 big-endian int16 */
static void unpack7(const uint8_t *p, int16_t raw[7])
{
    for (int i = 0; i < 7; i++)
        raw[i] = (int16_t)((p[2 * i] << 8) | p[2 * i + 1]);
}

/* ========================== chip constants ========================== */

const char *mpu_chip_name(uint8_t who)
{
    switch (who) {
    case 0x70: return "MPU-6500";
    case 0x71: return "MPU-9250";
    case 0x73: return "MPU-9255";
    default:   return NULL;
    }
}

bool mpu_gyro_dlpf_delay(int cfg, double *bw_hz, double *delay_ms)
{
    static const double t[7][2] = {{250, 0.97}, {184, 2.9}, {92, 3.9}, {41, 5.9},
                                   {20, 9.9}, {10, 17.85}, {5, 33.48}};
    if (cfg < 0 || cfg > 6)
        return false;
    *bw_hz = t[cfg][0];
    *delay_ms = t[cfg][1];
    return true;
}

bool mpu_accel_dlpf_delay(int cfg, double *bw_hz, double *delay_ms)
{
    static const double t[7][2] = {{218.1, 1.88}, {218.1, 1.88}, {99, 2.88}, {44.8, 4.88},
                                   {21.2, 8.87}, {10.2, 16.83}, {5.05, 32.48}};
    if (cfg < 0 || cfg > 6)
        return false;
    *bw_hz = t[cfg][0];
    *delay_ms = t[cfg][1];
    return true;
}

/* range -> value for bits 4:3 of ACCEL_CONFIG / GYRO_CONFIG, or -1 */
static int accel_range_bits(int g)
{
    switch (g) {
    case 2: return 0;
    case 4: return 1;
    case 8: return 2;
    case 16: return 3;
    default: return -1;
    }
}

static int gyro_range_bits(int dps)
{
    switch (dps) {
    case 250: return 0;
    case 500: return 1;
    case 1000: return 2;
    case 2000: return 3;
    default: return -1;
    }
}

const char *mpu_layer_name(mpu_layer_t layer)
{
    switch (layer) {
    case MPU_LAYER_DMA:  return "dma";
    case MPU_LAYER_FIFO: return "fifo";
    case MPU_LAYER_NONE: return "none";
    default:             return "?";
    }
}

/* ========================= rotation + gravity ======================= */

int mpu_check_rotation(const int m[3][3], char *err, size_t errlen)
{
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            if (m[i][j] < -1 || m[i][j] > 1) {
                snprintf(err, errlen, "IMU_TO_BODY must be 3x3 with entries 0, 1 or -1");
                return -1;
            }
    int det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (det != 1) {
        snprintf(err, errlen, "IMU_TO_BODY determinant is %d, must be +1 (a rotation, not a mirror)", det);
        return -1;
    }
    return 0;
}

int mpu_level_rotation(const double gravity[3], double R[3][3], char *err, size_t errlen)
{
    double u[3];
    unit(gravity, u);
    const double e[3] = {0.0, 0.0, -1.0};
    double k[3] = {u[1] * e[2] - u[2] * e[1], u[2] * e[0] - u[0] * e[2], u[0] * e[1] - u[1] * e[0]};
    double c = u[0] * e[0] + u[1] * e[1] + u[2] * e[2];
    if (c <= -0.5) {
        snprintf(err, errlen, "LEVEL_GRAVITY (%g, %g, %g) is more than 60 deg from (0, 0, -1): "
                 "check IMU_TO_BODY", gravity[0], gravity[1], gravity[2]);
        return -1;
    }
    double K[3][3] = {{0.0, -k[2], k[1]}, {k[2], 0.0, -k[0]}, {-k[1], k[0], 0.0}};
    double f = 1.0 / (1.0 + c);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double k2 = 0;
            for (int m = 0; m < 3; m++)
                k2 += K[i][m] * K[m][j];
            R[i][j] = (i == j ? 1.0 : 0.0) + K[i][j] + f * k2;
        }
    return 0;
}

double mpu_gravity_from_accel(const double a[3], double gravity[3])
{
    double norm = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (norm <= 1e-6) {
        gravity[0] = 0.0;
        gravity[1] = 0.0;
        gravity[2] = -1.0;
        return norm;
    }
    /* a unit vector, so each component is in [-1, 1]; the clamp only guards against rounding */
    for (int i = 0; i < 3; i++)
        gravity[i] = clamp1(-a[i] / norm);
    return norm;
}

/* ============================== filter ============================== */

void mpu_filter_init(mpu_filter_t *f)
{
    f->lpf_hz = MPU_GYRO_LPF_HZ;
    f->tau_s = MPU_GRAVITY_TAU_S;
    f->reject_g = MPU_ACCEL_REJECT_G;
    f->max_gap_s = MPU_FILTER_MAX_GAP_S;
    f->learn_s = MPU_BIAS_LEARN_S;
    f->learn_max = radians(MPU_BIAS_LEARN_MAX_DPS);
    memset(f->bias, 0, sizeof f->bias);
    mpu_filter_reset(f);
}

void mpu_filter_reset(mpu_filter_t *f)
{
    f->has_t = false;
    f->has_state = false;
    f->accel_used = 0;
    f->accel_rejected = 0;
}

void mpu_filter_describe(const mpu_filter_t *f, char *buf, size_t size)
{
    char lpf[24];
    if (f->lpf_hz > 0)
        snprintf(lpf, sizeof lpf, "%.0f Hz", f->lpf_hz);
    else
        snprintf(lpf, sizeof lpf, "off");
    snprintf(buf, size, "gyro low-pass %s, gravity complementary tau %.2f s, accel used within 1 +- %.2f g",
             lpf, f->tau_s, f->reject_g);
}

/* pred beside g_acc: what is left of the gyro bias (see 5. FILTER in mpu9265.h) */
static void learn_bias(mpu_filter_t *f, const double pred[3], const double g_acc[3], double dt)
{
    if (f->learn_s <= 0 || f->tau_s <= 0)
        return;
    double k = dt / (f->tau_s * f->learn_s);
    for (int i = 0; i < 3; i++) {
        int a = (i + 1) % 3, b = (i + 2) % 3;
        double v = f->bias[i] + k * (pred[a] * g_acc[b] - pred[b] * g_acc[a]);
        f->bias[i] = v < -f->learn_max ? -f->learn_max : v > f->learn_max ? f->learn_max : v;
    }
}

void mpu_filter_update(mpu_filter_t *f, const double measured[3], const double accel_g[3], double t,
                       double ang_vel[3], double proj_gravity[3])
{
    double g_acc[3], gyro[3];
    for (int i = 0; i < 3; i++)
        gyro[i] = measured[i] - f->bias[i];
    double norm = mpu_gravity_from_accel(accel_g, g_acc);
    bool has_dt = f->has_t;
    double dt = has_dt ? t - f->t : 0.0;
    f->t = t;
    f->has_t = true;

    if (!has_dt || dt <= 0.0 || dt > f->max_gap_s || !f->has_state) {
        memcpy(f->w, gyro, sizeof f->w);        /* first sample or a long gap: start from the measurements */
        memcpy(f->g, g_acc, sizeof f->g);
        f->has_state = true;
    } else {
        if (f->lpf_hz > 0) {                    /* first order RC filter of ang vel */
            double a = dt / (dt + 1.0 / (2.0 * M_PI * f->lpf_hz));
            for (int i = 0; i < 3; i++)
                f->w[i] += a * (gyro[i] - f->w[i]);
        } else {
            memcpy(f->w, gyro, sizeof f->w);
        }

        double gx = f->g[0], gy = f->g[1], gz = f->g[2];
        double wx = gyro[0], wy = gyro[1], wz = gyro[2];
        double pred[3] = {gx + dt * (gy * wz - gz * wy),
                          gy + dt * (gz * wx - gx * wz),
                          gz + dt * (gx * wy - gy * wx)};
        if (fabs(norm - 1.0) <= f->reject_g) {
            double k = f->tau_s > 0 ? dt / (f->tau_s + dt) : 1.0;
            learn_bias(f, pred, g_acc, dt);
            for (int i = 0; i < 3; i++)
                pred[i] += k * (g_acc[i] - pred[i]);
            f->accel_used++;
        } else {
            f->accel_rejected++;
        }
        unit(pred, f->g);
    }
    memcpy(ang_vel, f->w, sizeof f->w);
    memcpy(proj_gravity, f->g, sizeof f->g);
}

void mpu_filter_update_frames(mpu_filter_t *f, const uint8_t *data, size_t n, double A[3][3],
                              const double accel_off[3], double G[3][3], double dt, const double bias_rad[3],
                              double ang_vel[3], double proj_gravity[3])
{
    double al = f->lpf_hz > 0 ? dt / (dt + 1.0 / (2.0 * M_PI * f->lpf_hz)) : 1.0;
    double k = f->tau_s > 0 ? dt / (f->tau_s + dt) : 1.0;
    double lo = fmax(0.0, 1.0 - f->reject_g);
    double hi = 1.0 + f->reject_g;
    lo *= lo;
    hi *= hi;
    bool has_g = f->has_state;
    double g0 = f->g[0], g1 = f->g[1], g2 = f->g[2];
    double w0 = 0, w1 = 0, w2 = 0;
    if (f->has_state) {
        w0 = f->w[0];
        w1 = f->w[1];
        w2 = f->w[2];
    }
    unsigned long used = 0, rejected = 0;

    for (size_t s = 0; s < n; s++) {
        int16_t r[7];
        unpack7(data + s * MPU_FIFO_FRAME, r);
        double cx = r[0], cy = r[1], cz = r[2], qx = r[4], qy = r[5], qz = r[6];
        double ax = A[0][0] * cx + A[0][1] * cy + A[0][2] * cz - accel_off[0];
        double ay = A[1][0] * cx + A[1][1] * cy + A[1][2] * cz - accel_off[1];
        double az = A[2][0] * cx + A[2][1] * cy + A[2][2] * cz - accel_off[2];
        double wx = G[0][0] * qx + G[0][1] * qy + G[0][2] * qz - bias_rad[0] - f->bias[0];
        double wy = G[1][0] * qx + G[1][1] * qy + G[1][2] * qz - bias_rad[1] - f->bias[1];
        double wz = G[2][0] * qx + G[2][1] * qy + G[2][2] * qz - bias_rad[2] - f->bias[2];
        if (!has_g) {                           /* first sample: start from the measurements */
            w0 = wx;
            w1 = wy;
            w2 = wz;
            double acc[3] = {ax, ay, az}, g[3];
            mpu_gravity_from_accel(acc, g);
            g0 = g[0];
            g1 = g[1];
            g2 = g[2];
            has_g = true;
            continue;
        }
        w0 += al * (wx - w0);
        w1 += al * (wy - w1);
        w2 += al * (wz - w2);
        double px = g0 + dt * (g1 * wz - g2 * wy);
        double py = g1 + dt * (g2 * wx - g0 * wz);
        double pz = g2 + dt * (g0 * wy - g1 * wx);
        double n2 = ax * ax + ay * ay + az * az;
        if (lo <= n2 && n2 <= hi) {
            double inv = -1.0 / sqrt(n2);
            const double pred[3] = {px, py, pz}, g_acc[3] = {ax * inv, ay * inv, az * inv};
            learn_bias(f, pred, g_acc, dt);
            px += k * (g_acc[0] - px);
            py += k * (g_acc[1] - py);
            pz += k * (g_acc[2] - pz);
            used++;
        } else {
            rejected++;
        }
        double nn = sqrt(px * px + py * py + pz * pz);
        if (nn > 1e-9) {
            g0 = px / nn;
            g1 = py / nn;
            g2 = pz / nn;
        } else {
            g0 = 0.0;
            g1 = 0.0;
            g2 = -1.0;
        }
    }
    if (!has_g) {                               /* no sample at all */
        g0 = 0.0;
        g1 = 0.0;
        g2 = -1.0;
    }
    f->w[0] = w0;
    f->w[1] = w1;
    f->w[2] = w2;
    f->g[0] = g0;
    f->g[1] = g1;
    f->g[2] = g2;
    f->has_state = has_g;
    f->has_t = false;
    f->accel_used += used;
    f->accel_rejected += rejected;
    memcpy(ang_vel, f->w, sizeof f->w);
    memcpy(proj_gravity, f->g, sizeof f->g);
}

/* ================================ IMU =============================== */

void mpu_default_config(mpu_config_t *cfg)
{
    memset(cfg, 0, sizeof *cfg);
    cfg->spi = MPU_DEFAULT_SPI;
    cfg->accel_g = MPU_ACCEL_RANGE_G;
    cfg->gyro_dps = MPU_GYRO_RANGE_DPS;
    cfg->speed_hz = MPU_SPI_HZ;
    cfg->mode = MPU_SPI_MODE;
    memcpy(cfg->to_body, MPU_IMU_TO_BODY, sizeof cfg->to_body);
    cfg->filter = MPU_FILTER;
    cfg->cal = IMU_CALIB_DEFAULT;
    cfg->has_level = true;
    cfg->start_still_s = MPU_START_STILL_S;
    cfg->layer = MPU_LAYER;
    cfg->fifo_rate_hz = MPU_FIFO_RATE_HZ;
    cfg->stats = false;
}

int mpu_load_calib(mpu_config_t *cfg, char *err, size_t errlen)
{
    int r = imu_calib_load(&cfg->cal, imu_calib_path(), err, errlen);
    cfg->cal_from_file = r > 0;
    return r;
}

void mpu_body(const mpu_t *imu, const double v[3], double out[3])
{
    double b[3];
    for (int i = 0; i < 3; i++)
        b[i] = imu->cfg.to_body[i][0] * v[0] + imu->cfg.to_body[i][1] * v[1] + imu->cfg.to_body[i][2] * v[2];
    if (imu->cfg.has_level) {
        for (int i = 0; i < 3; i++)
            out[i] = imu->level[i][0] * b[0] + imu->level[i][1] * b[1] + imu->level[i][2] * b[2];
    } else {
        memcpy(out, b, sizeof b);
    }
}

static void set_gyro_bias(mpu_t *imu, const double chip_dps[3])
{
    memcpy(imu->gyro_bias_dps, chip_dps, sizeof imu->gyro_bias_dps);
    for (int i = 0; i < 3; i++) {
        imu->bias_rad[i] = 0;
        for (int j = 0; j < 3; j++)
            imu->bias_rad[i] += radians(imu->R[i][j] * imu->cfg.cal.gyro_scale[j] * chip_dps[j]);
    }
}

void mpu_accel_body(const mpu_t *imu, const double chip_g[3], double out[3])
{
    for (int i = 0; i < 3; i++) {
        out[i] = -imu->accel_off[i];
        for (int j = 0; j < 3; j++)
            out[i] += imu->A[i][j] / imu->accel_scale * chip_g[j];
    }
}

int mpu_init(mpu_t *imu, const mpu_config_t *cfg)
{
    memset(imu, 0, sizeof *imu);
    imu->cfg = *cfg;
    if (cfg->layer != MPU_LAYER_DMA && cfg->layer != MPU_LAYER_FIFO && cfg->layer != MPU_LAYER_NONE)
        return fail(imu, "layer must be dma, fifo or none");
    if (accel_range_bits(cfg->accel_g) < 0)
        return fail(imu, "accel_g must be one of [2, 4, 8, 16], not %d", cfg->accel_g);
    if (gyro_range_bits(cfg->gyro_dps) < 0)
        return fail(imu, "gyro_dps must be one of [250, 500, 1000, 2000], not %d", cfg->gyro_dps);
    if (mpu_check_rotation(cfg->to_body, imu->error, sizeof imu->error) < 0)
        return -1;
    if (cfg->has_level && mpu_level_rotation(cfg->cal.level_gravity, imu->level, imu->error, sizeof imu->error) < 0)
        return -1;

    spi_init(&imu->spi, cfg->spi, cfg->speed_hz, cfg->mode);
    imu->accel_scale = cfg->accel_g / 32768.0;
    imu->gyro_scale = cfg->gyro_dps / 32768.0;
    imu->use_filter = cfg->filter;
    mpu_filter_init(&imu->filter);

    /* chip -> body as one matrix (to_body, then level), for decoding samples fast */
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double v = 0;
            if (cfg->has_level)
                for (int k = 0; k < 3; k++)
                    v += imu->level[i][k] * cfg->to_body[k][j];
            else
                v = cfg->to_body[i][j];
            imu->R[i][j] = v;
            imu->A[i][j] = v * imu->accel_scale * cfg->cal.accel_scale[j];                  /* counts -> g */
            imu->G[i][j] = v * imu->gyro_scale * cfg->cal.gyro_scale[j] * M_PI / 180.0;     /* counts -> rad/s */
        }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            imu->accel_off[i] += imu->R[i][j] * cfg->cal.accel_scale[j] * cfg->cal.accel_bias_g[j];
    set_gyro_bias(imu, cfg->cal.gyro_bias_dps);

    if (cfg->layer == MPU_LAYER_FIFO) {
        unsigned rate = cfg->fifo_rate_hz ? cfg->fifo_rate_hz : MPU_FIFO_RATE_HZ;
        long interval = lround(1000.0 / rate);
        if (interval < 1 || interval > 256)
            return fail(imu, "FIFO sample rate %u Hz is out of range", rate);
        imu->fifo_div = (int)interval - 1;
    } else {
        imu->fifo_div = MPU_SAMPLE_DIV;
    }
    imu->fifo_dt = (1 + imu->fifo_div) / 1000.0;
    imu->dma_hz = MPU_DMA_READ_HZ;

    if (pthread_mutex_init(&imu->lock, NULL) != 0)
        return fail(imu, "mutex: %s", strerror(errno));
    return 0;
}

/* ---- registers + chip setup ---- */

static int write_reg(mpu_t *imu, uint8_t reg, uint8_t value)
{
    uint8_t tx[2] = {(uint8_t)(reg & 0x7F), value}, rx[2];
    return spi_transfer(&imu->spi, tx, rx, 2, 0) < 0 ? fail_spi(imu) : 0;
}

/* The RX buffer includes one byte for the SPI register address phase. */
static int read_reg_frame(mpu_t *imu, uint8_t reg, uint8_t *rx, size_t size, uint32_t speed_hz)
{
    uint8_t tx[FIFO_BUF + 1];
    if (size > FIFO_BUF)
        return fail(imu, "read of %lu bytes is too long", (unsigned long)size);
    memset(tx, 0, size + 1);
    tx[0] = reg | MPU_READ;
    if (spi_transfer(&imu->spi, tx, rx, size + 1, speed_hz) < 0)
        return fail_spi(imu);
    return 0;
}

static int read_reg(mpu_t *imu, uint8_t reg, uint8_t *out, size_t size, uint32_t speed_hz)
{
    uint8_t rx[FIFO_BUF + 1];
    if (read_reg_frame(imu, reg, rx, size, speed_hz) < 0)
        return -1;
    memcpy(out, rx + 1, size);
    return 0;
}

int mpu_ping(mpu_t *imu)
{
    uint8_t who;
    if (read_reg(imu, MPU_WHO_AM_I, &who, 1, 0) < 0)
        return -1;
    return who;
}

static int chip_init(mpu_t *imu)
{
    bool fifo = imu->cfg.layer == MPU_LAYER_FIFO;
    if (write_reg(imu, MPU_PWR_MGMT_1, 0x80) < 0)                  /* reset */
        return -1;
    sleep_s(0.1);
    if (write_reg(imu, MPU_USER_CTRL, MPU_USER_I2C_IF_DIS) < 0 ||   /* I2C interface off (SPI only) */
        write_reg(imu, MPU_PWR_MGMT_1, 0x01) < 0 ||                 /* wake, clock from gyro PLL */
        write_reg(imu, MPU_PWR_MGMT_2, 0x00) < 0 ||                 /* all accel + gyro axes on */
        write_reg(imu, MPU_SMPLRT_DIV, (uint8_t)imu->fifo_div) < 0 ||
        write_reg(imu, MPU_CONFIG, MPU_DLPF_CFG | (fifo ? MPU_CONFIG_FIFO_STOP : 0)) < 0 ||
        write_reg(imu, MPU_GYRO_CONFIG, (uint8_t)(gyro_range_bits(imu->cfg.gyro_dps) << 3)) < 0 ||
        write_reg(imu, MPU_ACCEL_CONFIG, (uint8_t)(accel_range_bits(imu->cfg.accel_g) << 3)) < 0 ||
        write_reg(imu, MPU_ACCEL_CONFIG2, MPU_A_DLPF_CFG) < 0)
        return -1;
    sleep_s(0.05);                                                  /* gyro start-up */
    return 0;
}

/* ---- robot still: gyro bias at the start, and the calibration tool ---- */

/* one part of the still time */
typedef struct {
    double gyro[3], accel[3], noise, temp;
} still_block_t;

static int read_block(mpu_t *imu, double seconds, still_block_t *b)
{
    double sum[7] = {0}, sq[3] = {0};
    unsigned long n = 0;
    double end = now_s() + seconds;
    do {
        int16_t r[7];
        if (mpu_read_raw(imu, r) < 0)
            return -1;
        for (int i = 0; i < 7; i++)
            sum[i] += r[i];
        for (int i = 0; i < 3; i++)
            sq[i] += (double)r[4 + i] * r[4 + i];
        n++;
        sleep_s(0.001);                         /* the chip has a new sample every 1 ms */
    } while (now_s() < end);
    b->noise = 0;
    for (int i = 0; i < 3; i++) {
        double mean = sum[4 + i] / n;
        b->accel[i] = sum[i] / n * imu->accel_scale;
        b->gyro[i] = mean * imu->gyro_scale;
        b->noise = fmax(b->noise, sqrt(fmax(0, sq[i] / n - mean * mean)) * imu->gyro_scale);
    }
    b->temp = sum[3] / n / 333.87 + 21.0;
    return 0;
}

/* the last MPU_STILL_BLOCKS parts (oldest: first) -> out; true if the robot was still */
static bool judge_still(const still_block_t *b, int first, double seconds, mpu_still_t *out)
{
    enum { N = MPU_STILL_BLOCKS };
    double early[3] = {0}, late[3] = {0}, a[3], c[3], sq[3] = {0};
    memset(out, 0, sizeof *out);
    for (int k = 0; k < N; k++) {
        const still_block_t *p = &b[(first + k) % N];
        for (int i = 0; i < 3; i++) {
            out->gyro_dps[i] += p->gyro[i] / N;
            out->accel_g[i] += p->accel[i] / N;
            (k < N / 2 ? early : late)[i] += p->accel[i];
        }
        out->noise_dps = fmax(out->noise_dps, p->noise);
        out->temp_c += p->temp / N;
    }
    for (int k = 0; k < N; k++)
        for (int i = 0; i < 3; i++)
            sq[i] += (b[k].gyro[i] - out->gyro_dps[i]) * (b[k].gyro[i] - out->gyro_dps[i]) / N;
    out->drift_dps = sqrt(fmax(sq[0], fmax(sq[1], sq[2])));
    /* a slow steady turn gives equal parts: see it in the tilt between the two halves */
    unit(early, a);
    unit(late, c);
    double dx = a[0] - c[0], dy = a[1] - c[1], dz = a[2] - c[2];
    out->tilt_dps = sqrt(dx * dx + dy * dy + dz * dz) * 180 / M_PI / (seconds / 2);
    return out->drift_dps <= MPU_STILL_DPS && out->tilt_dps <= MPU_STILL_DPS && out->noise_dps <= MPU_STILL_NOISE_DPS;
}

int mpu_wait_still(mpu_t *imu, double seconds, double timeout_s, mpu_still_t *out)
{
    still_block_t block[MPU_STILL_BLOCKS];
    double end = now_s() + timeout_s;
    memset(out, 0, sizeof *out);
    for (int n = 0; !(imu->cfg.quit && *imu->cfg.quit); n++) {
        if (read_block(imu, seconds / MPU_STILL_BLOCKS, &block[n % MPU_STILL_BLOCKS]) < 0)
            return -1;
        if (n + 1 < MPU_STILL_BLOCKS)
            continue;
        if (judge_still(block, (n + 1) % MPU_STILL_BLOCKS, seconds, out))
            return 1;
        if (now_s() >= end)
            return 0;
    }
    return fail(imu, "stopped");
}

/* the gyro bias of this start -> RAM; the robot moves: keep the spare from flash */
static int start_bias(mpu_t *imu)
{
    if (imu->cfg.start_still_s <= 0)
        return 0;
    sleep_s(MPU_START_SETTLE_S);
    int r = mpu_wait_still(imu, imu->cfg.start_still_s, MPU_START_TIMEOUT_S, &imu->start);
    if (r > 0) {
        set_gyro_bias(imu, imu->start.gyro_dps);
        imu->bias_measured = true;
    }
    return r < 0 ? -1 : 0;
}

static int dma_start(mpu_t *imu);
static void dma_halt(mpu_t *imu);

int mpu_open(mpu_t *imu)
{
    if (spi_open(&imu->spi) < 0)
        return fail_spi(imu);
    int who = mpu_ping(imu);
    if (who < 0)
        goto error;
    imu->chip = mpu_chip_name((uint8_t)who);
    if (!imu->chip) {
        fail(imu, "ping failed on %s, CS = SPI controller: WHO_AM_I=0x%02x%s", imu->spi.device, who,
             who == 0x00 || who == 0xFF ? " (no answer, check wiring)" : "");
        goto error;
    }
    if (chip_init(imu) < 0 || start_bias(imu) < 0)
        goto error;
    if (imu->cfg.layer == MPU_LAYER_FIFO && mpu_fifo_reset(imu) < 0)
        goto error;
    if (imu->cfg.layer == MPU_LAYER_DMA && dma_start(imu) < 0)
        goto error;
    return 0;

error:
    dma_halt(imu);
    spi_close(&imu->spi);
    return -1;
}

void mpu_close(mpu_t *imu)
{
    dma_halt(imu);
    spi_close(&imu->spi);
}

/* ---- reads ---- */

/* raw counts -> read_ang_proj_raw of that sample */
static void raw_ang_proj(const mpu_t *imu, const int16_t raw[7], double ang_vel[3], double proj[3])
{
    double acc[3];
    for (int i = 0; i < 3; i++) {
        const double *a = imu->A[i], *g = imu->G[i];
        acc[i] = a[0] * raw[0] + a[1] * raw[1] + a[2] * raw[2] - imu->accel_off[i];
        ang_vel[i] = g[0] * raw[4] + g[1] * raw[5] + g[2] * raw[6];
    }
    mpu_gravity_from_accel(acc, proj);
}

static int dma_entry(mpu_t *imu, mpu_entry_t *e);

int mpu_read_raw(mpu_t *imu, int16_t raw[7])
{
    if (imu->dma_running) {
        mpu_entry_t e;
        if (dma_entry(imu, &e) < 0)
            return -1;
        memcpy(raw, e.raw, sizeof e.raw);
        return 0;
    }
    uint8_t data[14];
    if (read_reg(imu, MPU_ACCEL_XOUT_H, data, 14, MPU_SPI_READ_HZ) < 0)
        return -1;
    unpack7(data, raw);
    return 0;
}

int mpu_read(mpu_t *imu, mpu_sample_t *s)
{
    int16_t r[7];
    if (mpu_read_raw(imu, r) < 0)
        return -1;
    double acc[3], gyr[3];
    for (int i = 0; i < 3; i++) {
        acc[i] = r[i] * imu->accel_scale;
        gyr[i] = r[4 + i] * imu->gyro_scale * imu->cfg.cal.gyro_scale[i];
    }
    mpu_accel_body(imu, acc, s->accel_g);
    mpu_body(imu, gyr, s->gyro_dps);
    s->temp_c = r[3] / 333.87 + 21.0;
    return 0;
}

int mpu_read_ang_proj_raw(mpu_t *imu, const mpu_sample_t *s, double ang_vel[3], double proj_gravity[3])
{
    mpu_sample_t fresh;
    if (!s) {
        if (mpu_read(imu, &fresh) < 0)
            return -1;
        s = &fresh;
    }
    mpu_gravity_from_accel(s->accel_g, proj_gravity);
    for (int i = 0; i < 3; i++)
        ang_vel[i] = radians(s->gyro_dps[i]);
    return 0;
}

static int read_ang_proj_fifo(mpu_t *imu, double ang_vel[3], double proj_gravity[3]);

int mpu_read_ang_proj(mpu_t *imu, double ang_vel[3], double proj_gravity[3])
{
    if (imu->cfg.layer == MPU_LAYER_DMA) {
        mpu_entry_t e;
        if (dma_entry(imu, &e) < 0)
            return -1;
        if (imu->cfg.stats) {
            imu->fifo_last_n = e.seq - imu->dma_seq_read;      /* new reads since the last call */
            imu->dma_seq_read = e.seq;
            raw_ang_proj(imu, e.raw, imu->last_raw[0], imu->last_raw[1]);
            imu->has_last_raw = true;
        }
        memcpy(ang_vel, e.ang_vel, sizeof e.ang_vel);       /* filter off: the thread stored raw values */
        memcpy(proj_gravity, e.proj_gravity, sizeof e.proj_gravity);
        return 0;
    }
    if (imu->cfg.layer == MPU_LAYER_FIFO)
        return read_ang_proj_fifo(imu, ang_vel, proj_gravity);

    mpu_sample_t s;
    if (mpu_read(imu, &s) < 0)
        return -1;
    double t = now_s();
    if (imu->cfg.stats || !imu->use_filter) {
        double raw[2][3];
        mpu_read_ang_proj_raw(imu, &s, raw[0], raw[1]);
        if (imu->cfg.stats) {
            memcpy(imu->last_raw, raw, sizeof raw);
            imu->has_last_raw = true;
        }
        if (!imu->use_filter) {
            memcpy(ang_vel, raw[0], sizeof raw[0]);
            memcpy(proj_gravity, raw[1], sizeof raw[1]);
            return 0;
        }
    }
    double gyro[3];
    for (int i = 0; i < 3; i++)
        gyro[i] = radians(s.gyro_dps[i]) - imu->bias_rad[i];
    mpu_filter_update(&imu->filter, gyro, s.accel_g, t, ang_vel, proj_gravity);
    return 0;
}

/* ---- FIFO layer (chip FIFO at cfg.fifo_rate_hz) ---- */

int mpu_fifo_reset(mpu_t *imu)
{
    if (write_reg(imu, MPU_FIFO_EN, 0) < 0 ||
        write_reg(imu, MPU_USER_CTRL, MPU_USER_I2C_IF_DIS | MPU_USER_FIFO_RST) < 0 ||
        write_reg(imu, MPU_USER_CTRL, MPU_USER_I2C_IF_DIS | MPU_USER_FIFO_EN) < 0 ||
        write_reg(imu, MPU_FIFO_EN, MPU_FIFO_EN_TEMP_GYRO_ACCEL) < 0)
        return -1;
    if (imu->use_filter)
        mpu_filter_reset(&imu->filter);
    imu->has_fifo_out = false;
    return 0;
}

/* Every whole sample waiting in the chip FIFO into rx + 1 (n * 14 bytes; *len 0 if none). More than
 * MPU_FIFO_MAX_BACKLOG waiting (the caller stalled, or the FIFO filled up and stopped): FIFO
 * reset, *len 0. */
static int fifo_read(mpu_t *imu, uint8_t *rx, size_t *len)
{
    uint8_t c[3];
    *len = 0;
    if (read_reg_frame(imu, MPU_FIFO_COUNTH, c, 2, 0) < 0)
        return -1;
    unsigned count = ((c[1] << 8) | c[2]) & 0x1FFF;
    unsigned n = count / MPU_FIFO_FRAME;    /* whole frames only: the chip may be half way through one */
    if (n > MPU_FIFO_MAX_BACKLOG) {
        if (imu->cfg.stats)
            imu->fifo_resets++;
        return mpu_fifo_reset(imu);
    }
    if (n == 0)
        return 0;
    if (imu->cfg.stats) {
        imu->fifo_pulls++;
        if (n * MPU_FIFO_FRAME + 1 >= MPU_SPI_DMA_MIN_BYTES)
            imu->fifo_dma_pulls++;
    }
    if (read_reg_frame(imu, MPU_FIFO_R_W, rx, n * MPU_FIFO_FRAME, MPU_SPI_READ_HZ) < 0)
        return -1;
    *len = n * MPU_FIFO_FRAME;
    return 0;
}

static int read_ang_proj_fifo(mpu_t *imu, double ang_vel[3], double proj_gravity[3])
{
    uint8_t rx[FIFO_BUF + 1];
    const uint8_t *data = rx + 1;
    size_t len;
    if (fifo_read(imu, rx, &len) < 0)
        return -1;
    if (len == 0) {
        if (imu->has_fifo_out) {
            double age = now_s() - imu->fifo_last_sample_s;
            if (age > MPU_LAYER_STALE_S)
                return fail(imu, "no new IMU FIFO data in %.0f ms (limit %.0f ms)",
                            age * 1000, MPU_LAYER_STALE_S * 1000);
            if (imu->cfg.stats)
                imu->fifo_last_n = 0;           /* no new sample since the last call */
            memcpy(ang_vel, imu->fifo_out[0], sizeof imu->fifo_out[0]);
            memcpy(proj_gravity, imu->fifo_out[1], sizeof imu->fifo_out[1]);
            return 0;
        }
        /* just reset: start from the current registers */
        if (read_reg_frame(imu, MPU_ACCEL_XOUT_H, rx, MPU_FIFO_FRAME, MPU_SPI_READ_HZ) < 0)
            return -1;
        len = MPU_FIFO_FRAME;
    }
    imu->fifo_last_sample_s = now_s();
    size_t n = len / MPU_FIFO_FRAME;
    if (imu->cfg.stats) {
        imu->fifo_last_n = n;
        imu->fifo_samples += n;
    }
    if (imu->use_filter)
        mpu_filter_update_frames(&imu->filter, data, n, imu->A, imu->accel_off, imu->G, imu->fifo_dt, imu->bias_rad,
                                 imu->fifo_out[0], imu->fifo_out[1]);
    if (!imu->use_filter || imu->cfg.stats) {
        int16_t r[7];                           /* newest sample, unfiltered */
        double raw[2][3];
        unpack7(data + len - MPU_FIFO_FRAME, r);
        raw_ang_proj(imu, r, raw[0], raw[1]);
        if (imu->cfg.stats) {
            memcpy(imu->last_raw, raw, sizeof raw);
            imu->has_last_raw = true;
        }
        if (!imu->use_filter)
            memcpy(imu->fifo_out, raw, sizeof raw);
    }
    imu->has_fifo_out = true;
    memcpy(ang_vel, imu->fifo_out[0], sizeof imu->fifo_out[0]);
    memcpy(proj_gravity, imu->fifo_out[1], sizeof imu->fifo_out[1]);
    return 0;
}

/* ---- "dma" layer: background reader thread at MPU_DMA_READ_HZ ----
 *
 * chip (1 kHz) --SPI, 64 bytes, DMA--> spidev kernel buffer --copy--> 64-byte buffer
 *   --> filter (dt = time since the previous read) --> pool (MPU_POOL_SIZE entries in RAM)
 *   --> mpu_read_ang_proj returns the newest entry */

static int compare_entry(const void *a, const void *b)
{
    const mpu_entry_t *x = a, *y = b;
    return (x->seq > y->seq) - (x->seq < y->seq);
}

int mpu_pool(mpu_t *imu, mpu_entry_t out[MPU_POOL_SIZE])
{
    int n = 0;
    pthread_mutex_lock(&imu->lock);
    for (int i = 0; i < MPU_POOL_SIZE; i++)
        if (imu->pool[i].seq)
            out[n++] = imu->pool[i];
    pthread_mutex_unlock(&imu->lock);
    qsort(out, (size_t)n, sizeof out[0], compare_entry);
    return n;
}

/* the reader thread: one 64-byte DMA read + one filter step every 1 / dma_hz s */
static void *dma_run(void *arg)
{
    mpu_t *imu = arg;

    if (MPU_LAYER_PRIORITY > 0) {
        struct sched_param p;
        memset(&p, 0, sizeof p);
        p.sched_priority = MPU_LAYER_PRIORITY;
        int r = pthread_setschedparam(pthread_self(), SCHED_FIFO, &p);
        if (r == 0)
            snprintf(imu->dma_priority, sizeof imu->dma_priority, "SCHED_FIFO %d", MPU_LAYER_PRIORITY);
        else
            snprintf(imu->dma_priority, sizeof imu->dma_priority, "normal scheduling (%s)", strerror(r));
    } else {
        snprintf(imu->dma_priority, sizeof imu->dma_priority, "normal scheduling");
    }

    uint8_t tx[MPU_DMA_READ_SIZE + 1], rx[MPU_DMA_READ_SIZE + 1];
    memset(tx, 0, sizeof tx);
    tx[0] = MPU_DMA_READ_REG | MPU_READ;
    const uint8_t *frame = rx + 1 + (MPU_DMA_READ_SIZE - MPU_FIFO_FRAME);    /* the last 14 bytes */
    const double period = 1.0 / imu->dma_hz;
    const double min_sleep = period / 8;    /* always sleep a little, even when late: a SCHED_FIFO
                                               thread that never sleeps freezes the board */
    const bool stats = imu->cfg.stats;
    unsigned long seq = 0;
    bool have_prev = false;
    double t_prev = 0, next_t = now_s();

    while (!imu->dma_stop) {
        if (spi_transfer(&imu->spi, tx, rx, sizeof tx, MPU_SPI_READ_HZ) < 0) {
            snprintf(imu->dma_error, sizeof imu->dma_error, "%s: %s", imu->spi.device, strerror(errno));
            break;
        }
        double t = now_s();
        mpu_entry_t e;
        unpack7(frame, e.raw);
        double gap = have_prev ? t - t_prev : 0.0;    /* between this read (seq + 1) and the one before */

        if (imu->use_filter) {
            double dt = period;
            if (have_prev) {
                dt = gap;
                if (dt > MPU_FILTER_MAX_GAP_S)        /* stalled: start the filter over from this sample */
                    mpu_filter_reset(&imu->filter);
            }
            mpu_filter_update_frames(&imu->filter, frame, 1, imu->A, imu->accel_off, imu->G, dt, imu->bias_rad,
                                     e.ang_vel, e.proj_gravity);
        } else {
            raw_ang_proj(imu, e.raw, e.ang_vel, e.proj_gravity);
        }
        t_prev = t;
        seq++;
        e.seq = seq;
        e.t = t;

        pthread_mutex_lock(&imu->lock);
        imu->pool[seq % MPU_POOL_SIZE] = e;
        imu->latest = e;
        if (stats) {
            imu->dma_reads = seq;
            if (have_prev) {
                imu->dma_last_gap_s = gap;
                if (gap > imu->dma_max_gap_s)
                    imu->dma_max_gap_s = gap;
                if (gap > imu->win_gap_s) {
                    imu->win_gap_s = gap;
                    imu->win_gap_seq = seq;
                }
            }
        }
        pthread_mutex_unlock(&imu->lock);
        have_prev = true;

        next_t += period;
        double d = next_t - now_s();
        if (d < 0) {
            if (stats) {
                pthread_mutex_lock(&imu->lock);
                imu->dma_late++;
                pthread_mutex_unlock(&imu->lock);
            }
            if (d < -period)                    /* far behind: restart the schedule, don't burst */
                next_t = now_s();
        }
        sleep_s(d > min_sleep ? d : min_sleep);
    }
    imu->dma_done = true;
    return NULL;
}

static int dma_start(mpu_t *imu)
{
    imu->dma_stop = false;
    imu->dma_done = false;
    imu->dma_error[0] = '\0';
    memset(imu->pool, 0, sizeof imu->pool);
    memset(&imu->latest, 0, sizeof imu->latest);
    imu->dma_seq_read = 0;
    imu->dma_reads = imu->dma_late = 0;
    imu->dma_max_gap_s = imu->dma_last_gap_s = 0.0;
    imu->win_gap_s = 0.0;
    imu->win_gap_seq = 0;
    imu->win_reads0 = imu->win_late0 = 0;
    if (imu->use_filter)
        mpu_filter_reset(&imu->filter);

    int r = pthread_create(&imu->dma_thread, NULL, dma_run, imu);
    if (r != 0)
        return fail(imu, "IMU reader thread: %s", strerror(r));
    imu->dma_running = true;

    double end = now_s() + 1.0;                 /* until the first result is in the pool */
    while (now_s() < end) {
        pthread_mutex_lock(&imu->lock);
        unsigned long seq = imu->latest.seq;
        pthread_mutex_unlock(&imu->lock);
        if (seq || imu->dma_done)
            break;
        sleep_s(0.001);
    }
    mpu_entry_t e;
    return dma_entry(imu, &e);                  /* fails if the thread failed at its start */
}

static void dma_halt(mpu_t *imu)
{
    if (!imu->dma_running)
        return;
    imu->dma_stop = true;
    pthread_join(imu->dma_thread, NULL);
    imu->dma_running = false;
}

/* the newest pool entry; -1 if the thread stopped or the entry is stale */
static int dma_entry(mpu_t *imu, mpu_entry_t *e)
{
    if (!imu->dma_running || imu->dma_done) {
        if (imu->dma_error[0])
            return fail(imu, "IMU reader thread is not running: %s", imu->dma_error);
        return fail(imu, "IMU reader thread is not running");
    }
    pthread_mutex_lock(&imu->lock);
    *e = imu->latest;
    pthread_mutex_unlock(&imu->lock);
    if (e->seq == 0)
        return fail(imu, "IMU reader thread has no data yet");
    double age = now_s() - e->t;
    if (age > MPU_LAYER_STALE_S)
        return fail(imu, "IMU data is %.0f ms old (reader thread stalled, limit %.0f ms)",
                    age * 1000, MPU_LAYER_STALE_S * 1000);
    return 0;
}

/* ---- descriptions (printouts, log headers) ---- */

void mpu_describe_layer(mpu_t *imu, char *buf, size_t size)
{
    if (imu->cfg.layer == MPU_LAYER_DMA) {
        snprintf(buf, size, "%d Hz DMA layer: a thread reads %d bytes by SPI DMA every %.1f ms (chip at %g Hz), "
                 "filter on every read, pool of %d (%.0f ms)%s%s",
                 imu->dma_hz, MPU_DMA_READ_SIZE + 1, 1000.0 / imu->dma_hz, 1.0 / imu->fifo_dt,
                 MPU_POOL_SIZE, 1000.0 * MPU_POOL_SIZE / imu->dma_hz,
                 imu->dma_priority[0] ? ", " : "", imu->dma_priority);
    } else if (imu->cfg.layer == MPU_LAYER_FIFO) {
        snprintf(buf, size, "%g Hz FIFO layer: filter on every sample (dt %.1f ms), burst read by DMA from %d samples",
                 1.0 / imu->fifo_dt, imu->fifo_dt * 1000,
                 (MPU_SPI_DMA_MIN_BYTES - 1 + MPU_FIFO_FRAME - 1) / MPU_FIFO_FRAME);
    } else {
        snprintf(buf, size, "no layer (one register read per call, chip at %g Hz)", 1.0 / imu->fifo_dt);
    }
}

void mpu_describe_filter(mpu_t *imu, char *buf, size_t size)
{
    char level[128], layer[256], filt[128], cal[160];
    const double *v = imu->cfg.cal.level_gravity, *b = imu->gyro_bias_dps;
    snprintf(level, sizeof level, "calibration %s, level %+.5f %+.5f %+.5f",
             imu->cfg.cal_from_file ? "from imu_calib.txt" : "DEFAULT (no imu_calib.txt)", v[0], v[1], v[2]);
    mpu_describe_layer(imu, layer, sizeof layer);

    if (!imu->use_filter) {
        snprintf(buf, size, "no filter (raw: accel-only gravity, no gyro bias removal); %s; %s", level, layer);
        return;
    }
    snprintf(cal, sizeof cal, "gyro bias %+.3f %+.3f %+.3f dps (chip axes, %s)", b[0], b[1], b[2],
             imu->bias_measured ? "measured at this start" : "the SPARE, not measured at this start");
    mpu_filter_describe(&imu->filter, filt, sizeof filt);
    snprintf(buf, size, "%s; %s; %s; %s", cal, level, filt, layer);
}

void mpu_describe_layer_stats(mpu_t *imu, char *buf, size_t size)
{
    mpu_layer_t layer = imu->cfg.layer;
    if (!imu->cfg.stats && layer != MPU_LAYER_NONE) {
        snprintf(buf, size, "%s layer: no stats (cfg.stats = true counts reads and gaps)",
                 layer == MPU_LAYER_DMA ? "DMA" : "FIFO");
        return;
    }
    if (layer == MPU_LAYER_DMA) {
        pthread_mutex_lock(&imu->lock);         /* take this interval's largest gap, start the next one */
        double gap = imu->win_gap_s, last = imu->dma_last_gap_s;
        unsigned long pair = imu->win_gap_seq, reads = imu->dma_reads, late = imu->dma_late;
        imu->win_gap_s = 0.0;
        imu->win_gap_seq = 0;
        pthread_mutex_unlock(&imu->lock);

        unsigned long n = reads - imu->win_reads0, k = late - imu->win_late0;
        imu->win_reads0 = reads;
        imu->win_late0 = late;
        char pair_text[48] = "";
        if (pair)
            snprintf(pair_text, sizeof pair_text, " (#%lu->#%lu)", pair - 1, pair);
        snprintf(buf, size, "DMA layer: %lu reads, %lu late, largest gap between 2 reads %.2f ms%s, "
                 "last gap %.2f ms%s%s",
                 n, k, gap * 1000, pair_text, last * 1000,
                 imu->dma_error[0] ? ", STOPPED: " : "", imu->dma_error);
        return;
    }
    if (layer == MPU_LAYER_FIFO) {
        snprintf(buf, size, "FIFO: %lu samples in %lu pulls (%lu by DMA), %lu resets",
                 imu->fifo_samples, imu->fifo_pulls, imu->fifo_dma_pulls, imu->fifo_resets);
        return;
    }
    buf[0] = '\0';
}
