/*
 * MPU-6500 IMU ("MPU-92/65" module) over SPI on the RV1106 (Luckfox Pico). C port of MPU9265.py.
 * Gives the policy its angular velocity and projected gravity, in robot body axes, filtered.
 *
 *     mpu_config_t cfg;
 *     mpu_default_config(&cfg);            // the SETTINGS below; change fields before mpu_init
 *     mpu_load_calib(&cfg, err, sizeof err);   // the calibration kept in flash (imu_calib.h)
 *     mpu_t imu;
 *     if (mpu_init(&imu, &cfg) < 0 || mpu_open(&imu) < 0) { puts(imu.error); return 1; }
 *     double ang_vel[3], proj_gravity[3];
 *     mpu_read_ang_proj(&imu, ang_vel, proj_gravity);    // rad/s, unit vector: body axes, filtered
 *     mpu_sample_t s;
 *     mpu_read(&imu, &s);                                 // accel_g, gyro_dps, temp_c: body axes, no filter
 *     mpu_read_ang_proj_raw(&imu, NULL, ang_vel, proj_gravity);  // body axes, no filter, no bias removed
 *     imu.gyro_bias_dps                                   // the bias in use (chip axes)
 *     mpu_close(&imu);
 *
 *     cfg.to_body = identity                // chip axes, e.g. to check the mounting
 *     cfg.filter = false                    // read_ang_proj = read_ang_proj_raw
 *     cfg.layer = MPU_LAYER_FIFO            // chip FIFO drained per call instead
 *     cfg.layer = MPU_LAYER_NONE            // one register read + filter step per call
 *     mpu_pool(&imu, ...)                   // "dma": the last MPU_POOL_SIZE results, oldest first
 *     cfg.stats = true                      // + counters, gap timing, last_raw (test tools)
 *
 * DMA layer (MPU_LAYER_DMA, default): mpu_open() starts a background thread that reads the chip
 * MPU_DMA_READ_HZ (800) times per second. Each read is one 64-byte SPI transfer (the sample
 * registers plus the registers before them; 64 bytes is the RV1106 SPI driver's DMA threshold, so
 * every read is moved by DMA). The thread filters every read (dt = the measured time since the
 * previous read) and puts the result in a pool of MPU_POOL_SIZE entries in RAM.
 * mpu_read_ang_proj() (the policy's 100 Hz pull) returns the newest result: no SPI, no filtering in
 * the caller. mpu_close() stops the thread.
 *     chip (1 kHz) --SPI DMA 64 B--> spidev kernel buffer --> buffer --> filter --> pool
 * FIFO layer (MPU_LAYER_FIFO): the chip samples at cfg.fifo_rate_hz into its own 512-byte FIFO; each
 * mpu_read_ang_proj() drains it in one burst (DMA if >= 64 bytes) and filters every sample.
 *
 * Filter (mpu_filter_t; read_ang_proj only, read / read_raw stay raw):
 *     gyro bias     measured at every start (robot still), subtracted; then corrected slowly in roll and pitch
 *     ang_vel       1st-order low-pass of the bias-free gyro, cutoff MPU_GYRO_LPF_HZ
 *     proj_gravity  complementary filter: the last estimate turned by the gyro (no lag, no tilt from
 *                   acceleration, but drifts), pulled toward the accelerometer's direction with time
 *                   constant MPU_GRAVITY_TAU_S (no drift); samples with |accel| more than
 *                   MPU_ACCEL_REJECT_G from 1 g (bumps, hard acceleration) are not used.
 *
 * Wiring (module pin -> RV1106):
 *     SCL -> pin 49 GPIO1_C1 (SPI0 CLK)       SDA -> pin 50 GPIO1_C2 (SPI0 MOSI)
 *     AD0 -> pin 51 GPIO1_C3 (SPI0 MISO)      NCS -> pin 48 GPIO1_C0 (SPI0 CS0, driven by the SPI controller)
 *
 * The test and calibration tools (every, timing, level_cal ...) are in mpu9265_main.c.
 */
#ifndef MPU9265_H
#define MPU9265_H

#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>

#include "imu_calib.h"
#include "spi.h"

/* ================================================================================================
 * 1. SETTINGS (the defaults of mpu_config_t, see mpu_default_config)
 * ================================================================================================ */

/* ---- 1a. MOUNTING: chip axes -> robot body axes (x forward, y left, z up) ----
 * MPU_IMU_TO_BODY: v_body = IMU_TO_BODY . v_chip, applied in read() to accel and gyro (so
 * read_ang_proj and the test tools are in body axes too; read_raw is not). Row i = which chip axis
 * becomes body axis i. Entries 0 / +1 / -1, one non-zero per row and per column, determinant +1
 * (a rotation: -1 is a mirror no mounting can produce, and it flips the gyro signs; on the
 * diagonal use an even number of -1, never just one). Examples:
 *   chip X/Y/Z arrows = body forward/left/up:          {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
 *   180 deg about x (upside down, X forward, Y right): {{1, 0, 0}, {0, -1, 0}, {0, 0, -1}}  <- until 2026-11-20
 *   180 deg about y (upside down, X pointing back):    {{-1, 0, 0}, {0, 1, 0}, {0, 0, -1}}
 *   180 deg about z (face up, X pointing back):        {{-1, 0, 0}, {0, -1, 0}, {0, 0, 1}}
 * Check with the robot upright (mpu9265 every_ang_proj 5): proj_gravity about (0, 0, -1);
 * nose down -> gx goes toward +1; turning left (CCW seen from above) -> wz > 0 */
static const int MPU_IMU_TO_BODY[3][3] = {      /* 2026-11-20: no rotation, raw chip axes */
    {1, 0, 0},
    {0, 1, 0},
    {0, 0, 1},
};

/* ---- CALIBRATION: what is kept where ----
 *   in flash, measured once (imu_calib.h, by hand with the mpu9265 tool):
 *       accel bias and scale, gyro scale, the level pose, a spare gyro bias
 *   in RAM, at every start (mpu_open): the gyro bias; the first roll and pitch come from the accelerometer
 *   while running: the bias in roll and pitch follows the chip as it warms up (MPU_BIAS_LEARN_S)
 * Start: wait MPU_START_SETTLE_S, then take the first MPU_START_STILL_S in which the robot is still. If it moves for
 * MPU_START_TIMEOUT_S, the spare from flash is used, with a warning. Nothing is written to flash at the start.
 * Still = the MPU_STILL_BLOCKS parts of that time agree within MPU_STILL_DPS, the tilt changes slower than that, and
 * no part shakes more than MPU_STILL_NOISE_DPS (the chip's own noise is about 0.2). */
#define MPU_START_SETTLE_S      0.5
#define MPU_START_STILL_S       2.0     /* 0 = do not measure: use the spare */
#define MPU_START_TIMEOUT_S     8.0
#define MPU_STILL_DPS           0.2
#define MPU_STILL_NOISE_DPS     1.0
#define MPU_STILL_BLOCKS        20

/* ---- 1b. SOFTWARE FILTER ---- */
#define MPU_FILTER              1       /* 0: read_ang_proj returns the raw values */
#define MPU_GYRO_LPF_HZ         50.0    /* ang_vel: 1st-order low-pass cutoff, Hz (~3.2 ms lag); 0 = off */
#define MPU_GRAVITY_TAU_S       0.5     /* proj_gravity: how fast it follows the accelerometer, s; 0 = accel only */
#define MPU_ACCEL_REJECT_G      0.2     /* |accel| outside 1 +- this (g): that sample's accel is not used */
#define MPU_BIAS_LEARN_S        60.0    /* time constant with which the gyro bias (roll, pitch) follows the accel; 0 = off */
#define MPU_BIAS_LEARN_MAX_DPS  2.0     /* at most this far from the bias of the start */
#define MPU_FILTER_MAX_GAP_S    0.2     /* a longer gap between two reads: the filter starts over from accel */

/* ---- 1c. LAYER: how read_ang_proj gets its samples ---- */
typedef enum { MPU_LAYER_DMA, MPU_LAYER_FIFO, MPU_LAYER_NONE } mpu_layer_t;
#define MPU_LAYER               MPU_LAYER_DMA
#define MPU_DMA_READ_HZ         800     /* "dma": reads per second = DMA transfers per second */
#define MPU_POOL_SIZE           80      /* "dma": filtered results kept in RAM (80 = 100 ms at 800 Hz) */
#define MPU_LAYER_PRIORITY      60      /* "dma": SCHED_FIFO priority of the reader thread, above the
                                           runners' REALTIME_PRIORITY 50; 0 = normal scheduling */
#define MPU_LAYER_STALE_S       0.1     /* "dma": read_ang_proj fails if the newest result is older
                                           (never balance on frozen IMU data) */
#define MPU_FIFO_RATE_HZ        500     /* "fifo": chip sample rate into the FIFO: 1000 / an integer */
#define MPU_FIFO_MAX_BACKLOG    30      /* more samples waiting = the caller stalled: FIFO reset (< 36) */

/* ---- 1d. CHIP SETUP ---- */
#define MPU_ACCEL_RANGE_G       4       /* +-g: 2, 4, 8, 16 */
#define MPU_GYRO_RANGE_DPS      1000    /* +-deg/s: 250, 500, 1000, 2000 */
#define MPU_DLPF_CFG            1       /* chip gyro low-pass: 184 Hz, ~2.9 ms delay, 1 kHz internal rate */
#define MPU_A_DLPF_CFG          1       /* chip accel low-pass: 218.1 Hz, ~1.9 ms delay */
#define MPU_SAMPLE_DIV          0       /* "dma" / "none": 1 kHz / (1 + 0) = 1 kHz output */

/* ---- 1e. SPI ---- */
#define MPU_DEFAULT_SPI         "/dev/spidev0.0"
#define MPU_SPI_HZ              4000000 /* config writes, WHO_AM_I + FIFO count reads */
#define MPU_SPI_READ_HZ         4000000 /* sensor data reads; 16 and 20 MHz corrupt on this wiring */
#define MPU_SPI_MODE            0       /* MPU-6500 latches on the rising edge: mode 0 or 3 */

/* ================================================================================================
 * 2. CHIP CONSTANTS (MPU-6500 register map, datasheet: do not edit)
 * ================================================================================================ */
#define MPU_SMPLRT_DIV      0x19
#define MPU_CONFIG          0x1A
#define MPU_GYRO_CONFIG     0x1B
#define MPU_ACCEL_CONFIG    0x1C
#define MPU_ACCEL_CONFIG2   0x1D
#define MPU_FIFO_EN         0x23
#define MPU_ACCEL_XOUT_H    0x3B    /* 14 bytes: ax ay az temp gx gy gz, big-endian int16 */
#define MPU_USER_CTRL       0x6A
#define MPU_PWR_MGMT_1      0x6B
#define MPU_PWR_MGMT_2      0x6C
#define MPU_FIFO_COUNTH     0x72
#define MPU_FIFO_R_W        0x74
#define MPU_WHO_AM_I        0x75
#define MPU_READ            0x80    /* set bit 7 of the register address to read */

#define MPU_USER_I2C_IF_DIS 0x10
#define MPU_USER_FIFO_EN    0x40
#define MPU_USER_FIFO_RST   0x04
#define MPU_CONFIG_FIFO_STOP 0x40
#define MPU_FIFO_EN_TEMP_GYRO_ACCEL 0xF8
#define MPU_FIFO_FRAME      14      /* bytes per sample in the FIFO (accel, temp, gyro) */

#define MPU_SPI_DMA_MIN_BYTES 64    /* RV1106 SPI driver: transfers this long or longer go by DMA */
#define MPU_DMA_READ_SIZE   (MPU_SPI_DMA_MIN_BYTES - 1)     /* data bytes per read (+ 1 address byte = 64) */
#define MPU_DMA_READ_REG    (MPU_ACCEL_XOUT_H - (MPU_DMA_READ_SIZE - 14))  /* 0x0A: ends with the sample */

/* WHO_AM_I value -> chip name, or NULL */
const char *mpu_chip_name(uint8_t who);

/* chip low-pass setting -> bandwidth Hz, delay ms (for timing); false if unknown */
bool mpu_gyro_dlpf_delay(int cfg, double *bw_hz, double *delay_ms);
bool mpu_accel_dlpf_delay(int cfg, double *bw_hz, double *delay_ms);

/* ================================================================================================
 * 4. ROTATION + GRAVITY
 * ================================================================================================ */

/* 0 if m is a 3x3 axis rotation (0/+-1 entries, determinant +1); else -1 with the reason in err */
int mpu_check_rotation(const int m[3][3], char *err, size_t errlen);

/* rotation R (smallest one) with R . unit(gravity) = (0, 0, -1); -1 with err if more than 60 deg off */
int mpu_level_rotation(const double gravity[3], double R[3][3], char *err, size_t errlen);

/* accelerometer (g, body axes) -> gravity direction unit vector; returns |accel| in g.
 * Free fall (|accel| ~ 0): (0, 0, -1). */
double mpu_gravity_from_accel(const double accel_g[3], double gravity[3]);

/* ================================================================================================
 * 5. FILTER
 * ================================================================================================
 * One update per read, dt measured between updates (body axes throughout):
 *   ang_vel      w += a * (gyro - w),  a = dt / (dt + 1 / (2 pi GYRO_LPF_HZ))
 *   proj_gravity g_pred = g + dt * (g x gyro)      gravity turned by the body's rotation
 *                g = unit(g_pred + k * (g_acc - g_pred)),  k = dt / (GRAVITY_TAU_S + dt)
 *                k = 0 when |accel| is more than ACCEL_REJECT_G from 1 g
 * gyro is the bias-free rate (rad/s); the gravity part uses it unfiltered (no lag).
 *   bias         b += dt / (GRAVITY_TAU_S BIAS_LEARN_S) (g_pred x g_acc), subtracted from gyro first: a leftover bias
 *                holds g_pred beside g_acc by b GRAVITY_TAU_S. Turning about the vertical does not show there.
 * Starts (and starts over after a gap > FILTER_MAX_GAP_S) from the accelerometer alone. */
typedef struct {
    double lpf_hz, tau_s, reject_g, max_gap_s, learn_s, learn_max;
    bool has_t;             /* t is set */
    double t;               /* time of the last update (monotonic s) */
    bool has_state;         /* w and g are set */
    double w[3];            /* filtered angular velocity, rad/s */
    double g[3];            /* filtered gravity direction, unit vector */
    double bias[3];         /* gyro bias learned since the start, rad/s; a reset keeps it */
    unsigned long accel_used;       /* updates whose accel corrected the gravity estimate */
    unsigned long accel_rejected;   /* updates whose accel was not used */
} mpu_filter_t;

void mpu_filter_init(mpu_filter_t *f);
void mpu_filter_reset(mpu_filter_t *f);
void mpu_filter_describe(const mpu_filter_t *f, char *buf, size_t size);

/* gyro (rad/s, bias removed), accel_g (g), t (monotonic s) -> ang_vel, proj_gravity */
void mpu_filter_update(mpu_filter_t *f, const double gyro[3], const double accel_g[3], double t,
                       double ang_vel[3], double proj_gravity[3]);

/* The same math over n samples taken dt apart, decoded straight from the FIFO bytes
 * (n * 14 bytes, big-endian int16, oldest first). A = chip counts -> body g, accel_off = accel bias (body axes,
 * g), G = chip counts -> body rad/s, bias_rad = gyro bias (body axes, rad/s). Returns the newest; the next
 * mpu_filter_update() starts over. */
void mpu_filter_update_frames(mpu_filter_t *f, const uint8_t *data, size_t n, double A[3][3],
                              const double accel_off[3], double G[3][3], double dt, const double bias_rad[3],
                              double ang_vel[3], double proj_gravity[3]);

/* ================================================================================================
 * 6. IMU
 * ================================================================================================ */

typedef struct {
    const char *spi;            /* spidev device */
    int accel_g;                /* +-g range */
    int gyro_dps;               /* +-deg/s range */
    uint32_t speed_hz;          /* SPI clock for config writes */
    uint8_t mode;               /* SPI mode */
    int to_body[3][3];          /* chip axes -> body axes (x forward, y left, z up) */
    bool filter;                /* software filter on */
    imu_calib_t cal;            /* from flash (mpu_load_calib) */
    bool cal_from_file;         /* cal was read from the file, not the defaults */
    bool has_level;             /* turn the axes so that cal.level_gravity reads (0, 0, -1) */
    double start_still_s;       /* gyro bias at the start: MPU_START_STILL_S; 0 = use cal.gyro_bias_dps */
    const volatile sig_atomic_t *quit;  /* the start stops waiting when this is set (NULL: never) */
    mpu_layer_t layer;
    unsigned fifo_rate_hz;      /* 0 uses MPU_FIFO_RATE_HZ; chip rate is 1000 / (1 + divider) */
    bool stats;                 /* counters, gap timing, last_raw (test tools) */
} mpu_config_t;

/* the SETTINGS, with the default calibration */
void mpu_default_config(mpu_config_t *cfg);

/* The calibration file into cfg. 1 = read, 0 = no file (the defaults stay), -1 = damaged, with err. */
int mpu_load_calib(mpu_config_t *cfg, char *err, size_t errlen);

/* The gyro and the accel while the robot is still: means over `seconds`, CHIP axes, not calibrated. */
typedef struct {
    double gyro_dps[3], accel_g[3];
    double drift_dps;           /* spread between the parts, largest axis */
    double noise_dps;           /* spread inside a part, largest axis */
    double tilt_dps;            /* how fast the tilt changed */
    double temp_c;
} mpu_still_t;

/* one read(): body axes */
typedef struct {
    double accel_g[3];
    double gyro_dps[3];
    double temp_c;
} mpu_sample_t;

/* a "dma" pool entry */
typedef struct {
    unsigned long seq;          /* the read's number: 1, 2, ... (0 = empty) */
    double t;                   /* monotonic s right after the read */
    double ang_vel[3];
    double proj_gravity[3];
    int16_t raw[7];             /* the 7 int16 counts, chip axes */
} mpu_entry_t;

typedef struct {
    mpu_config_t cfg;
    spi_t spi;
    const char *chip;           /* chip name, once open */
    double level[3][3];         /* level correction, applied after to_body (cfg.has_level) */
    double accel_scale;         /* g per LSB */
    double gyro_scale;          /* deg/s per LSB */
    bool use_filter;
    mpu_filter_t filter;
    double gyro_bias_dps[3];    /* chip axes: measured at the start (or the spare); subtracted in read_ang_proj */
    bool bias_measured;         /* false: the spare is in use */
    mpu_still_t start;          /* that measurement, or the last try */
    double R[3][3];             /* chip -> body (to_body, then level) */
    double A[3][3];             /* counts -> body g, scale calibrated */
    double accel_off[3];        /* accel bias, body axes, g */
    double G[3][3];             /* counts -> body rad/s, scale calibrated */
    double bias_rad[3];         /* body axes, rad/s */
    bool has_last_raw;
    double last_raw[2][3];      /* stats: read_ang_proj_raw of the newest sample (ang_vel, proj_gravity) */

    /* "fifo" layer */
    int fifo_div;               /* SMPLRT_DIV value */
    double fifo_dt;             /* time between chip samples, s */
    unsigned long fifo_last_n;  /* new samples the last read_ang_proj got */
    unsigned long fifo_samples, fifo_pulls, fifo_dma_pulls, fifo_resets;
    bool has_fifo_out;
    double fifo_last_sample_s;  /* last fresh FIFO batch or initial register sample */
    double fifo_out[2][3];      /* last read_ang_proj result */

    /* "dma" layer */
    int dma_hz;
    unsigned long dma_reads;    /* stats: 64-byte DMA reads since open */
    unsigned long dma_late;     /* stats: times the reader fell behind its schedule */
    double dma_max_gap_s;       /* stats: longest time between two consecutive reads since open */
    double dma_last_gap_s;      /* stats: time between the two newest reads */
    double win_gap_s;           /* largest gap since the last describe_layer_stats */
    unsigned long win_gap_seq;  /* its second read (0 = none) */
    unsigned long win_reads0, win_late0;
    char dma_priority[96];      /* the thread's scheduling, text */
    pthread_t dma_thread;
    bool dma_running;           /* the thread was started and not joined */
    volatile bool dma_stop;
    volatile bool dma_done;     /* the thread ended */
    char dma_error[128];        /* why the thread ended */
    pthread_mutex_t lock;       /* guards the pool, the latest entry, the gap window */
    mpu_entry_t pool[MPU_POOL_SIZE];
    mpu_entry_t latest;         /* newest pool entry (seq 0 = none yet) */
    unsigned long dma_seq_read; /* seq of the entry read_ang_proj returned last */

    char error[192];            /* message of the last failure */
} mpu_t;

/* Check the config and work out the matrices. 0, or -1 with imu->error. */
int mpu_init(mpu_t *imu, const mpu_config_t *cfg);

/* Open the SPI, check WHO_AM_I, set the chip up, measure the gyro bias (the robot must be still for about
 * MPU_START_SETTLE_S + start_still_s), start the layer. 0, or -1 with imu->error. */
int mpu_open(mpu_t *imu);
void mpu_close(mpu_t *imu);

/* Read WHO_AM_I (0x70 MPU-6500, 0x71 MPU-9250). Needs only the SPI open. -1 on error. */
int mpu_ping(mpu_t *imu);

/* ang_vel (rad/s, bias removed, low-pass) and proj_gravity (unit vector, (0, 0, -1) upright),
 * body axes. With the filter off: read_ang_proj_raw.
 * "dma": the newest result of the reader thread (no SPI here); fails if the thread stopped or
 * its newest result is older than MPU_LAYER_STALE_S.
 * "fifo": filters every chip sample since the last call and returns the newest. Fails if no
 * new samples arrive for MPU_LAYER_STALE_S.
 * "none": the filter's time step is the time between calls: call it once per cycle.
 * 0, or -1 with imu->error. */
int mpu_read_ang_proj(mpu_t *imu, double ang_vel[3], double proj_gravity[3]);

/* Unfiltered: ang_vel as measured (no bias removal), proj_gravity from the accelerometer alone.
 * s: a mpu_read() sample to use instead of reading a new one (NULL: read one). */
int mpu_read_ang_proj_raw(mpu_t *imu, const mpu_sample_t *s, double ang_vel[3], double proj_gravity[3]);

/* accel_g (calibrated), gyro_dps (scale calibrated, bias still in it), temp_c, body axes */
int mpu_read(mpu_t *imu, mpu_sample_t *s);

/* ax ay az temp gx gy gz as raw int16 counts, chip axes (not rotated).
 * While the "dma" reader thread runs: its newest read (no SPI from the caller). */
int mpu_read_raw(mpu_t *imu, int16_t raw[7]);

/* chip-axes vector -> body axes (to_body, then the level correction) */
void mpu_body(const mpu_t *imu, const double v[3], double out[3]);

/* Wait until the robot has been still for `seconds` and give the means of that time. 1 = done, 0 = it moved until
 * timeout_s (out = the last try), -1 = error with imu->error. Not while the "dma" reader thread runs. */
int mpu_wait_still(mpu_t *imu, double seconds, double timeout_s, mpu_still_t *out);

/* accel reading (g, chip axes) -> calibrated, body axes */
void mpu_accel_body(const mpu_t *imu, const double chip_g[3], double out[3]);

/* "fifo": empty the chip FIFO and (re)start filling it; the filter starts over */
int mpu_fifo_reset(mpu_t *imu);

/* "dma": copy the pool, oldest first; returns the count (<= MPU_POOL_SIZE) */
int mpu_pool(mpu_t *imu, mpu_entry_t out[MPU_POOL_SIZE]);

/* one line each, for printouts / logs */
void mpu_describe_filter(mpu_t *imu, char *buf, size_t size);
void mpu_describe_layer(mpu_t *imu, char *buf, size_t size);
void mpu_describe_layer_stats(mpu_t *imu, char *buf, size_t size);

const char *mpu_layer_name(mpu_layer_t layer);

#endif /* MPU9265_H */
