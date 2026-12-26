/*
 * MPU-6500 test tools (no robot needed). C port of MPU9265.py sections 7-8.
 * The loops read at MPU_PULL_HZ = 100 Hz like the policy; HZ = lines printed per second.
 *
 *     mpu9265                           one sample, raw and filtered, then exit
 *     mpu9265 every [HZ]                read() loop: raw (the newest DMA read), not filtered
 *     mpu9265 every_ang_proj [HZ]       read_ang_proj() loop = what the policy gets
 *     mpu9265 every_ang_proj 10 compare         + the newest sample unfiltered under each line
 *     mpu9265 every_ang_proj 10 no_filter       DMA pool, newest read unfiltered
 *     mpu9265 every_ang_proj 10 layer fifo      the chip-FIFO layer (or layer none)
 *     mpu9265 timing [N]                how long getting IMU data takes and how old it is
 *     mpu9265 ping [N]                  only read WHO_AM_I
 * Calibration, once, saved in flash (imu_calib.h); the gyro bias itself is measured at every start:
 *     mpu9265 calib                     show the saved values
 *     mpu9265 accel_cal                 the 6 sides: accel bias and scale; then do level_cal
 *     mpu9265 level_cal [S]             robot still in its level pose: how the IMU sits in the robot
 *     mpu9265 gyro_cal [S]              robot still: the spare gyro bias
 *     mpu9265 gyro_scale_cal [DEG]      turn the robot by DEG (default 360) about one axis: gyro scale
 */
#define _GNU_SOURCE
#include "mpu9265.h"

#include <errno.h>
#include <math.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- 1f. TEST TOOLS ---- */
#define MPU_PULL_HZ         100     /* every / every_ang_proj / timing: reads per second, as the
                                       policy. Fixed: the FIFO layer resets if > FIFO_MAX_BACKLOG samples
                                       pile up between pulls, so printing slowly must not read slowly */
#define MPU_TIMING_PRIORITY 50      /* timing step 1: SCHED_FIFO priority, as the runners; 0 = normal */

static volatile sig_atomic_t quit;

static void on_sigint(int sig)
{
    (void)sig;
    quit = 1;
}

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
    nanosleep(&ts, NULL);       /* Ctrl+C cuts it short: the loops check quit */
}

static void print_sample(const mpu_sample_t *s, double t, bool with_t)
{
    if (with_t)
        printf("t=%8.3f  ", t);
    printf("acc[g] %+6.3f %+6.3f %+6.3f  gyr[dps] %+8.2f %+8.2f %+8.2f  T=%.1fC\n",
           s->accel_g[0], s->accel_g[1], s->accel_g[2],
           s->gyro_dps[0], s->gyro_dps[1], s->gyro_dps[2], s->temp_c);
}

static void print_ang_proj(const char *prefix, const double w[3], const double g[3], double t, bool with_t)
{
    printf("%s", prefix);
    if (with_t)
        printf("t=%8.3f  ", t);
    printf("ang_vel[rad/s] %+7.3f %+7.3f %+7.3f  proj_gravity %+6.3f %+6.3f %+6.3f\n",
           w[0], w[1], w[2], g[0], g[1], g[2]);
}

static int compare_double(const void *x, const void *y)
{
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

/* "min .. mean .. p50 .. p99 .. max ms" of n values (sorts a copy) */
static const char *ms_stats(const double *values, size_t n)
{
    static char text[128];
    if (n == 0)
        return "no values";
    double *v = malloc(n * sizeof *v);
    if (!v)
        return "out of memory";
    memcpy(v, values, n * sizeof *v);
    qsort(v, n, sizeof *v, compare_double);
    double sum = 0;
    for (size_t i = 0; i < n; i++)
        sum += v[i];
    size_t p99 = (size_t)(n * 0.99);
    if (p99 > n - 1)
        p99 = n - 1;
    snprintf(text, sizeof text, "min %.3f  mean %.3f  p50 %.3f  p99 %.3f  max %.3f ms",
             v[0], sum / n, v[n / 2], v[p99], v[n - 1]);
    free(v);
    return text;
}

/* SCHED_FIFO prio (> 0) or normal scheduling (0); false if not allowed / available */
static bool set_priority(int prio)
{
    struct sched_param p;
    memset(&p, 0, sizeof p);
    p.sched_priority = prio;
    return pthread_setschedparam(pthread_self(), prio > 0 ? SCHED_FIFO : SCHED_OTHER, &p) == 0;
}

/* every / every_ang_proj: read at rate_hz until Ctrl+C. print_hz 0 = every sample. */
static int test_loop(mpu_t *imu, double rate_hz, double print_hz, bool ang_proj, bool compare)
{
    const double stats_every_s = 1.0;
    double period = 1.0 / rate_hz;
    long every = print_hz > 0 ? lround(rate_hz / print_hz) : 1;     /* print 1 of every N reads */
    if (every < 1)
        every = 1;
    double start = now_s(), next_tick = start, stats_at = start + stats_every_s;
    long samples = 0, cycles = 0, overruns = 0;
    double worst_s = 0.0;

    while (!quit) {
        double t0 = now_s();
        mpu_sample_t s;
        double w[3], g[3];
        int r = ang_proj ? mpu_read_ang_proj(imu, w, g) : mpu_read(imu, &s);
        if (r < 0) {
            printf("error: %s\n", imu->error);
            return 1;
        }
        worst_s = fmax(worst_s, now_s() - t0);
        cycles++;
        samples++;

        if (samples % every == 0) {
            if (ang_proj) {
                print_ang_proj("", w, g, t0 - start, true);
                if (compare && imu->has_last_raw)
                    print_ang_proj("     raw    ", imu->last_raw[0], imu->last_raw[1], 0, false);
            } else {
                print_sample(&s, t0 - start, true);
            }
        }

        next_tick += period;
        double delay = next_tick - now_s();
        if (delay > 0) {
            sleep_s(delay);
        } else {
            overruns++;
            if (delay < -period)                /* far behind: restart the schedule, don't burst */
                next_tick = now_s();
        }

        double now = now_s();
        if (now >= stats_at) {
            char layer[256] = "";
            if (ang_proj || imu->cfg.layer == MPU_LAYER_DMA)
                mpu_describe_layer_stats(imu, layer, sizeof layer);
            printf("--- %.1f Hz, worst read %.2f ms, %ld overruns%s%s\n",
                   cycles / (now - stats_at + stats_every_s), worst_s * 1000, overruns,
                   layer[0] ? ", " : "", layer);
            cycles = overruns = 0;
            worst_s = 0.0;
            stats_at = now + stats_every_s;
        }
    }
    printf("\n");
    return 0;
}

/* timing: how long getting IMU data takes, and how old the data is.
 * 1. n cycles at rate_hz (like the policy loop), each timing read_raw (the SPI transfer only),
 *    read (+ scaling, rotation) and read_ang_proj (+ bias removal and filter: what the policy calls)
 * 2. 1 s of back-to-back read_raw: the time between changes of the chip's data registers = its
 *    sample interval, so a read gets a sample that is 0 .. 1 interval old
 * 3. summary: delay from a motion to the ang_vel / proj_gravity the policy gets. The chip's
 *    low-pass delay is taken from the register map. */
static int timing(mpu_t *imu, int n, double rate_hz)
{
    bool dma = imu->cfg.layer == MPU_LAYER_DMA, fifo = imu->cfg.layer == MPU_LAYER_FIFO;
    bool rt = MPU_TIMING_PRIORITY > 0 && set_priority(MPU_TIMING_PRIORITY);
    char prio[64];
    if (rt)
        snprintf(prio, sizeof prio, "SCHED_FIFO %d", MPU_TIMING_PRIORITY);
    else
        snprintf(prio, sizeof prio, "normal scheduling (no realtime priority)");
    printf("step 1: %d reads at %g Hz, %s\n", n, rate_hz, prio);

    double *t_raw = calloc((size_t)n, sizeof(double));
    double *t_read = calloc((size_t)n, sizeof(double));
    double *t_proj = calloc((size_t)n, sizeof(double));
    unsigned long *n_proj = calloc((size_t)n, sizeof(unsigned long));
    double *intervals = NULL;
    int rc = 1;
    if (!t_raw || !t_read || !t_proj || !n_proj) {
        printf("error: out of memory\n");
        goto done;
    }

    long overruns = 0;
    if (fifo && mpu_fifo_reset(imu) < 0) {     /* start step 1 with an empty FIFO */
        printf("error: %s\n", imu->error);
        goto done;
    }
    double period = 1.0 / rate_hz, next_tick = now_s();
    int done_n = 0;
    for (int i = 0; i < n && !quit; i++) {
        int16_t raw[7];
        mpu_sample_t s;
        double w[3], g[3];
        double t0 = now_s();
        int r = mpu_read_raw(imu, raw);
        double t1 = now_s();
        if (r == 0)
            r = mpu_read(imu, &s);
        double t2 = now_s();
        if (r == 0)
            r = mpu_read_ang_proj(imu, w, g);
        double t3 = now_s();
        if (r < 0) {
            printf("error: %s\n", imu->error);
            goto done;
        }
        t_raw[i] = (t1 - t0) * 1000;
        t_read[i] = (t2 - t1) * 1000;
        t_proj[i] = (t3 - t2) * 1000;
        n_proj[i] = imu->fifo_last_n;
        done_n++;
        next_tick += period;
        double delay = next_tick - now_s();
        if (delay > 0)
            sleep_s(delay);
        else
            overruns++;
    }
    if (rt)
        set_priority(0);                        /* step 2 spins for 1 s: don't starve the rest of the board */
    if (done_n == 0)
        goto done;

    printf("  read_raw       (%-12s)          %s\n", dma ? "pool, no SPI" : "SPI only", ms_stats(t_raw, done_n));
    printf("  read           (+ scale, rotate)     %s\n", ms_stats(t_read, done_n));
    printf("  read_ang_proj  (%-20s) %s\n", dma ? "newest pool result" : "+ filter, = policy",
           ms_stats(t_proj, done_n));
    if ((fifo || dma) && done_n > 1) {
        unsigned long lo = n_proj[1], hi = n_proj[1], sum = 0;
        for (int i = 1; i < done_n; i++) {
            lo = n_proj[i] < lo ? n_proj[i] : lo;
            hi = n_proj[i] > hi ? n_proj[i] : hi;
            sum += n_proj[i];
        }
        char stats[256];
        mpu_describe_layer_stats(imu, stats, sizeof stats);
        printf("  %s: %lu-%lu new samples per call (mean %.2f)\n", dma ? "DMA layer" : "FIFO layer",
               lo, hi, (double)sum / (done_n - 1));
        printf("  %s\n", stats);
    }
    if (overruns)
        printf("  %ld of %d cycles overran the %.1f ms period\n", overruns, done_n, period * 1000);
    if (quit)
        goto done;

    printf("step 2: 1 s of back-to-back read_raw(), normal scheduling%s\n",
           dma ? " (the pool: how often the thread adds a read)" : "");
    int16_t prev[7], cur[7];
    if (mpu_read_raw(imu, prev) < 0) {
        printf("error: %s\n", imu->error);
        goto done;
    }
    size_t n_int = 0, cap = 1024;
    intervals = malloc(cap * sizeof *intervals);
    if (!intervals) {
        printf("error: out of memory\n");
        goto done;
    }
    bool changed = false;
    double changed_at = 0;
    long reads = 0;
    double end = now_s() + 1.0;
    for (;;) {
        double t = now_s();
        if (t >= end)
            break;
        if (mpu_read_raw(imu, cur) < 0) {
            printf("error: %s\n", imu->error);
            goto done;
        }
        reads++;
        if (memcmp(cur, prev, sizeof cur) != 0) {
            if (changed) {
                if (n_int == cap) {
                    double *bigger = realloc(intervals, 2 * cap * sizeof *intervals);
                    if (!bigger)
                        break;
                    intervals = bigger;
                    cap *= 2;
                }
                intervals[n_int++] = (t - changed_at) * 1000;
            }
            changed = true;
            changed_at = t;
            memcpy(prev, cur, sizeof cur);
        }
    }
    printf("  %ld reads (%.3f ms each), data changed %zu times\n", reads, 1000.0 / reads, n_int + 1);
    if (n_int == 0) {
        printf("  the data never changed: the chip is not sampling (check SAMPLE_DIV / power)\n");
        rc = 0;
        goto done;
    }
    double *sorted = malloc(n_int * sizeof *sorted);
    if (!sorted)
        goto done;
    memcpy(sorted, intervals, n_int * sizeof *sorted);
    qsort(sorted, n_int, sizeof *sorted, compare_double);
    double interval_ms = sorted[n_int / 2];
    free(sorted);
    printf("  sample interval  %s\n", ms_stats(intervals, n_int));

    double gyro_bw = 0, gyro_ms = 0, accel_bw = 0, accel_ms = 0;
    mpu_gyro_dlpf_delay(MPU_DLPF_CFG, &gyro_bw, &gyro_ms);
    mpu_accel_dlpf_delay(MPU_A_DLPF_CFG, &accel_bw, &accel_ms);
    double age_ms = interval_ms / 2;            /* mean age of the sample a read gets */
    if (dma)                                    /* + the chip sample's age when the thread read it */
        age_ms += imu->fifo_dt * 1000 / 2;
    double read_ms = 0;
    for (int i = 0; i < done_n; i++)
        read_ms += t_proj[i];
    read_ms /= done_n;
    bool lpf_on = imu->use_filter && MPU_GYRO_LPF_HZ > 0;
    double lpf_ms = lpf_on ? 1000.0 / (2 * M_PI * MPU_GYRO_LPF_HZ) : 0.0;
    char lpf_text[24];
    if (lpf_on)
        snprintf(lpf_text, sizeof lpf_text, "%g Hz", MPU_GYRO_LPF_HZ);
    else
        snprintf(lpf_text, sizeof lpf_text, "off");

    printf("summary: delay from a motion to the value the policy gets (mean)\n");
    printf("  ang_vel       chip gyro low-pass %.1f (%g Hz) + sample age %.2f + read %.2f"
           " + software low-pass %.1f (%s) = %.1f ms\n",
           gyro_ms, gyro_bw, age_ms, read_ms, lpf_ms, lpf_text, gyro_ms + age_ms + read_ms + lpf_ms);
    printf("  proj_gravity  chip gyro low-pass %.1f + sample age %.2f + read %.2f = %.1f ms\n",
           gyro_ms, age_ms, read_ms, gyro_ms + age_ms + read_ms);
    printf("                (fast tilt comes from the unfiltered gyro; the accel (low-pass %.1f ms, %g Hz)\n",
           accel_ms, accel_bw);
    printf("                only corrects drift, over GRAVITY_TAU_S = %.2f s)\n", MPU_GRAVITY_TAU_S);
    rc = 0;

done:
    free(t_raw);
    free(t_read);
    free(t_proj);
    free(n_proj);
    free(intervals);
    return rc;
}

/* ---- calibration: measured once, kept in flash (imu_calib.h). The IMU is opened with layer none. ---- */

/* wait for Enter; false on Ctrl+C or end of input */
static bool wait_enter(void)
{
    char line[64];
    fflush(stdout);
    return !quit && fgets(line, sizeof line, stdin) && !quit;
}

static void print_still(const mpu_still_t *s)
{
    printf("  gyro %+.4f %+.4f %+.4f dps, accel %+.5f %+.5f %+.5f g (chip axes), %.1f C\n"
           "  drift %.3f dps, tilt %.3f dps (limit %.2f), noise %.2f dps (limit %.2f)\n",
           s->gyro_dps[0], s->gyro_dps[1], s->gyro_dps[2], s->accel_g[0], s->accel_g[1], s->accel_g[2], s->temp_c,
           s->drift_dps, s->tilt_dps, MPU_STILL_DPS, s->noise_dps, MPU_STILL_NOISE_DPS);
}

/* the means over `seconds` with the robot still; false: it moved or an error (printed) */
static bool still(mpu_t *imu, double seconds, mpu_still_t *out)
{
    int r = mpu_wait_still(imu, seconds, seconds + 10, out);
    if (r < 0)
        printf("error: %s\n", imu->error);
    else
        print_still(out);
    if (r == 0)
        printf("the robot moved: nothing saved, measure again\n");
    return r > 0;
}

static int save(const imu_calib_t *cal)
{
    char err[192];
    if (imu_calib_save(cal, imu_calib_path(), err, sizeof err) < 0) {
        printf("NOT saved: %s\n", err);
        return 1;
    }
    printf("saved in flash: %s\n", imu_calib_path());
    return 0;
}

/* the robot in its level pose -> level_gravity */
static int level_cal(mpu_t *imu, imu_calib_t *cal, double seconds)
{
    printf("level cal: keep the robot still in its level pose, %.1f s ...\n", seconds);
    mpu_still_t s;
    double body[3];
    if (!still(imu, seconds, &s))
        return 1;
    mpu_accel_body(imu, s.accel_g, body);       /* imu was made with no level correction */
    double norm = mpu_gravity_from_accel(body, cal->level_gravity), R[3][3];
    char err[192];
    if (mpu_level_rotation(cal->level_gravity, R, err, sizeof err) < 0) {
        printf("NOT saved: %s\n", err);
        return 1;
    }
    printf("level gravity %+.5f %+.5f %+.5f, |a| %.4f g, IMU tilted %.2f deg in the robot\n", cal->level_gravity[0],
           cal->level_gravity[1], cal->level_gravity[2], norm, acos(fmin(1, -cal->level_gravity[2])) * 180 / M_PI);
    if (fabs(norm - 1) > 0.02)
        printf("note: |a| is more than 0.02 g from 1: accel_cal would help\n");
    return save(cal);
}

/* the robot still -> the spare gyro bias */
static int gyro_cal(mpu_t *imu, imu_calib_t *cal, double seconds)
{
    printf("spare gyro bias (each start measures its own): keep the robot still, %.1f s ...\n", seconds);
    mpu_still_t s;
    if (!still(imu, seconds, &s))
        return 1;
    memcpy(cal->gyro_bias_dps, s.gyro_dps, sizeof cal->gyro_bias_dps);
    return save(cal);
}

/* each of the 6 sides up, in any order -> accel bias and scale */
static int accel_cal(mpu_t *imu, imu_calib_t *cal)
{
    static const char *const names[6] = {"+x", "-x", "+y", "-y", "+z", "-z"};
    double side[6][3];
    bool have[6] = {false};
    printf("accel cal: lay the robot on each of its 6 sides, in any order; about right is enough, but still.\n"
           "Wheels and legs must not move: torque off, or the robot held by something solid.\n");
    for (int done = 0; done < 6;) {
        printf("side %d of 6: put it down, let go, press Enter ", done + 1);
        if (!wait_enter())
            return printf("\nstopped, nothing saved\n"), 1;
        mpu_still_t s;
        if (!still(imu, 2.0, &s)) {
            if (quit)
                return 1;
            continue;
        }
        int k = 0;
        for (int i = 1; i < 3; i++)
            if (fabs(s.accel_g[i]) > fabs(s.accel_g[k]))
                k = i;
        int n = 2 * k + (s.accel_g[k] < 0);
        if (fabs(s.accel_g[k]) < 0.85) {
            printf("  it leans too far between two sides: put it flatter\n");
            continue;
        }
        if (have[n]) {
            printf("  side %s was already measured: turn the robot to another side\n", names[n]);
            continue;
        }
        memcpy(side[n], s.accel_g, sizeof side[n]);
        have[n] = true;
        done++;
        printf("  side %s ok\n", names[n]);
    }
    char err[192];
    if (imu_calib_six_sides(side, cal->accel_bias_g, cal->accel_scale, err, sizeof err) < 0) {
        printf("NOT saved: %s\n", err);
        return 1;
    }
    printf("accel bias %+.5f %+.5f %+.5f g, scale %.5f %.5f %.5f\n", cal->accel_bias_g[0], cal->accel_bias_g[1],
           cal->accel_bias_g[2], cal->accel_scale[0], cal->accel_scale[1], cal->accel_scale[2]);
    int r = save(cal);
    if (r == 0)
        printf("NOW RUN level_cal: the old level values were measured without this correction\n");
    return r;
}

/* the robot turned by a known angle about one chip axis -> that axis' gyro scale */
static int gyro_scale_cal(mpu_t *imu, imu_calib_t *cal, double degrees)
{
    if (!imu->bias_measured) {
        printf("the robot moved at the start: nothing saved, measure again\n");
        return 1;
    }
    printf("gyro scale cal: press Enter, turn the robot exactly %g deg about ONE axis (one direction, within 30 s),\n"
           "hold it still, press Enter again. Press Enter to begin ", degrees);
    if (!wait_enter())
        return 1;
    printf("turn now ... Enter when done ");
    fflush(stdout);
    double angle[3] = {0}, last[3] = {0}, t0 = now_s(), prev = t0;
    struct pollfd in = {.fd = 0, .events = POLLIN};
    while (!quit && poll(&in, 1, 0) == 0) {
        int16_t raw[7];
        if (mpu_read_raw(imu, raw) < 0) {
            printf("error: %s\n", imu->error);
            return 1;
        }
        double t = now_s();
        for (int i = 0; i < 3; i++) {
            if (raw[4 + i] > 32000 || raw[4 + i] < -32000)
                return printf("\ntoo fast for the gyro: turn more slowly\n"), 1;
            double w = raw[4 + i] * imu->gyro_scale - imu->gyro_bias_dps[i];
            angle[i] += (w + last[i]) / 2 * (t - prev);
            last[i] = w;
        }
        prev = t;
        sleep_s(0.001);
    }
    if (!wait_enter())
        return 1;
    int k = 0;
    for (int i = 1; i < 3; i++)
        if (fabs(angle[i]) > fabs(angle[k]))
            k = i;
    printf("measured %+.2f %+.2f %+.2f deg (chip axes) in %.1f s\n", angle[0], angle[1], angle[2], prev - t0);
    for (int i = 0; i < 3; i++)
        if (i != k && fabs(angle[i]) > 0.1 * fabs(angle[k]))
            return printf("it turned about more than one axis: nothing saved\n"), 1;
    double scale = fabs(angle[k]) > 1 ? degrees / fabs(angle[k]) : 0;
    printf("gyro scale of chip axis %c: %.5f\n", "xyz"[k], scale);
    cal->gyro_scale[k] = scale;
    return save(cal);
}

static int show_calib(const imu_calib_t *c, bool from_file)
{
    printf("%s%s\n", imu_calib_path(), from_file ? "" : ": no such file, these are the defaults");
    printf("accel bias    %+.5f %+.5f %+.5f g\naccel scale   %.5f %.5f %.5f\ngyro scale    %.5f %.5f %.5f\n"
           "level gravity %+.5f %+.5f %+.5f\nspare gyro bias %+.4f %+.4f %+.4f dps (each start measures its own)\n",
           c->accel_bias_g[0], c->accel_bias_g[1], c->accel_bias_g[2], c->accel_scale[0], c->accel_scale[1],
           c->accel_scale[2], c->gyro_scale[0], c->gyro_scale[1], c->gyro_scale[2], c->level_gravity[0],
           c->level_gravity[1], c->level_gravity[2], c->gyro_bias_dps[0], c->gyro_bias_dps[1], c->gyro_bias_dps[2]);
    return 0;
}

/* ping: read WHO_AM_I n times (only the SPI is opened, the chip is not set up) */
static int ping_test(mpu_t *imu, int n)
{
    if (spi_open(&imu->spi) < 0) {
        printf("error: %s: %s\n", imu->spi.device, strerror(errno));
        return 1;
    }
    for (int i = 0; i < n && !quit; i++) {
        int who = mpu_ping(imu);
        if (who < 0) {
            printf("error: %s\n", imu->error);
            spi_close(&imu->spi);
            return 1;
        }
        const char *name = mpu_chip_name((uint8_t)who);
        printf("ping %d: WHO_AM_I=0x%02x  %s\n", i + 1, who, name ? name : "no answer / unknown");
        sleep_s(0.1);
    }
    spi_close(&imu->spi);
    return 0;
}

/* ============================== command line ============================== */

static void usage(FILE *f)
{
    fprintf(f,
        "usage: mpu9265 [every [HZ] | every_ang_proj [HZ] | timing [N] | ping [N] |\n"
        "                calib | accel_cal | level_cal [S] | gyro_cal [S] | gyro_scale_cal [DEG]]\n"
        "               [compare] [no_filter] [layer dma|fifo|none] [accel_range G] [gyro_range DPS]\n"
        "               [spi DEV] [spi_hz HZ] [mode 0..3]          (mpu9265 help: the list)\n");
}

static void help(void)
{
    usage(stdout);
    printf("\nRead the MPU-6500 over SPI and print it. Options are plain words, each followed by its value.\n"
        "With none: one sample, raw and filtered.\n\n"
        "  every [HZ]            test loop until Ctrl+C: read() %d times per second (raw accel/gyro: the\n"
        "                        newest read of the DMA layer, or one register read), print HZ lines per\n"
        "                        second (no HZ: every read)\n"
        "  every_ang_proj [HZ]   test loop until Ctrl+C: read_ang_proj() %d times per second (filtered =\n"
        "                        what the policy gets), print angular velocity (rad/s) + projected gravity\n"
        "                        HZ lines per second (no HZ: every read)\n"
        "  compare               with every_ang_proj: print each filtered line and the same sample raw\n"
        "  no_filter             read_ang_proj without the software filter (raw, no gyro bias removal)\n"
        "  layer L               how read_ang_proj gets its samples: dma, fifo, none (default %s)\n"
        "  timing [N]            measure how long getting IMU data takes: N reads (default 1000) at %d Hz,\n"
        "                        then the chip's sample interval, then exit\n"
        "  calib                 show the calibration saved in flash\n"
        "  accel_cal             the robot on each of its 6 sides: save accel bias and scale; then do level_cal\n"
        "  level_cal [S]         robot still in its level pose, S s (default 5): save how the IMU sits in it\n"
        "  gyro_cal [S]          robot still, S s (default 5): save the spare gyro bias. Every start measures its\n"
        "                        own bias; the spare is used when the robot moves during the start\n"
        "  gyro_scale_cal [DEG]  turn the robot by DEG (default 360) about one axis: save that gyro scale\n"
        "  ping [N]              only read WHO_AM_I N times (default 5) and exit\n"
        "  accel_range G         2, 4, 8, 16 g (default %d)\n"
        "  gyro_range DPS        250, 500, 1000, 2000 deg/s (default %d)\n"
        "  spi DEV               spidev device (default %s)\n"
        "  spi_hz HZ             SPI clock for config writes (default %d)\n"
        "  mode M                SPI mode (default %d)\n"
        "  help                  this list\n",
        MPU_PULL_HZ, MPU_PULL_HZ, mpu_layer_name(MPU_LAYER), MPU_PULL_HZ,
        MPU_ACCEL_RANGE_G, MPU_GYRO_RANGE_DPS, MPU_DEFAULT_SPI, MPU_SPI_HZ, MPU_SPI_MODE);
}

static int arg_error(const char *fmt, const char *a, const char *b)
{
    usage(stderr);
    fprintf(stderr, "mpu9265: error: ");
    fprintf(stderr, fmt, a, b);
    fprintf(stderr, "\n");
    return 2;
}

static bool parse_double(const char *s, double *out)
{
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (end == s || *end || errno == ERANGE)
        return false;
    *out = v;
    return true;
}

static bool parse_int(const char *s, long *out)
{
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (end == s || *end || errno == ERANGE)
        return false;
    *out = v;
    return true;
}

/* a token that is a number: the optional value of every, timing, ... */
static bool is_number(const char *tok)
{
    double v;
    return tok && parse_double(tok, &v);
}

typedef struct {
    const char *spi;
    long hz, mode, accel_range, gyro_range;
    double every, every_ang_proj;           /* < 0: not given */
    bool no_filter, compare;
    mpu_layer_t layer;
    double level_cal, gyro_cal, gyro_scale_cal;     /* < 0: not given */
    bool accel_cal, calib;
    long ping, timing;                      /* < 0: not given */
} args_t;

int main(int argc, char **argv)
{
    args_t a = {MPU_DEFAULT_SPI, MPU_SPI_HZ, MPU_SPI_MODE, MPU_ACCEL_RANGE_G, MPU_GYRO_RANGE_DPS,
                -1, -1, false, false, MPU_LAYER, -1, -1, -1, false, false, -1, -1};

    for (int i = 1; i < argc; i++) {
        const char *name = argv[i], *value = NULL;
        const char *next = i + 1 < argc ? argv[i + 1] : NULL;
        /* the value of an option that needs one / may have one (a number) */
#define NEED_VALUE() do { if (!next) return arg_error("%s needs a value%s", name, ""); value = argv[++i]; } while (0)
#define MAY_VALUE()  do { if (is_number(next)) value = argv[++i]; } while (0)

        if (!strcmp(name, "help")) {
            help();
            return 0;
        } else if (!strcmp(name, "spi")) {
            NEED_VALUE();
            a.spi = value;
        } else if (!strcmp(name, "spi_hz") || !strcmp(name, "mode") ||
                   !strcmp(name, "accel_range") || !strcmp(name, "gyro_range")) {
            NEED_VALUE();
            long v;
            if (!parse_int(value, &v))
                return arg_error("%s: not a whole number: '%s'", name, value);
            if (!strcmp(name, "spi_hz"))
                a.hz = v;
            else if (!strcmp(name, "mode"))
                a.mode = v;
            else if (!strcmp(name, "accel_range"))
                a.accel_range = v;
            else
                a.gyro_range = v;
        } else if (!strcmp(name, "every") || !strcmp(name, "every_ang_proj") ||
                   !strcmp(name, "level_cal") || !strcmp(name, "gyro_cal") ||
                   !strcmp(name, "gyro_scale_cal")) {
            MAY_VALUE();
            double v = !strcmp(name, "every") || !strcmp(name, "every_ang_proj") ? MPU_PULL_HZ
                     : !strcmp(name, "gyro_scale_cal") ? 360.0 : 5.0;
            if (value)
                parse_double(value, &v);
            if (!strcmp(name, "every"))
                a.every = v;
            else if (!strcmp(name, "every_ang_proj"))
                a.every_ang_proj = v;
            else if (!strcmp(name, "level_cal"))
                a.level_cal = v;
            else if (!strcmp(name, "gyro_cal"))
                a.gyro_cal = v;
            else
                a.gyro_scale_cal = v;
        } else if (!strcmp(name, "ping") || !strcmp(name, "timing")) {
            MAY_VALUE();
            long v = !strcmp(name, "ping") ? 5 : 1000;
            if (value && !parse_int(value, &v))
                return arg_error("%s: not a whole number: '%s'", name, value);
            if (!strcmp(name, "ping"))
                a.ping = v;
            else
                a.timing = v;
        } else if (!strcmp(name, "accel_cal")) {
            a.accel_cal = true;
        } else if (!strcmp(name, "calib")) {
            a.calib = true;
        } else if (!strcmp(name, "no_filter")) {
            a.no_filter = true;
        } else if (!strcmp(name, "compare")) {
            a.compare = true;
        } else if (!strcmp(name, "layer")) {
            NEED_VALUE();
            if (!strcmp(value, "dma"))
                a.layer = MPU_LAYER_DMA;
            else if (!strcmp(value, "fifo"))
                a.layer = MPU_LAYER_FIFO;
            else if (!strcmp(value, "none"))
                a.layer = MPU_LAYER_NONE;
            else
                return arg_error("layer must be dma, fifo or none, not '%s'%s", value, "");
        } else {
            return arg_error("unknown option '%s'%s", name, "");
        }
#undef NEED_VALUE
#undef MAY_VALUE
    }
    if (a.mode < 0 || a.mode > 3)
        return arg_error("mode must be 0, 1, 2 or 3%s%s", "", "");
    if (a.hz <= 0 || a.hz > 100000000)
        return arg_error("spi_hz must be 1..100000000%s%s", "", "");
    if (a.every > 0 && a.every_ang_proj > 0)
        return arg_error("use every or every_ang_proj, not both%s%s", "", "");
    if ((a.every != -1 && a.every <= 0) || (a.every_ang_proj != -1 && a.every_ang_proj <= 0))
        return arg_error("HZ must be > 0%s%s", "", "");
    if ((a.level_cal != -1 && !(a.level_cal >= 1 && a.level_cal <= 60)) ||
        (a.gyro_cal != -1 && !(a.gyro_cal >= 1 && a.gyro_cal <= 60)))
        return arg_error("S must be 1..60%s%s", "", "");
    if (a.gyro_scale_cal != -1 && !(a.gyro_scale_cal >= 90 && a.gyro_scale_cal <= 3600))
        return arg_error("DEG must be 90..3600%s%s", "", "");

    setvbuf(stdout, NULL, _IOLBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;                  /* no SA_RESTART: a sleep ends at once */
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);

    bool cal = a.level_cal > 0 || a.gyro_cal > 0 || a.gyro_scale_cal > 0 || a.accel_cal;
    mpu_config_t cfg;
    mpu_default_config(&cfg);
    cfg.spi = a.spi;
    cfg.accel_g = (int)a.accel_range;
    cfg.gyro_dps = (int)a.gyro_range;
    cfg.speed_hz = (uint32_t)a.hz;
    cfg.mode = (uint8_t)a.mode;
    cfg.filter = !a.no_filter;
    char calib_error[192];
    int loaded = mpu_load_calib(&cfg, calib_error, sizeof calib_error);
    if (loaded < 0) {
        fprintf(stderr, "calibration file %s\n", calib_error);
        if (!cal && a.ping < 0) {
            fprintf(stderr, "calibrate again (accel_cal if you use it, level_cal, gyro_cal); each writes a new file\n");
            return 1;
        }
        if (cal)
            fprintf(stderr, "the other values start from the defaults\n");
    }
    if (a.calib)
        return show_calib(&cfg.cal, loaded > 0);
    if (a.level_cal > 0)
        cfg.has_level = false;
    if (cal && a.gyro_scale_cal < 0)            /* these measure by themselves */
        cfg.start_still_s = 0;
    cfg.layer = cal ? MPU_LAYER_NONE : a.layer;
    cfg.quit = &quit;
    cfg.stats = true;                           /* the test tools measure; the runners do not */

    mpu_t imu;
    if (mpu_init(&imu, &cfg) < 0) {
        fprintf(stderr, "error: %s\n", imu.error);
        return 2;
    }
    if (a.ping > 0)
        return ping_test(&imu, (int)a.ping);

    if (cfg.start_still_s > 0)
        printf("measuring the gyro bias: keep the robot still ...\n");
    if (mpu_open(&imu) < 0) {
        fprintf(stderr, "error: %s\n", imu.error);
        return 1;
    }
    if (cal) {
        imu_calib_t new_cal = cfg.cal;
        int r = a.accel_cal ? accel_cal(&imu, &new_cal)
                : a.level_cal > 0 ? level_cal(&imu, &new_cal, a.level_cal)
                : a.gyro_cal > 0 ? gyro_cal(&imu, &new_cal, a.gyro_cal)
                                 : gyro_scale_cal(&imu, &new_cal, a.gyro_scale_cal);
        mpu_close(&imu);
        return r;
    }
    int (*m)[3] = cfg.to_body;
    printf("%s on %s, CS = SPI controller (mode %d, %u Hz), accel +-%d g, gyro +-%d dps, "
           "body axes IMU_TO_BODY ((%d, %d, %d), (%d, %d, %d), (%d, %d, %d))\n",
           imu.chip, imu.spi.device, imu.spi.mode, imu.spi.speed_hz, cfg.accel_g, cfg.gyro_dps,
           m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]);
    char text[640];
    mpu_describe_filter(&imu, text, sizeof text);
    printf("filter: %s\n", text);

    int rc = 0;
    if (a.timing > 0) {
        rc = timing(&imu, (int)a.timing, MPU_PULL_HZ);
    } else if (!(a.every > 0 || a.every_ang_proj > 0)) {
        mpu_sample_t s;
        double w[3], g[3];
        if (mpu_read(&imu, &s) < 0 || mpu_read_ang_proj(&imu, w, g) < 0) {
            printf("error: %s\n", imu.error);
            rc = 1;
        } else {
            print_sample(&s, 0, false);
            print_ang_proj("", w, g, 0, false);
        }
    } else {
        char layer[256];
        mpu_describe_layer(&imu, layer, sizeof layer);
        if (a.every_ang_proj > 0)
            printf("test loop: read_ang_proj() %d Hz (%s), %g lines/s; Ctrl+C to stop\n",
                   MPU_PULL_HZ, layer, fmin(a.every_ang_proj, MPU_PULL_HZ));
        else
            printf("test loop: read() %d Hz (raw, %s), %g lines/s; Ctrl+C to stop\n", MPU_PULL_HZ,
                   cfg.layer == MPU_LAYER_DMA ? "newest read of the DMA layer" : "one register read per call",
                   fmin(a.every, MPU_PULL_HZ));
        if (a.every_ang_proj > 0)
            rc = test_loop(&imu, MPU_PULL_HZ, a.every_ang_proj, true, a.compare);
        else
            rc = test_loop(&imu, MPU_PULL_HZ, a.every, false, false);
    }
    mpu_close(&imu);
    return rc;
}
