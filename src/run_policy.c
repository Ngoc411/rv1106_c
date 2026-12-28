#include "cpu_bench.h"
#include "policy_json.h"
#include "policy_log.h"
#include "policy_cpu.h"
#include "policy_npu.h"
#include "policy_rknn.h"
#include "run_policy.h"

#include "config/runner.h"
#include "gamepad.h"
#include "mpu9265.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <getopt.h>
#include <sched.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef TIOCSERGETLSR
#define TIOCSERGETLSR 0x5459
#endif
#ifndef TIOCSER_TEMT
#define TIOCSER_TEMT 1
#endif

typedef enum { RUN, MODELS, TERMS, CHECK, MODEL_TEST, LOOP_TEST, IMU_TEST } run_mode_t;

typedef struct {
    const char *program, *model, *device, *library, *root, *log_dir;
    bool auto_init, lock_eeprom, log, hold, wheels_only, udp;
    policy_log_input_t log_input;
    run_mode_t mode;
    size_t steps;
    double bench_seconds;
    double height_mm;           /* --height-mm: the first height target (0 = the model's neutral) */
    double max_speed;           /* --max-speed: |vx| command limit in m/s (0 = config/limits.h) */
    int expert;                 /* --expert: policy_npu_expert_t (type npu_multi); -1 = not given */
} options_t;

typedef struct {
    const policy_config_t *cfg;
    /* one of cpu, npu, rknn and lqr is open: policy.type of policy.json */
    policy_cpu_t *cpu;
    policy_cpu_t *alt;            /* policy.alternate (recovery20), chosen or not on the first tick */
    policy_selector_t *selector;
    int expert;                   /* -1 undecided, 0 base (policy.path), 1 alternate */
    double forecast[6], score;
    float *float_input;           /* [n_obs], cpu and npu */
    policy_npu_t *npu;
    policy_rknn_t *rknn;
    int16_t *raw_input;
    double input_scale, output_scale;
    int32_t input_zero, output_zero;
    const int16_t *raw_output;
    policy_lqr_t *lqr;
    policy_obs_t obs;
    policy_stack_t stack;
    double *frame;
    double action[ESP_ACTION_COUNT], smoothed[ESP_ACTION_COUNT];
    int16_t motor[ESP_ACTION_COUNT];
    size_t saturated;
    char error[POLICY_ERROR_SIZE], description[384];
} runner_t;

static volatile sig_atomic_t stopped;

static policy_command_hook_t command_hook;
static void *command_hook_user;

void run_policy_set_command_hook(policy_command_hook_t hook, void *user)
{
    command_hook = hook;
    command_hook_user = user;
}

static const char *default_model = MODEL_MLP_RKNN;

void run_policy_set_default_model(const char *folder)
{
    default_model = folder;
}

static speed_limits_t default_limits = DRIVE_LIMITS;

void run_policy_set_limits(const speed_limits_t *limits)
{
    default_limits = *limits;
}

static void stop(int signal)
{
    (void)signal;
    stopped = 1;
}

static double clock_seconds(clockid_t clock)
{
    struct timespec now;
    if (clock_gettime(clock, &now) != 0)
        return NAN;
    return now.tv_sec + now.tv_nsec * 1e-9;
}

static double monotonic(void)
{
    return clock_seconds(CLOCK_MONOTONIC);
}

static void report_cpu(double cpu, double elapsed)
{
    if (isfinite(cpu) && elapsed > 0)
        printf("process CPU incl. IMU thread: %.3f s over %.3f s wall (%.1f%% of one core)\n",
               cpu, elapsed, 100 * cpu / elapsed);
    else
        puts("process CPU time unavailable");
}

static void sleep_until(double when, double now)
{
    while (!stopped && when > now) {
        double delay = fmin(when - now, 1);
        struct timespec wait = {(time_t)delay, (long)((delay - (time_t)delay) * 1e9)};
        int result = nanosleep(&wait, NULL);
        if (result != 0 && errno != EINTR)
            return;
        if (result == 0 && delay < 1)
            return;
        now = monotonic();
    }
}

static void scheduling(void)
{
    struct sched_param param = {.sched_priority = 50};
    /* The static musl sched_setscheduler entry point returns ENOSYS on the board. */
    int error = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
    if (!error)
        puts("scheduling: SCHED_FIFO 50");
    else
        printf("scheduling: normal (%s)\n", strerror(error));
}

static void runner_close(runner_t *r)
{
    policy_npu_close(r->npu);
    policy_cpu_close(r->cpu);
    policy_cpu_close(r->alt);
    policy_selector_close(r->selector);
    policy_rknn_close(r->rknn);
    free(r->float_input);
    policy_lqr_close(r->lqr);
    policy_stack_free(&r->stack);
    free(r->frame);
}

static int runner_open(runner_t *r, const policy_config_t *cfg, const char *lib)
{
    *r = (runner_t){.cfg = cfg};
    r->frame = malloc(cfg->n_values * sizeof(*r->frame));
    if (!r->frame) {
        snprintf(r->error, sizeof(r->error), "cannot allocate observation frame");
        return -1;
    }
    if (cfg->lqr) {
        r->lqr = policy_lqr_open(cfg, r->error);
        snprintf(r->description, sizeof(r->description), "LQR controller (%zu raw values -> %zu actions)",
                 cfg->n_frame, cfg->n_actions);
        return r->lqr ? 0 : -1;
    }

    if (cfg->rknn) {
        r->rknn = policy_rknn_open(cfg, lib, r->error);
        if (!r->rknn)
            return -1;
        r->raw_input = policy_rknn_input(r->rknn, &r->input_scale, &r->input_zero);
        r->raw_output = policy_rknn_output(r->rknn, &r->output_scale, &r->output_zero);
        policy_rknn_describe(r->rknn, r->description, sizeof(r->description));
    } else if (!(r->float_input = malloc(cfg->n_obs * sizeof(*r->float_input)))) {
        snprintf(r->error, sizeof(r->error), "cannot allocate the model input");
        return -1;
    } else if (cfg->npu) {
        r->npu = policy_npu_open(cfg, lib, r->error);
        if (!r->npu)
            return -1;
        policy_npu_describe(r->npu, r->description, sizeof(r->description));
    } else {
        r->cpu = policy_cpu_open(cfg, r->error);
        if (!r->cpu)
            return -1;
        r->expert = cfg->alt_path[0] ? -1 : 0;
        if (cfg->alt_path[0]) {
            r->alt = policy_cpu_open_file(cfg, cfg->alt_path, r->error);
            if (!r->alt || !(r->selector = policy_selector_open(cfg, r->error)))
                return -1;
        }
        snprintf(r->description, sizeof(r->description), "CPU float32 %s (%zu inputs -> %zu actions)%s",
                 policy_cpu_name(r->cpu), cfg->n_obs, cfg->n_actions,
                 r->alt ? ", base + alternate, selector on the first tick" : "");
    }
    if (policy_stack_init(&r->stack, cfg) != 0) {
        snprintf(r->error, sizeof(r->error), "cannot allocate observation history");
        return -1;
    }
    return 0;
}

typedef struct {
    double prepare, inference, decode, npu[3];
} inference_times_t;

static void cpu_step(runner_t *r, const double *frame, double *output)
{
    if (r->expert >= 0) {
        policy_cpu_run(r->expert ? r->alt : r->cpu, r->float_input, output);
        return;
    }
    /* recovery20: both actors on the first tick, the selector picks one for the rest of the run */
    double alternate[ESP_ACTION_COUNT];
    policy_cpu_run(r->cpu, r->float_input, output);
    policy_cpu_run(r->alt, r->float_input, alternate);
    r->expert = policy_selector_choose(r->selector, frame, output, alternate, r->forecast, &r->score);
    if (r->expert)
        memcpy(output, alternate, r->cfg->n_actions * sizeof(*alternate));
    printf("selector: %s (gravity x %+.3f, score %+.4f, forecasts %.3f %.3f %.3f | %.3f %.3f %.3f)\n",
           r->expert ? "ALTERNATE actor" : "base actor", frame[3], r->score, r->forecast[0], r->forecast[1],
           r->forecast[2], r->forecast[3], r->forecast[4], r->forecast[5]);
}

/* Live runs only need the action. The diagnostics may also time each phase. */
static int runner_step(runner_t *r, const double *frame, double *inference, inference_times_t *times)
{
    double begin = times ? monotonic() : 0;
    if (r->lqr) {
        double start = times ? begin : inference ? monotonic() : 0;
        if (policy_lqr_step(r->lqr, frame, r->action) != 0) {
            snprintf(r->error, sizeof(r->error), "invalid LQR frame or action");
            return -1;
        }
        if (inference)
            *inference = monotonic() - start;
        if (times)
            times->inference = monotonic() - start;
        return 0;
    }
    r->stack.mask_odom = r->obs.mask_history;
    int saturation = r->rknn ? policy_quantize(&r->stack, r->cfg, frame, r->input_scale, r->input_zero, r->raw_input)
                             : policy_stack_float(&r->stack, r->cfg, frame, r->float_input);
    if (saturation < 0) {
        snprintf(r->error, sizeof(r->error), "observation frame contains NaN or infinity");
        return -1;
    }
    r->saturated += (size_t)saturation;
    double start = inference || times ? monotonic() : 0;
    double output[ESP_ACTION_COUNT];        /* of the network, before the clip */
    if (r->rknn) {
        if (policy_rknn_run(r->rknn, r->error, times ? times->npu : NULL) != 0)
            return -1;
    } else if (r->npu) {
        if (policy_npu_run(r->npu, r->float_input, output, r->error, times ? times->npu : NULL) != 0)
            return -1;
    } else {
        cpu_step(r, frame, output);
    }
    double done = inference || times ? monotonic() : 0;
    if (r->rknn)
        policy_dequantize(r->cfg, r->raw_output, r->output_scale, r->output_zero, output, r->action);
    for (size_t i = 0; i < r->cfg->n_actions; ++i) {
        if (!isfinite(output[i])) {
            snprintf(r->error, sizeof(r->error), "the policy returned a non-finite action");
            return -1;
        }
        r->action[i] = policy_clamp(output[i], r->cfg->clip_lo[i], r->cfg->clip_hi[i]);
        r->obs.raw_action[i] = output[i];
    }
    if (inference)
        *inference = done - start;
    if (times) {
        times->prepare = start - begin;
        times->inference = done - start;
        times->decode = monotonic() - done;
    }
    return 0;
}

static void runner_frame(runner_t *r, const int16_t *fb, const double *gyro, const double *gravity,
                         const double *commands)
{
    policy_frame(r->cfg, &r->obs, fb, gyro, gravity, commands, r->action,
                 r->cfg->measured_dt ? monotonic() : 0, r->frame);
}

static void runner_output(runner_t *r, double phases[2])
{
    double start = phases ? monotonic() : 0;
    policy_smooth(r->cfg, r->action, r->smoothed);
    double filtered = phases ? monotonic() : 0;
    policy_motors(r->cfg, r->smoothed, r->motor);
    if (phases) {
        phases[0] = filtered - start;
        phases[1] = monotonic() - filtered;
    }
}

static void settings(const policy_config_t *cfg)
{
    printf("policy %s%s%s\n", cfg->path, cfg->about[0] ? ": " : "", cfg->about);
    char context[32] = "";
    if (cfg->n_context)
        snprintf(context, sizeof(context), " + %zu context", cfg->n_context);
    printf("%s %s\n%.9g Hz, observations %zu x %zu%s = %zu (%s, %s first) -> %zu actions\n",
           cfg->lqr ? "LQR" : cfg->cpu ? "CPU" : cfg->npu ? "NPU" : "RKNN", cfg->model_path,
           cfg->rate, cfg->n_frame, cfg->history, context, cfg->n_obs,
           cfg->frame_major ? "frame-major" : "term-major", cfg->newest_first ? "newest" : "oldest", cfg->n_actions);
    for (size_t i = 0; i < cfg->n_terms; ++i) {
        const obs_term_t *t = cfg->terms + i;
        printf("  [%2zu:%2zu] %s%s%s\n", t->start, t->start + t->width, POLICY_TERMS[t->kind].name,
               t->custom ? " (with select, clip or scale)" : "", t->context ? " (context: once, after the history)" : "");
    }
    if (cfg->layout == POLICY_LAYOUT_KNEE109)
        printf("layout knee109: 4 frames [0:25] (100), their last_knee_filtered (8), input 108 (height) = %s\n",
               cfg->n_context ? "the context value" : "0");
    if (cfg->gate.on)
        printf("odom gate: off until %u ticks with tilt <= %.6g deg and pitch/roll rate < %.6g rad/s, then faded "
               "in over %.6g s; off again at tilt > %.6g deg or rate >= %.6g rad/s\n", cfg->gate.enable_ticks,
               cfg->gate.enable_tilt_deg, cfg->gate.enable_rate, cfg->gate.slew_s, cfg->gate.keep_tilt_deg,
               cfg->gate.keep_rate);
    if (cfg->alt_path[0])
        printf("experts: base %s, alternate %s, selector %s (alternate only at gravity x <= -sin %.6g deg)\n",
               cfg->model_path, cfg->alt_path, cfg->selector_path, cfg->selector_min_pitch_deg);
    if (cfg->layout == POLICY_LAYOUT_COMPACT132)
        puts("layout compact132: 4 full frames [0:25] (100), their last_knee_filtered (8), 2 older frames of "
             "joint_vel + last_wheel_hip_filtered + last_knee_filtered (24); input 93 = 0");
    if (cfg->commands) {
        const speed_limits_t *lim = &cfg->limits;
        const double *vx = cfg->trained_vx, *wz = cfg->trained_wz;
        printf("limits: vx +-%.6g m/s, wz +-%.6g rad/s; ramps vx %.6g m/s^2 speeding up, %.6g slowing, wz %.6g rad/s^2\n",
               lim->vx, lim->wz, lim->accel_vx, lim->decel_vx, lim->accel_wz);
        if (lim->vx > vx[1] || -lim->vx < vx[0])
            printf("WARNING: this model was trained for vx %+.6g..%+.6g m/s only: above that it may fall. "
                   "--max-speed lowers the limit\n", vx[0], vx[1]);
        if (lim->wz > wz[1] || -lim->wz < wz[0])
            printf("WARNING: this model was trained for wz %+.6g..%+.6g rad/s only: above that it may fall\n",
                   wz[0], wz[1]);
    }
    if (cfg->needs & OBS_NEEDS_HEIGHT)
        printf("height command: %.6g..%.6g mm, neutral %.6g, input (h - %.6g) / %.6g, slew %.6g mm/s\n",
               cfg->height.min_mm, cfg->height.max_mm, cfg->height.neutral_mm,
               cfg->height.neutral_mm, cfg->height.scale_mm, cfg->height.rate_mm_s);
    printf("observations: %s normalization, pre-scale %s, %s integration step\n",
           cfg->npu ? "backend" : cfg->mean ? "host" : "no host", cfg->pre_scale ? "on" : "off", cfg->measured_dt ? "measured" : "fixed");
    fputs("actions (in model order):", stdout);
    for (size_t i = 0; i < cfg->n_actions; ++i) {
        printf(" %s=%.6g", ESP_ACTION_NAMES[cfg->joint[i]], cfg->scale[i]);
        if (cfg->scale_neg[i] != cfg->scale[i])
            printf("/%.6g(neg)", cfg->scale_neg[i]);
        if (cfg->clip_lo[i] != -cfg->clip || cfg->clip_hi[i] != cfg->clip)
            printf(" clip[%.6g,%.6g]", cfg->clip_lo[i], cfg->clip_hi[i]);
    }
    printf("; clip %.6g", cfg->clip);
    if (cfg->filter) {
        fputs("; filter alpha", stdout);
        for (size_t i = 0; i < cfg->n_actions; ++i)
            printf(" %.6g", cfg->alpha[i]);
    }
    putchar('\n');
    int16_t pose[ESP_ACTION_COUNT];
    policy_motors(cfg, NULL, pose);
    printf("default pose (ESP32 counts/RPM):");
    for (size_t i = 0; i < ESP_ACTION_COUNT; ++i)
        printf(" %d", pose[i]);
    putchar('\n');
}

static void values(const runner_t *r)
{
    fputs("obs", stdout);
    for (size_t i = 0; i < r->cfg->n_values; ++i)
        printf(" %.6g", r->frame[i]);
    fputs(" -> action", stdout);
    for (size_t i = 0; i < r->cfg->n_actions; ++i)
        printf(" %.6g", r->action[i]);
    fputs(" -> smoothed", stdout);
    for (size_t i = 0; i < r->cfg->n_actions; ++i)
        printf(" %.6g", r->smoothed[i]);
    fputs(" -> ESP", stdout);
    for (size_t i = 0; i < ESP_ACTION_COUNT; ++i)
        printf(" %d", r->motor[i]);
    putchar('\n');
}

static int compare_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void timing_units(const char *label, double *sample, size_t n, double scale, const char *unit)
{
    if (!n) {
        printf("  %-14s no samples\n", label);
        return;
    }
    double sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += sample[i];
    qsort(sample, n, sizeof(*sample), compare_double);
    printf("  %-27s min %.3f mean %.3f p50 %.3f p99 %.3f max %.3f %s\n", label,
           sample[0] * scale, sum * scale / n, sample[n / 2] * scale, sample[(99 * n + 99) / 100 - 1] * scale,
           sample[n - 1] * scale, unit);
}

static void timing(const char *label, double *sample, size_t n)
{
    timing_units(label, sample, n, 1e3, "ms");
}

static int read_replay(runner_t *r, const char *path, const char *name)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return -1;
    }
    size_t width = r->cfg->n_frame, count = 0, exact = 0, rpm_bad = 0, hip_bad = 0, read_count;
    float row[36];                    /* 24 or 26 observation columns, then 10 reference columns */
    double frame[26], worst = 0;
    policy_lqr_reset(r->lqr);
    size_t bytes = (width + 10) * sizeof(*row);
    while ((read_count = fread(row, 1, bytes, f)) == bytes && !stopped) {
        for (size_t i = 0; i < width; ++i)
            frame[i] = row[i];
        if (runner_step(r, frame, NULL, NULL) != 0)
            break;
        double error = 0;
        for (size_t i = 0; i < 4; ++i)
            error = fmax(error, fabs(r->action[i] - row[width + i]));
        worst = fmax(worst, error);
        exact += error == 0;
        policy_motors(r->cfg, r->action, r->motor);
        rpm_bad += r->motor[4] != nearbyint(row[width + 8]) || -r->motor[5] != nearbyint(row[width + 9]);
        double half = .5 / POLICY_COUNTS_PER_RAD + 1e-6;
        hip_bad += fabs(-r->motor[0] / POLICY_COUNTS_PER_RAD - row[width + 4]) > half ||
                   fabs(r->motor[1] / POLICY_COUNTS_PER_RAD - row[width + 5]) > half;
        ++count;
    }
    bool pass = count && !read_count && !ferror(f) && !stopped && worst <= 2e-6 && !rpm_bad && !hip_bad;
    fclose(f);
    printf("replay %s: %zu steps, action max error %.3g (%zu exact), wheel RPM differs %zu, hip target off %zu  %s\n",
           name, count, worst, exact, rpm_bad, hip_bad, pass ? "PASS" : "FAIL");
    return pass ? 0 : -1;
}

static int lqr_replays(runner_t *r)
{
    const char *last = strrchr(r->cfg->model_path, '/');
    char dir[PATH_MAX];
    int n = snprintf(dir, sizeof(dir), "%.*s/replay_f32", last ? (int)(last - r->cfg->model_path) : 0,
                     r->cfg->model_path);
    if (n < 0 || n >= (int)sizeof(dir))
        return -1;
    struct dirent **items;
    int entries = scandir(dir, &items, NULL, alphasort);
    if (entries < 0) {
        if (errno != ENOENT) {
            perror(dir);
            return -1;
        }
        puts("replay: no replay_f32 directory");
        return 0;
    }
    int result = 0, files = 0;
    for (int i = 0; i < entries; ++i) {
        const char *name = items[i]->d_name;
        size_t len = strlen(name);
        if (len > 4 && strcmp(name + len - 4, ".f32") == 0 && !stopped) {
            char path[PATH_MAX];
            n = snprintf(path, sizeof(path), "%s/%s", dir, name);
            if (n < 0 || n >= (int)sizeof(path) || read_replay(r, path, name) != 0)
                result = -1;
            ++files;
        }
        free(items[i]);
    }
    free(items);
    if (files)
        printf("REPLAY %s (offline)\n", result ? "FAIL" : "PASS");
    else
        puts("replay: no replay_f32/*.f32 files");
    return result;
}

/* --check: test_case.bin next to policy.json. int32 runs, ticks; then per tick float32 obs[n_obs] (the model input
 * before the normalizer) and the n_actions network outputs of the original float32 model, before any clip. The states
 * start at zero in every run. npu_multi folders have their own format (policy_npu_replay). */
static int check_replay(runner_t *r)
{
    const policy_config_t *cfg = r->cfg;
    const double limit = r->rknn ? .05 : .001;
    const size_t width = cfg->n_obs + cfg->n_actions;
    char path[PATH_MAX];
    int n = snprintf(path, sizeof(path), "%.*s/test_case.bin", (int)(strrchr(cfg->path, '/') - cfg->path), cfg->path);
    if (n < 0 || n >= (int)sizeof(path) || cfg->lqr || r->alt || access(path, R_OK) != 0)
        return 0;
    if (r->npu)
        return cfg->npu_expert == POLICY_NPU_MULTI ? policy_npu_replay(r->npu, path) : 0;
    FILE *file = fopen(path, "rb");
    float *row = malloc(width * sizeof(*row));
    int32_t size[2] = {0};
    bool ok = file && row && fread(size, sizeof(*size), 2, file) == 2 && size[0] > 0 && size[1] > 0;
    double worst = 0, sum = 0, total = 0, slowest = 0;
    size_t count = 0;
    snprintf(r->error, sizeof(r->error), "not runs x ticks x (%zu inputs + %zu actions)", cfg->n_obs, cfg->n_actions);
    for (int32_t run = 0; ok && run < size[0]; ++run) {
        if (r->rknn)
            policy_rknn_reset(r->rknn);
        else
            policy_cpu_reset(r->cpu);
        for (int32_t t = 0; ok && !stopped && t < size[1]; ++t) {
            double output[ESP_ACTION_COUNT], clipped[ESP_ACTION_COUNT];
            if (!(ok = fread(row, sizeof(*row), width, file) == width))
                break;
            double start = monotonic();
            if (r->rknn) {
                policy_normalize_quantized(cfg, row, r->input_scale, r->input_zero, r->raw_input);
                ok = policy_rknn_run(r->rknn, r->error, NULL) == 0;
                policy_dequantize(cfg, r->raw_output, r->output_scale, r->output_zero, output, clipped);
            } else {
                policy_normalize(cfg, row, r->float_input);
                policy_cpu_run(r->cpu, r->float_input, output);
            }
            double elapsed = monotonic() - start;
            total += elapsed;
            slowest = fmax(slowest, elapsed);
            double error = 0;
            for (size_t i = 0; i < cfg->n_actions; ++i)
                error = isfinite(output[i]) ? fmax(error, fabs(output[i] - row[cfg->n_obs + i])) : INFINITY;
            worst = fmax(worst, error);
            sum += error;
            ++count;
        }
    }
    ok = ok && (stopped || fgetc(file) == EOF);
    if (file)
        fclose(file);
    free(row);
    if (!ok || !count) {
        fprintf(stderr, "replay %s: %s\n", path, r->error);
        return -1;
    }
    bool pass = worst <= limit;
    printf("replay test_case.bin: %zu ticks, action difference to the original model: mean %.6f, largest %.6f "
           "(limit %g), %.2f ms mean, %.2f ms max  %s\n", count, sum / count, worst, limit, 1e3 * total / count,
           1e3 * slowest, pass ? "PASS" : "FAIL");
    return pass ? 0 : -1;
}

typedef struct {
    double motors, imu, feedback, frame, observation, outputs[2], send, total;
    inference_times_t policy;
} model_test_sample_t;

static int feedback_timeout(const policy_config_t *cfg);
static bool uart_empty(int fd);
static int open_imu(mpu_t *imu, bool stats);

typedef struct {
    double time, previous_action[ESP_ACTION_COUNT];
} observation_replay_t;

static void model_test_timings(const policy_config_t *cfg, const model_test_sample_t *samples,
                               size_t count, double *scratch, bool link, bool imu, bool send)
{
    const struct {
        const char *name;
        size_t offset;
        bool enabled;
    } metrics[] = {
        {link ? "observation: request -> frame" : "observation frame (simulated feedback)",
         offsetof(model_test_sample_t, observation), true},
        {imu ? "  feedback: motors + IMU" : "  feedback: motors (IMU simulated)",
         offsetof(model_test_sample_t, feedback), link},
        {"    motors: ESP32 request -> reply", offsetof(model_test_sample_t, motors), link && imu},
        {"    IMU read", offsetof(model_test_sample_t, imu), link && imu},
        {"  frame build", offsetof(model_test_sample_t, frame), link},
        {"history + input prep", offsetof(model_test_sample_t, policy.prepare), !cfg->lqr},
        {cfg->lqr ? "controller" : "inference", offsetof(model_test_sample_t, policy.inference), true},
        {"  NPU input sync", offsetof(model_test_sample_t, policy.npu[0]), !cfg->cpu && !cfg->lqr},
        {"  rknn_run", offsetof(model_test_sample_t, policy.npu[1]), !cfg->cpu && !cfg->lqr},
        {"  NPU output sync", offsetof(model_test_sample_t, policy.npu[2]), !cfg->cpu && !cfg->lqr},
        {"output decode + clip", offsetof(model_test_sample_t, policy.decode), !cfg->lqr},
        {"action filter", offsetof(model_test_sample_t, outputs[0]), true},
        {"ESP32 target conversion", offsetof(model_test_sample_t, outputs[1]), true},
        {"action send: write + transmit", offsetof(model_test_sample_t, send), send},
    };
    printf("Policy timings (%zu measured steps)\n", count);
    for (size_t m = 0; m < sizeof(metrics) / sizeof(*metrics); ++m) {
        if (!metrics[m].enabled)
            continue;
        for (size_t i = 0; i < count; ++i)
            scratch[i] = *(const double *)((const char *)(samples + i) + metrics[m].offset);
        timing(metrics[m].name, scratch, count);
    }
}

static int model_test_observations(runner_t *r, const int16_t *fb, const double *gyro, const double *gravity,
                                   const double *cmd, const observation_replay_t *replay, size_t count,
                                   double *scratch)
{
    if (!count)
        return 0;
    const policy_config_t *cfg = r->cfg;
    size_t width = OBS_TIME_SHARED_COUNT + cfg->n_terms;
    size_t replayed = 0;
    double *samples = calloc(count * width, sizeof(*samples));
    if (!samples) {
        perror("observation timing samples");
        return -1;
    }
    policy_obs_t state = {0};
    for (; replayed < count && !stopped; ++replayed)
        policy_frame_timed(cfg, &state, fb, gyro, gravity, cmd, replay[replayed].previous_action,
                           replay[replayed].time, r->frame, samples + replayed * width);
    if (replayed) {
        const char *shared[] = {"joint unit conversion", "command handling", "odometry and heading", "action history state"};
        printf("\nObservation timing by term (%zu replayed frames, microseconds)\n", replayed);
        for (size_t i = 0; i < replayed; ++i) {
            double start = monotonic();
            scratch[i] = monotonic() - start;
        }
        timing_units("clock-read overhead", scratch, replayed, 1e6, "us");
        for (size_t phase = 0; phase < width; ++phase) {
            char label[80];
            if (phase < OBS_TIME_SHARED_COUNT) {
                snprintf(label, sizeof(label), "shared %s", shared[phase]);
            } else {
                const obs_term_t *t = cfg->terms + phase - OBS_TIME_SHARED_COUNT;
                snprintf(label, sizeof(label), "[%zu:%zu) %s", t->start, t->start + t->width,
                         POLICY_TERMS[t->kind].name);
            }
            for (size_t i = 0; i < replayed; ++i)
                scratch[i] = samples[i * width + phase];
            timing_units(label, scratch, replayed, 1e6, "us");
        }
    }
    free(samples);
    return 0;
}

/* The ESP32 link for --model-test: feedback is requested every step (read-only). Actions are sent only
 * with torque off, and they hold the legs where they are with the wheels at 0 (the same 17-byte frame as
 * the model's output: the same time on the link, and nothing a motor could move to at the next torque on). */
static bool model_test_link(esp_link_t *esp, const char *device, int16_t *fb, bool *send)
{
    esp_init(esp, device, UART_DEFAULT_BAUDRATE, false);
    if (esp_open(esp) != ESP_OK) {
        printf("ESP32 link %s: %s\n", device, esp_last_error(esp));
        return false;
    }
    bool check_frames = esp->check_frames;
    esp->check_frames = true;
    uint8_t flags;
    int16_t probe[ESP_FEEDBACK_COUNT];
    bool ok = esp_ping(esp, &flags, ESP_PING_TIMEOUT_MS) == ESP_OK;
    esp->check_frames = check_frames;
    ok = ok && esp_get_feedback(esp, probe, ESP_FEEDBACK_TIMEOUT_MS) == ESP_OK;
    if (!ok) {
        printf("ESP32 link %s: no reply (%s)\n", device, esp_last_error(esp));
        esp_close(esp);
        return false;
    }
    memcpy(fb, probe, sizeof(probe));
    *send = !esp_decode_status(flags).torque;
    printf("ESP32 link %s: feedback requested every step (read-only); %s\n", device,
           *send ? "torque off: a hold action (legs where they are, wheels 0) is sent every step"
                 : "torque ON: no action is sent, the step ends at the model's output");
    return true;
}

static int model_test(runner_t *r, size_t steps, const char *device, cpu_bench_t *bench)
{
    const policy_config_t *cfg = r->cfg;
    bool timed = bench->seconds > 0;
    size_t sample_limit = timed || steps > 10000 ? 10000 : steps;
    size_t replay_limit = timed || steps > 1000 ? 1000 : steps;
    model_test_sample_t *samples = calloc(sample_limit, sizeof(*samples));
    observation_replay_t *replay = calloc(replay_limit, sizeof(*replay));
    double *scratch = malloc(sample_limit * sizeof(*scratch));
    if (!samples || !replay || !scratch) {
        perror("model-test timings");
        free(scratch);
        free(replay);
        free(samples);
        cpu_bench_close(bench);
        return -1;
    }
    int16_t fb[ESP_FEEDBACK_COUNT] = {0};
    policy_motors(cfg, NULL, fb);
    double gyro[3] = {0}, gravity[3] = {0, 0, -1};
    const double cmd[CMD_COUNT] = {0};
    esp_link_t esp;
    mpu_t imu;
    bool send = false, link = model_test_link(&esp, device, fb, &send);
    bool imu_ok = link && open_imu(&imu, false) == 0;   /* only with the motor link: it is not in a run's use */
    if (imu_ok) {                                        /* the reader thread needs a moment for its first sample */
        double until = monotonic() + .5;
        int warm;
        while ((warm = mpu_read_ang_proj(&imu, gyro, gravity)) != 0 && monotonic() < until)
            sleep_until(monotonic() + .005, monotonic());
        if (warm != 0) {
            printf("IMU: %s\n", imu.error);
            mpu_close(&imu);
            imu_ok = false;
        }
    }
    if (!link)
        puts("  -> simulated feedback: the times below exclude the ESP32 request, the IMU and the action send");
    else if (!imu_ok)
        puts("  -> IMU simulated (still, upright): the feedback time below is the motors only");
    else
        puts("IMU read every step (its readings go into the observation)");
    int timeout = feedback_timeout(cfg);
    size_t missed = 0, drain_timeouts = 0;
    int result = cpu_bench_start(bench);
    size_t i = 0;
    bool paced = timed || link;              /* with the ESP32 link: at the policy rate, never back to back */
    paced |= cfg->cpu || cfg->npu;
    double start = paced ? monotonic() : 0, deadline = start;
    double cpu_start = paced ? clock_seconds(CLOCK_PROCESS_CPUTIME_ID) : 0;
    size_t late = 0;
    for (; result == 0 && !stopped && (timed ? monotonic() < bench->deadline : i < steps); ++i) {
        model_test_sample_t *s = i < sample_limit ? samples + i : NULL;
        double now = cfg->measured_dt ? monotonic() : 0;
        if (i < replay_limit) {
            replay[i].time = now;
            memcpy(replay[i].previous_action, r->action, sizeof(r->action));
        }
        double begin = monotonic();         /* the feedback request goes out here */
        if (link) {
            int read = esp_get_feedback(&esp, fb, timeout);
            if (read == ESP_ERR_NO_REPLY) {
                ++missed;                       /* the step goes on with the last feedback, as in a run */
            } else if (read != ESP_OK) {
                fprintf(stderr, "feedback: %s\n", esp_last_error(&esp));
                result = -1;
                break;
            }
        }
        double motors = monotonic();
        if (imu_ok && mpu_read_ang_proj(&imu, gyro, gravity) != 0) {
            fprintf(stderr, "IMU: %s\n", imu.error);
            result = -1;
            break;
        }
        double received = monotonic();
        policy_frame(cfg, &r->obs, fb, gyro, gravity, cmd, r->action, now, r->frame);
        double framed = monotonic();
        if (runner_step(r, r->frame, NULL, s ? &s->policy : NULL) != 0) {
            fprintf(stderr, "%s\n", r->error);
            result = -1;
            break;
        }
        runner_output(r, s ? s->outputs : NULL);
        double output = monotonic();
        if (send) {
            int16_t hold[ESP_ACTION_COUNT];
            policy_hold(fb, hold);
            if (esp_send_action(&esp, hold) != ESP_OK) {
                fprintf(stderr, "action send: %s\n", esp_last_error(&esp));
                result = -1;
                break;
            }
            drain_timeouts += !uart_empty(esp.uart.fd);    /* until the last byte has left the UART */
        }
        double sent = monotonic();
        if (s) {
            s->motors = motors - begin;
            s->imu = received - motors;
            s->feedback = received - begin;
            s->frame = framed - received;
            s->observation = framed - begin;
            s->send = sent - output;
            s->total = sent - begin;
        }
        if (paced) {
            deadline += cfg->period;
            double end = monotonic();
            if (end > deadline) {
                ++late;
                if (end - deadline > cfg->period)
                    deadline = end;
            } else {
                sleep_until(timed ? fmin(deadline, bench->deadline) : deadline, end);
            }
        }
    }
    if (cpu_bench_close(bench) != 0)
        result = -1;
    if (paced && i) {
        printf("%zu %spolicy cycles at %.9g Hz, %zu deadline misses\n", i, link ? "" : "simulated ", cfg->rate, late);
        printf("policy test CPU: %.1f%% of one core\n",
               100 * (clock_seconds(CLOCK_PROCESS_CPUTIME_ID) - cpu_start) / (monotonic() - start));
    }
    if (r->saturated)
        printf("saturated observation steps: %zu\n", r->saturated);
    if (link) {
        printf("ESP32 feedback: %zu of %zu requests missed (timeout %d ms)", missed, i, timeout);
        if (send)
            printf(", %zu UART transmit timeouts", drain_timeouts);
        putchar('\n');
        esp_close(&esp);
    }
    if (imu_ok)
        mpu_close(&imu);
    size_t measured = i < sample_limit ? i : sample_limit;
    model_test_timings(cfg, samples, measured, scratch, link, imu_ok, send);
    if (model_test_observations(r, fb, gyro, gravity, cmd, replay, i < replay_limit ? i : replay_limit, scratch) != 0)
        result = -1;
    if (result == 0 && cfg->lqr && !stopped)
        result = lqr_replays(r);
    for (size_t j = 0; j < measured; ++j)
        scratch[j] = samples[j].total;
    putchar('\n');
    timing(link && send ? "TOTAL: feedback request -> action sent"
           : link       ? "TOTAL: feedback request -> model output (torque on, nothing sent)"
                        : "TOTAL policy step (no ESP32 I/O)", scratch, measured);
    free(scratch);
    free(replay);
    free(samples);
    return result;
}

typedef struct {
    speed_limits_t limits;
    bool gamepad;
    gamepad_receiver_t pad;
    int udp;
    bool udp_stop;
    double last_rx, last_ramp;
    double target[CMD_COUNT], command[CMD_COUNT];   /* UDP: as received, and after the limits and the ramp */
    char description[256];
    double height_target;       /* mm: --height-mm, then ramped by the gamepad D-pad */
} receiver_t;

static int receiver_open(receiver_t *rx, const policy_config_t *cfg, bool udp, double height_mm)
{
    *rx = (receiver_t){.udp = -1, .limits = cfg->limits, .height_target = height_mm > 0 ? height_mm : cfg->height.neutral_mm};
    if (udp) {
        rx->udp = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (rx->udp < 0)
            return -1;
        struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons(UDP_PORT),
                                      .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
        if (bind(rx->udp, (struct sockaddr *)&address, sizeof(address)) != 0)
            return -1;
        snprintf(rx->description, sizeof(rx->description), "UDP 127.0.0.1:%d", UDP_PORT);
        return 0;
    }

    if (gamepad_receiver_init(&rx->pad, &rx->limits, NULL) != 0)
        return -1;
    rx->gamepad = true;
    if (gamepad_receiver_start(&rx->pad) != 0)
        return -1;
    gamepad_receiver_describe(&rx->pad, rx->description, sizeof(rx->description));
    return 0;
}

static void receiver_close(receiver_t *rx)
{
    if (rx->gamepad)
        gamepad_receiver_close(&rx->pad);
    if (rx->udp >= 0)
        close(rx->udp);
}

/* the gamepad's stop button was pressed and released (the 2.4 GHz receiver, or gamepad_blt over UDP) */
static bool stop_button(receiver_t *rx)
{
    return rx->gamepad ? gamepad_receiver_stop_requested(&rx->pad) : rx->udp_stop;
}

static bool udp_decode(const char *packet, size_t bytes, double out[CMD_COUNT], bool *stop)
{
    json_doc_t doc;
    if (json_parse(&doc, packet, bytes, NULL, 0) != 0)
        return false;
    bool ok = json_is(doc.values, JSON_OBJECT);
    double command[CMD_COUNT] = {0};
    for (size_t i = 0; ok && i < CMD_COUNT; ++i) {
        const json_value_t *item = json_get(&doc, doc.values, CMD_NAMES[i]);
        if (!item)
            continue;
        double value;
        if (item->type == JSON_NUMBER)
            value = item->number;
        else if (item->type == JSON_BOOL)
            value = item->boolean;
        else if (item->type == JSON_STRING) {
            char *end;
            value = strtod(item->string, &end);
            if (end == item->string) {
                ok = false;
                break;
            }
            end += strspn(end, " \r\n\t");
            if (*end) {
                ok = false;
                break;
            }
        } else {
            ok = false;
            break;
        }
        command[i] = isfinite(value) ? value : 0;
    }
    if (ok) {
        const json_value_t *item = json_get(&doc, doc.values, "stop");
        *stop |= json_is(item, JSON_BOOL) && item->boolean;
        memcpy(out, command, sizeof(command));
    }
    json_free(&doc);
    return ok;
}

static void receive(receiver_t *rx, double out[CMD_COUNT])
{
    if (rx->gamepad) {
        gamepad_receiver_command(&rx->pad, out);
        return;
    }
    /* Bound the work in each cycle even if UDP is being sent continuously. */
    double now = monotonic();
    for (int i = 0; i < 16; ++i) {
        char packet[1024];
        ssize_t n = recv(rx->udp, packet, sizeof(packet), MSG_TRUNC);
        if (n < 0)
            break;
        if ((size_t)n <= sizeof(packet) && udp_decode(packet, (size_t)n, rx->target, &rx->udp_stop))
            rx->last_rx = now;
    }
    if (now - rx->last_rx >= UDP_TIMEOUT_S)
        memset(rx->target, 0, sizeof(rx->target));
    const speed_limits_t *lim = &rx->limits;
    double dt = rx->last_ramp > 0 ? policy_clamp(now - rx->last_ramp, 0, .1) : 0;
    rx->last_ramp = now;
    rx->command[CMD_VX] = command_ramp(rx->command[CMD_VX], policy_clamp(rx->target[CMD_VX], -lim->vx, lim->vx),
                                       lim->accel_vx, lim->decel_vx, dt);
    rx->command[CMD_WZ] = command_ramp(rx->command[CMD_WZ], policy_clamp(rx->target[CMD_WZ], -lim->wz, lim->wz),
                                       lim->accel_wz, lim->accel_wz, dt);
    memcpy(out, rx->command, sizeof(rx->command));
}

static bool receiver_alive(receiver_t *rx)
{
    return rx->gamepad ? gamepad_receiver_alive(&rx->pad) : monotonic() - rx->last_rx < UDP_TIMEOUT_S;
}

static int feedback_timeout(const policy_config_t *cfg)
{
    return (int)fmax(1, floor(fmin(ESP_FEEDBACK_TIMEOUT_MS, (cfg->period - .002) * 1000 + 1e-8)));
}

static bool initial_feedback(esp_link_t *esp, int16_t *fb)
{
    for (int attempt = 0; attempt < INIT_FEEDBACK_TRIES && !stopped; ++attempt) {
        int result = esp_get_feedback(esp, fb, ESP_FEEDBACK_TIMEOUT_MS);
        if (result == ESP_OK)
            return true;
        fprintf(stderr, "initial feedback %d/%d: %s\n", attempt + 1, INIT_FEEDBACK_TRIES, esp_last_error(esp));
        if (result != ESP_ERR_NO_REPLY)
            break;
    }
    return false;
}

static bool gains_match(esp_link_t *esp, const policy_config_t *cfg)
{
    for (int attempt = 0; attempt <= GAINS_TRIES && !stopped; ++attempt) {
        esp_gains_t actual[ESP_GAIN_COUNT];
        if (esp_get_gains(esp, actual, ESP_GAINS_TIMEOUT_MS) != ESP_OK) {
            fprintf(stderr, "get_gains %d/%d: %s\n", attempt + 1, GAINS_TRIES + 1, esp_last_error(esp));
            continue;
        }
        bool match = true;
        for (size_t i = 0; i < ESP_GAIN_COUNT && !stopped; ++i) {
            const esp_gains_t *target = cfg->gains + i;
            if (actual[i].kp == target->kp && actual[i].kd == target->kd)
                continue;
            match = false;
            if (attempt < GAINS_TRIES &&
                esp_set_gains(esp, (int)i, target->kp, target->kd) != ESP_OK) {
                fprintf(stderr, "set_gains %s: %s\n", ESP_GAIN_NAMES[i], esp_last_error(esp));
                return false;
            }
        }
        if (match && !stopped) {
            fputs("gains check passed:", stdout);
            for (size_t i = 0; i < ESP_GAIN_COUNT; ++i)
                printf(" %s %u/%u", ESP_GAIN_NAMES[i], actual[i].kp, actual[i].kd);
            putchar('\n');
            return true;
        }
    }
    fputs("gains check failed\n", stderr);
    return false;
}

static bool start_robot(esp_link_t *esp, const options_t *opt, const policy_config_t *cfg, int16_t *fb)
{
    if (stopped)
        return false;
    if (opt->auto_init) {
        if (esp_torque(esp, true) != ESP_OK) {
            fprintf(stderr, "torque on: %s\n", esp_last_error(esp));
            return false;
        }
        puts("torque on sent");
        double now = monotonic();
        sleep_until(now + .5, now);
    }
    /* Always: the ESP32 keeps its own gains, so policy.json's are set and read back on every start. */
    if (!gains_match(esp, cfg) || !initial_feedback(esp, fb))
        return false;
    bool pose_ok = true;
    for (size_t i = 0; i < 4; ++i) {
        double position = POLICY_JOINT_SIGN[i] * fb[i] / POLICY_COUNTS_PER_RAD;
        if (fabs(position - cfg->pose[i]) > INIT_TOL_DEG * M_PI / 180) {
            fprintf(stderr, "%s at %.2f deg; expected %.2f deg ± %d deg\n",
                    ESP_ACTION_NAMES[i], position * 180 / M_PI, cfg->pose[i] * 180 / M_PI, INIT_TOL_DEG);
            pose_ok = false;
        }
    }
    if (!pose_ok || stopped)
        return false;
    puts("initial pose check passed");
    if (opt->lock_eeprom) {
        bool done[ESP_ACTION_COUNT];
        if (esp_lock_eeprom(esp, done, ESP_EEPROM_LOCK_TIMEOUT_MS) != ESP_OK)
            fprintf(stderr, "EEPROM lock: %s\n", esp_last_error(esp));
        else
            for (size_t i = 0; i < ESP_ACTION_COUNT; ++i)
                if (!done[i])
                    fprintf(stderr, "EEPROM lock not confirmed: %s\n", ESP_ACTION_NAMES[i]);
    }
    return !stopped;
}

static bool tick(double *next, double period, double stop_at)
{
    *next += period;
    double now = monotonic();
    if (*next > now) {
        sleep_until(fmin(*next, stop_at), now);
        return false;
    }
    if (now - *next > period)
        *next = now;
    return true;
}

static int control_loop(runner_t *r, esp_link_t *esp, mpu_t *imu, receiver_t *rx,
                        const options_t *opt, policy_log_t *log, int16_t *feedback, cpu_bench_t *bench)
{
    const policy_config_t *cfg = r->cfg;
    double gyro[3], gravity[3], cmd[CMD_COUNT];
    size_t cycles = 0, misses = 0, overruns = 0, consecutive = 0, steps = 0;
    size_t lost_limit = (size_t)fmax(1, nearbyint(LOST_STOP_S * cfg->rate));
    size_t stats_cycles = (size_t)fmax(1, nearbyint(cfg->rate));
    int timeout = feedback_timeout(cfg);
    int16_t first_hold[ESP_ACTION_COUNT];
    bool have_feedback = false;
    policy_hold(feedback, first_hold);
    /* per status line: feedback (motor request -> reply, then the IMU), request -> observation frame,
     * request -> action written */
    double fb_sum = 0, fb_max = 0, obs_sum = 0, obs_max = 0, step_sum = 0, step_max = 0;
    size_t fb_count = 0, step_count = 0;
    int result = cpu_bench_start(bench);
    double start = monotonic(), next = start;
    while (result == 0 && !stopped && (!bench->started || monotonic() < bench->deadline)) {
        if (!rx->gamepad)
            receive(rx, cmd);
        if (stop_button(rx)) {
            printf("stop: %s pressed and released\n",
                   rx->gamepad ? gamepad_stop_text() : "Bluetooth gamepad button 317");
            break;
        }

        double cycle_time = log->csv ? monotonic() - start : 0;
        double requested = monotonic();
        int read = esp_get_feedback(esp, feedback, timeout);
        if (stopped)
            break;
        if (read == ESP_OK) {
            consecutive = 0;
            if (!have_feedback)
                policy_hold(feedback, first_hold);
            have_feedback = true;
        } else if (read == ESP_ERR_NO_REPLY) {
            ++misses;
            if (++consecutive >= lost_limit) {
                fprintf(stderr, "stop: %zu consecutive feedback replies missed\n", consecutive);
                result = -1;
                break;
            }
        } else {
            fprintf(stderr, "feedback: %s\n", esp_last_error(esp));
            result = -1;
            break;
        }

        if (mpu_read_ang_proj(imu, gyro, gravity) != 0) {
            fprintf(stderr, "IMU: %s\n", imu->error);
            result = -1;
            break;
        }
        double received = monotonic();                  /* motor feedback and IMU both in */
        if (read == ESP_OK) {
            fb_sum += received - requested;
            fb_max = fmax(fb_max, received - requested);
            ++fb_count;
        }
        if (have_feedback) {
            if (rx->gamepad)
                receive(rx, cmd);
            if (rx->gamepad && (cfg->needs & OBS_NEEDS_HEIGHT))     /* D-pad held: ramp the target */
                rx->height_target = policy_clamp(rx->height_target + gamepad_receiver_height(&rx->pad) *
                                                 cfg->height.rate_mm_s * cfg->period, cfg->height.min_mm,
                                                 cfg->height.max_mm);
            r->obs.height_target_mm = rx->height_target;
            if (command_hook)
                command_hook(command_hook_user, cfg, received, feedback, gyro, gravity, cmd);
            runner_frame(r, feedback, gyro, gravity, cmd);
            double framed = monotonic();
            if (runner_step(r, r->frame, NULL, NULL) != 0) {
                fprintf(stderr, "policy: %s\n", r->error);
                result = -1;
                break;
            }
            runner_output(r, NULL);
            ++steps;
            if (stopped || stop_button(rx))
                break;
            if (opt->wheels_only)
                memcpy(r->motor, first_hold, 4 * sizeof(*first_hold));
            const int16_t *sent = opt->hold ? first_hold : r->motor;
            if (esp_send_action(esp, sent) != ESP_OK) {
                fprintf(stderr, "action send: %s\n", esp_last_error(esp));
                result = -1;
                break;
            }
            double written = monotonic();
            obs_sum += framed - requested;
            obs_max = fmax(obs_max, framed - requested);
            step_sum += written - requested;
            step_max = fmax(step_max, written - requested);
            ++step_count;
            policy_log_cycle(log, cycle_time, steps, read == ESP_OK,
                             opt->hold ? "hold" : opt->wheels_only ? "wheels" : "model",
                             feedback, r->frame, r->action, r->smoothed, sent,
                             r->raw_input, r->input_scale, r->input_zero, r->float_input,
                             r->lqr);
        }

        overruns += tick(&next, cfg->period, bench->deadline);
        if (++cycles >= stats_cycles) {
            printf("%zu cycles: %zu overruns, %zu missed feedback; %zu policy steps\n",
                   cycles, overruns, misses, steps);
            if (fb_count && step_count)
                printf("ms mean/max: feedback (motors + IMU) %.2f/%.2f, request -> frame %.2f/%.2f, "
                       "request -> action written %.2f/%.2f\n",
                       1e3 * fb_sum / fb_count, 1e3 * fb_max, 1e3 * obs_sum / step_count, 1e3 * obs_max,
                       1e3 * step_sum / step_count, 1e3 * step_max);
            fb_sum = fb_max = obs_sum = obs_max = step_sum = step_max = 0;
            fb_count = step_count = 0;
            if (have_feedback) {
                if (cfg->commands)
                    printf("cmd vx %+.2f wz %+.2f%s\n", policy_clamp(cmd[CMD_VX], -cfg->limits.vx, cfg->limits.vx),
                           policy_clamp(cmd[CMD_WZ], -cfg->limits.wz, cfg->limits.wz),
                           receiver_alive(rx) ? "" : " (command source timed out)");
                if (cfg->needs & OBS_NEEDS_HEIGHT)
                    printf("height target %.1f mm, slewed %.2f mm\n", rx->height_target, r->obs.height_mm);
                values(r);
            }
            if (r->lqr) {
                policy_lqr_status_t status;
                policy_lqr_status(r->lqr, &status);
                printf("LQR mode %d, blend %.2f, pitch %+.2f deg, %lu mode changes\n",
                       status.mode, status.blend, status.pitch * 180 / M_PI, status.transitions);
            }
            if (r->saturated) {
                printf("warning: %zu steps reached the int16 input limits\n", r->saturated);
                r->saturated = 0;
            }
            cycles = misses = overruns = 0;
        }
    }
    cpu_bench_stop(bench);
    int16_t final[ESP_ACTION_COUNT];
    policy_hold(feedback, final);
    if (esp_send_action(esp, final) == ESP_OK)
        puts("stopped: sent hold position and zero wheel speed");
    else {
        fprintf(stderr, "stop command could not be sent: %s\n", esp_last_error(esp));
        result = -1;
    }
    return result;
}

static bool uart_empty(int fd)
{
    double deadline = monotonic() + .005;
    do {
        int status = 0;
        if (ioctl(fd, TIOCSERGETLSR, &status) != 0)
            return false;
        if (status & TIOCSER_TEMT)
            return true;
    } while (!stopped && monotonic() < deadline);
    return false;
}

static int loop_test(runner_t *r, esp_link_t *esp, mpu_t *imu, size_t cycles, cpu_bench_t *bench)
{
    bool check_frames = esp->check_frames;
    esp->check_frames = true;
    uint8_t flags;
    if (esp_ping(esp, &flags, ESP_PING_TIMEOUT_MS) != ESP_OK) {
        fprintf(stderr, "loop-test ping: %s\n", esp_last_error(esp));
        return -1;
    }
    esp->check_frames = check_frames;
    esp_status_t status = esp_decode_status(flags);
    if (!status.esp_ok || status.torque) {
        fprintf(stderr, "loop-test requires a responding ESP32 with torque off (status 0x%02x)\n", flags);
        return -1;
    }
    int16_t fb[ESP_FEEDBACK_COUNT];
    if (!initial_feedback(esp, fb))
        return -1;

    enum { FB, IMU, FB_IMU, OBS, OBSERVATION, MODEL, INFER, OUTPUT, SEND, DRAIN, TOTAL, TOTAL_DRAIN, METRICS };
    const char *names[] = {"motors: request -> reply", "imu", "feedback: motors + imu", "input",
                           "observation: request -> frame", "model", "inference",
                           "output", "send", "drain", "total: request -> action written",
                           "total+drain: request -> action sent"};
    bool timed = bench->seconds > 0;
    size_t sample_limit = timed ? 10000 : cycles;
    double *samples = calloc(sample_limit * METRICS, sizeof(double));
    if (!samples) {
        perror("loop-test timings");
        return -1;
    }
    char layer[256];
    mpu_describe_layer(imu, layer, sizeof(layer));
    puts(layer);
    if (timed)
        printf("sending zero commands with torque off, %.9g s at %.9g Hz\n", bench->seconds, r->cfg->rate);
    else
        printf("sending zero commands with torque off, %zu cycles at %.9g Hz\n", cycles, r->cfg->rate);
    size_t count[METRICS] = {0}, missed = 0, overrun = 0, drain_timeout = 0, i = 0;
    int result = cpu_bench_start(bench);
    double cpu_start = clock_seconds(CLOCK_PROCESS_CPUTIME_ID);
    double start = monotonic(), next = start, period = r->cfg->period;
    int timeout = feedback_timeout(r->cfg);
    const double cmd[CMD_COUNT] = {0};
    const int16_t zero[ESP_ACTION_COUNT] = {0};
    for (; result == 0 && !stopped && (timed ? monotonic() < bench->deadline : i < cycles); ++i) {
        double t0 = monotonic();
        int read = esp_get_feedback(esp, fb, timeout);
        double t1 = monotonic();
        if (read == ESP_ERR_NO_REPLY)
            ++missed;
        else if (read != ESP_OK) {
            fprintf(stderr, "loop-test feedback: %s\n", esp_last_error(esp));
            result = -1;
            break;
        }
        double gyro[3], gravity[3], infer;
        if (mpu_read_ang_proj(imu, gyro, gravity) != 0) {
            fprintf(stderr, "loop-test IMU: %s\n", imu->error);
            result = -1;
            break;
        }
        double t2 = monotonic();
        runner_frame(r, fb, gyro, gravity, cmd);
        double t3 = monotonic();
        if (runner_step(r, r->frame, &infer, NULL) != 0) {
            fprintf(stderr, "loop-test policy: %s\n", r->error);
            result = -1;
            break;
        }
        double t4 = monotonic();
        runner_output(r, NULL);
        double t5 = monotonic();
        if (stopped)
            break;
        if (esp_send_action(esp, zero) != ESP_OK) {
            fprintf(stderr, "loop-test send: %s\n", esp_last_error(esp));
            result = -1;
            break;
        }
        double t6 = monotonic();
        drain_timeout += !uart_empty(esp->uart.fd);
        double t7 = monotonic();
        const double elapsed[METRICS] = {t1 - t0, t2 - t1, t2 - t0, t3 - t2, t3 - t0, t4 - t3, infer, t5 - t4,
                                         t6 - t5, t7 - t6, t6 - t0, t7 - t0};
        if (i < sample_limit) {
            for (size_t k = 0; k < METRICS; ++k)
                if ((k != FB && k != FB_IMU && k != OBSERVATION) || read == ESP_OK)
                    samples[k * sample_limit + count[k]++] = elapsed[k];
        }
        overrun += tick(&next, period, bench->deadline);
    }
    cpu_bench_stop(bench);
    double elapsed = monotonic() - start;
    double cpu = clock_seconds(CLOCK_PROCESS_CPUTIME_ID) - cpu_start;
    printf("%zu cycles, %zu missed feedback, %zu overruns, %zu UART drain timeouts\n",
           i, missed, overrun, drain_timeout);
    report_cpu(cpu, elapsed);
    for (size_t k = 0; k < METRICS; ++k)
        timing(names[k], samples + k * sample_limit, count[k]);
    free(samples);
    return result;
}

static int open_imu(mpu_t *imu, bool stats)
{
    mpu_config_t imu_cfg;
    mpu_default_config(&imu_cfg);
    /* measured once and kept in flash (the mpu9265 tool writes it, imu_calib.h); the gyro bias: here, at every start */
    char error[192];
    int calib = mpu_load_calib(&imu_cfg, error, sizeof(error));
    if (calib < 0) {
        fprintf(stderr, "IMU calibration file %s\ncalibrate again: build/mpu9265 level_cal, then gyro_cal\n", error);
        return -1;
    }
    if (calib == 0)
        puts("IMU: no imu_calib.txt, the default calibration is used (build/mpu9265 level_cal makes the file)");
    imu_cfg.layer = MPU_LAYER_DMA;
    imu_cfg.stats = stats;
    imu_cfg.quit = &stopped;
    puts("IMU: measuring the gyro bias, keep the robot still ...");
    fflush(stdout);
    if (mpu_init(imu, &imu_cfg) != 0 || mpu_open(imu) != 0) {
        fprintf(stderr, "IMU: %s\n", imu->error);
        return -1;
    }
    const double *bias = imu->gyro_bias_dps;
    if (imu->bias_measured)
        printf("IMU: gyro bias %+.3f %+.3f %+.3f dps, %.1f C\n", bias[0], bias[1], bias[2], imu->start.temp_c);
    else
        fprintf(stderr, "IMU: WARNING: the robot did not keep still (drift %.2f, tilt %.2f dps, limit %.2f; noise %.2f): "
                "the spare gyro bias %+.3f %+.3f %+.3f dps is used\n", imu->start.drift_dps, imu->start.tilt_dps,
                MPU_STILL_DPS, imu->start.noise_dps, bias[0], bias[1], bias[2]);
    return 0;
}

static int imu_test(const policy_config_t *cfg, const options_t *opt)
{
    double *samples = calloc(opt->steps, sizeof(*samples));
    if (!samples) {
        perror("IMU timings");
        return -1;
    }
    mpu_t imu;
    if (open_imu(&imu, true) != 0) {
        free(samples);
        return -1;
    }
    char text[256];
    mpu_describe_layer(&imu, text, sizeof(text));
    printf("%s\nmeasuring %zu IMU reads at %.9g Hz\n", text, opt->steps, cfg->rate);
    mpu_describe_layer_stats(&imu, text, sizeof(text));  /* reset the DMA gap reporting window */
    size_t count = 0, overruns = 0, empty_reads = 0;
    int result = 0;
    double cpu_start = clock_seconds(CLOCK_PROCESS_CPUTIME_ID);
    double start = monotonic(), next = start;
    for (; count < opt->steps && !stopped; ++count) {
        double gyro[3], gravity[3], begin = monotonic();
        if (mpu_read_ang_proj(&imu, gyro, gravity) != 0) {
            fprintf(stderr, "IMU test: %s\n", imu.error);
            result = -1;
            break;
        }
        samples[count] = monotonic() - begin;
        empty_reads += imu.fifo_last_n == 0;
        overruns += tick(&next, cfg->period, INFINITY);
    }
    double elapsed = monotonic() - start;
    double cpu = clock_seconds(CLOCK_PROCESS_CPUTIME_ID) - cpu_start;
    mpu_describe_layer_stats(&imu, text, sizeof(text));
    mpu_close(&imu);
    printf("%zu reads, %zu overruns, %zu reads without a new sample\n", count, overruns, empty_reads);
    report_cpu(cpu, elapsed);
    puts(text);
    timing("filtered IMU", samples, count);
    free(samples);
    return result;
}

static int hardware(runner_t *r, const options_t *opt, const char *log_folder, cpu_bench_t *bench)
{
    mpu_t imu;
    if (open_imu(&imu, false) != 0)
        return -1;
    esp_link_t esp;
    receiver_t rx = {.udp = -1};
    policy_log_t log = {0};
    esp_init(&esp, opt->device, UART_DEFAULT_BAUDRATE, false);
    int result = -1;
    if (opt->mode != LOOP_TEST && receiver_open(&rx, r->cfg, opt->udp, opt->height_mm) != 0) {
        perror("command receiver");
        goto done;
    }
    if (esp_open(&esp) != ESP_OK) {
        fprintf(stderr, "ESP32 link: %s\n", esp_last_error(&esp));
        goto done;
    }
    if (opt->mode == LOOP_TEST) {
        result = loop_test(r, &esp, &imu, opt->steps, bench);
        goto done;
    }
    char filter[640];
    mpu_describe_filter(&imu, filter, sizeof(filter));
    printf("IMU %s, %s\ncommands: %s\nESP32 link %s, serial low latency %s\n",
           imu.chip, filter, rx.description, opt->device, esp.low_latency ? "on" : "unavailable");
    if (r->cfg->needs & OBS_NEEDS_HEIGHT)
        printf("height: target %.6g mm (%.6g..%.6g)%s\n", rx.height_target, r->cfg->height.min_mm, r->cfg->height.max_mm,
               rx.gamepad ? "; hold the D-pad up/down to ramp it" :
               "; fixed (the gamepad D-pad changes it)");
    int16_t fb[ESP_FEEDBACK_COUNT];
    if (!start_robot(&esp, opt, r->cfg, fb)) {
        if (esp_torque(&esp, false) == ESP_OK)
            fputs("torque off sent; starting checks did not pass\n", stderr);
        else
            fprintf(stderr, "torque-off send failed: %s\n", esp_last_error(&esp));
        goto done;
    }

    if (opt->log)
        policy_log_open(&log, log_folder, r->cfg, opt->log_input, r->lqr, r->description, filter,
                        rx.description, opt->program);
    printf("running %.9g Hz (%s); Ctrl+C%s to stop\n", r->cfg->rate,
           opt->hold ? "hold only" : opt->wheels_only ? "wheel actions" : "model actions",
           rx.gamepad ? " or the gamepad stop button" : " or PS4 button 317 (if using gamepad_blt)");
    result = control_loop(r, &esp, &imu, &rx, opt, &log, fb, bench);
    /* The gamepad stop only ends the model: control_loop has sent the hold, and with torque on the legs keep it.
     * Ctrl+C, a finished --bench-cpu and errors still turn torque off. */
    if (result == 0 && !stopped && stop_button(&rx)) {
        puts("gamepad stop: model stopped, torque left on, joints hold their position\n"
             "torque off: build/esp_link torque off");
    } else if (opt->auto_init) {
        if (esp_torque(&esp, false) == ESP_OK)
            puts("torque off sent");
        else {
            fprintf(stderr, "torque-off send failed: %s\n", esp_last_error(&esp));
            result = -1;
        }
    } else {
        puts("manual torque mode: torque left on");
    }

done:
    policy_log_close(&log);
    if (log.rows)
        printf("log saved: %s (%zu rows)\n", log.path, log.rows);
    esp_close(&esp);
    receiver_close(&rx);
    mpu_close(&imu);
    return result;
}

static void list_entry(const char *root, const char *path)
{
    policy_config_t cfg;
    char error[POLICY_ERROR_SIZE];
    const char *name = path + strlen(root);
    while (*name == '/')
        ++name;
    if (policy_config_load(&cfg, path, error) == 0) {
        printf("  %-48s OK   %s %zu x %zu -> %zu actions\n", name, cfg.lqr ? "lqr" : cfg.cpu ? "cpu" : cfg.npu ? "npu" : "rknn",
               cfg.n_frame, cfg.history, cfg.n_actions);
        policy_config_free(&cfg);
    } else {
        printf("  %-48s FAIL %s\n", name, error);
    }
}

static void list_tree(const char *root, const char *folder, unsigned depth, bool models)
{
    struct dirent **items;
    int count = scandir(folder, &items, NULL, alphasort);
    if (count < 0) {
        if (depth == 0)
            perror(root);
        return;
    }
    for (int i = 0; i < count; ++i) {
        const char *name = items[i]->d_name;
        char path[PATH_MAX];
        size_t len = strlen(name);
        if (name[0] != '.' && strncmp(name, "__", 2) != 0) {
            int n = snprintf(path, sizeof(path), "%s/%s", folder, name);
            struct stat info;
            if (n >= 0 && n < (int)sizeof(path) && lstat(path, &info) == 0) {
                if (S_ISDIR(info.st_mode) && depth < 3)
                    list_tree(root, path, depth + 1, depth == 0 && strcmp(name, "models") == 0);
                else if (strcmp(name, "policy.json") == 0 ||
                         (models && len > 5 && strcmp(name + len - 5, ".json") == 0))
                    list_entry(root, path);
            }
        }
        free(items[i]);
    }
    free(items);
}

static void home_folder(char here[PATH_MAX])
{
    ssize_t n = readlink("/proc/self/exe", here, PATH_MAX - 1);
    if (n > 0) {
        here[n] = 0;
        char *slash = strrchr(here, '/');
        if (slash && slash != here) {
            *slash = 0;
            char *parent = strrchr(here, '/');
            if (parent && parent != here && strncmp(parent + 1, "build", 5) == 0)
                *parent = 0;
            return;
        }
    }
    if (!getcwd(here, PATH_MAX))
        strcpy(here, ".");
}

static void usage(FILE *out, const char *program)
{
    fprintf(out, "Usage: %s [--model FOLDER|FILE] [OPTIONS] [DEVICE]\n"
                 "       %s --models [--model-root DIR] | --terms\n"
                 "       %s --model FOLDER [--check | --model-test [STEPS] | --loop-test [CYCLES] [DEVICE]]\n",
            program, program, program);
    fputs(
          "\n"
          "  --model FOLDER|FILE      a policy.json, its folder, or only the folder's name when it is in models/ or\n"
          "                           models/GROUP/. Any policy.type: cpu, rknn, npu_multi, lqr\n"
          "  --check                  no motors: read policy.json, load the model (an NPU model on the NPU) and replay\n"
          "                           the folder's test_case.bin, when it has one\n"
          "  --expert NAME            only for policy.json type npu_multi. multi (default): the trained selector\n"
          "                           switches between motion and recovery; motion: only the driving GRU;\n"
          "                           recovery: only the get-up GRU, command 0\n"
          "  --model-test             time the policy at its rate: ESP32 feedback request -> action sent\n"
          "                           (reads feedback; sends a hold action only with torque off; no motion)\n"
          "  --loop-test              measure board I/O with torque off (zero commands)\n"
          "  --bench-cpu SECONDS      run for this duration and save CPU usage at 20 Hz (0 disables)\n"
          "  --imu-test [CYCLES]      measure IMU CPU and read times without opening the motor link\n"
          "  --imu-layer dma          use the 800 Hz DMA reader (default)\n"
          "  --library PATH           NPU models: override the librknnmrt.so location\n"
          "  --command-source NAME    gamepad (default) or udp (127.0.0.1, UDP_PORT in config/runner.h)\n"
          "  --height-mm MM           first height target for a height_input model (default: its neutral);\n"
          "                           then the gamepad D-pad, held, ramps it\n"
          "  --max-speed M/S          top speed forward and backward, instead of the one in config/limits.h: full\n"
          "                           stick = this speed. It can raise or lower it; the model's own range is ignored\n"
          "  --auto-init              turn torque on at startup and off on exit; the gamepad stop button\n"
          "                           leaves it on: the model stops and the joints hold their position\n"
          "  --no-lock-eeprom         skip the motor EEPROM lock on startup\n"
          "  --hold                   run the policy while sending hold commands\n"
          "  --wheels-only            hold the initial leg pose and send wheel actions\n"
          "  --no-log                 disable the per-cycle CSV log\n"
          "  --log-dir DIR            override the log_file directory\n"
          "  --log-input csv|bin      record the exact model input (default off)\n", out);
}

static bool select_mode(options_t *opt, run_mode_t mode)
{
    if (opt->mode != RUN)
        return false;
    opt->mode = mode;
    return true;
}

static bool step_count(const char *arg, size_t *value)
{
    char *end;
    errno = 0;
    unsigned long n = strtoul(arg, &end, 10);
    if (errno || end == arg || *end || n == 0 || n > 1000000)
        return false;
    *value = (size_t)n;
    return true;
}

static int options(int argc, char **argv, options_t *opt)
{
    enum { OPT_ROOT = 256, OPT_MODELS, OPT_TERMS, OPT_CHECK, OPT_MODEL_TEST, OPT_LOOP_TEST,
           OPT_LIBRARY, OPT_SOURCE, OPT_AUTO_INIT, OPT_GAINS, OPT_EEPROM, OPT_HOLD, OPT_WHEELS,
           OPT_NO_LOG, OPT_LOG_DIR, OPT_LOG_INPUT, OPT_IMU_TEST, OPT_IMU_LAYER, OPT_BENCH_CPU, OPT_HEIGHT, OPT_EXPERT,
           OPT_MAX_SPEED };
    const struct option flags[] = {
        {"model", required_argument, NULL, 'm'}, {"help", no_argument, NULL, 'h'},
        {"model-root", required_argument, NULL, OPT_ROOT}, {"models", no_argument, NULL, OPT_MODELS},
        {"terms", no_argument, NULL, OPT_TERMS}, {"check", no_argument, NULL, OPT_CHECK},
        {"model-test", no_argument, NULL, OPT_MODEL_TEST}, {"loop-test", no_argument, NULL, OPT_LOOP_TEST},
        {"imu-test", no_argument, NULL, OPT_IMU_TEST}, {"imu-layer", required_argument, NULL, OPT_IMU_LAYER},
        {"bench-cpu", required_argument, NULL, OPT_BENCH_CPU},
        {"library", required_argument, NULL, OPT_LIBRARY},
        {"expert", required_argument, NULL, OPT_EXPERT},
        {"command-source", required_argument, NULL, OPT_SOURCE},
        {"height-mm", required_argument, NULL, OPT_HEIGHT},
        {"max-speed", required_argument, NULL, OPT_MAX_SPEED},
        {"auto-init", no_argument, NULL, OPT_AUTO_INIT}, {"check-gains", no_argument, NULL, OPT_GAINS},
        {"no-lock-eeprom", no_argument, NULL, OPT_EEPROM}, {"hold", no_argument, NULL, OPT_HOLD},
        {"wheels-only", no_argument, NULL, OPT_WHEELS}, {"no-log", no_argument, NULL, OPT_NO_LOG},
        {"log-dir", required_argument, NULL, OPT_LOG_DIR}, {"log-input", required_argument, NULL, OPT_LOG_INPUT},
        {NULL, 0, NULL, 0}
    };
    const char *slash = strrchr(argv[0], '/');
    *opt = (options_t){.program = slash ? slash + 1 : argv[0],
                       .model = default_model, .device = UART_DEFAULT_DEVICE, .lock_eeprom = true,
                       .log = true, .expert = -1};
    bool valid = true;
    int flag;
    while (valid && (flag = getopt_long(argc, argv, "hm:", flags, NULL)) != -1) {
        switch (flag) {
        case 'm': opt->model = optarg; break;
        case 'h': usage(stdout, opt->program); return 1;
        case OPT_ROOT: opt->root = optarg; break;
        case OPT_MODELS: valid = select_mode(opt, MODELS); break;
        case OPT_TERMS: valid = select_mode(opt, TERMS); break;
        case OPT_CHECK: valid = select_mode(opt, CHECK); break;
        case OPT_MODEL_TEST: valid = select_mode(opt, MODEL_TEST); break;
        case OPT_LOOP_TEST: valid = select_mode(opt, LOOP_TEST); break;
        case OPT_IMU_TEST: valid = select_mode(opt, IMU_TEST); break;
        case OPT_BENCH_CPU: {
            char *end;
            errno = 0;
            opt->bench_seconds = strtod(optarg, &end);
            valid = !errno && end != optarg && !*end && isfinite(opt->bench_seconds) && opt->bench_seconds >= 0;
            if (!valid)
                fputs("--bench-cpu requires a finite, nonnegative number of seconds\n", stderr);
            break;
        }
        case OPT_IMU_LAYER:
            valid = strcmp(optarg, "dma") == 0;
            break;
        case OPT_LIBRARY: opt->library = optarg; break;
        case OPT_EXPERT:
            opt->expert = strcmp(optarg, "motion") == 0 ? POLICY_NPU_MOTION :
                          strcmp(optarg, "recovery") == 0 ? POLICY_NPU_RECOVERY : POLICY_NPU_MULTI;
            valid = opt->expert != POLICY_NPU_MULTI || strcmp(optarg, "multi") == 0;
            if (!valid)
                fputs("--expert is multi, motion or recovery\n", stderr);
            break;
        case OPT_SOURCE:
            opt->udp = strcmp(optarg, "udp") == 0;
            valid = opt->udp || strcmp(optarg, "gamepad") == 0;
            break;
        case OPT_HEIGHT: {
            char *end;
            opt->height_mm = strtod(optarg, &end);
            valid = end != optarg && !*end && isfinite(opt->height_mm) && opt->height_mm > 0;
            break;
        }
        case OPT_MAX_SPEED: {
            char *end;
            opt->max_speed = strtod(optarg, &end);
            valid = end != optarg && !*end && isfinite(opt->max_speed) && opt->max_speed > 0;
            if (!valid)
                fputs("--max-speed requires a positive number of m/s\n", stderr);
            break;
        }
        case OPT_AUTO_INIT: opt->auto_init = true; break;
        case OPT_GAINS: break; /* gains are always set and verified; kept so old commands still parse */
        case OPT_EEPROM: opt->lock_eeprom = false; break;
        case OPT_HOLD: opt->hold = true; break;
        case OPT_WHEELS: opt->wheels_only = true; break;
        case OPT_NO_LOG: opt->log = false; break;
        case OPT_LOG_DIR: opt->log_dir = optarg; break;
        case OPT_LOG_INPUT:
            if (strcmp(optarg, "csv") == 0)
                opt->log_input = LOG_INPUT_CSV;
            else if (strcmp(optarg, "bin") == 0)
                opt->log_input = LOG_INPUT_BINARY;
            else
                valid = false;
            break;
        default: valid = false; break;
        }
    }
    if (opt->mode == MODEL_TEST || opt->mode == LOOP_TEST || opt->mode == IMU_TEST) {
        opt->steps = opt->mode == MODEL_TEST ? 300 : 1000;
        if (optind < argc)
            valid = step_count(argv[optind++], &opt->steps) && valid;
    }
    if ((opt->mode == RUN || opt->mode == LOOP_TEST) && optind < argc)
        opt->device = argv[optind++];
    if (valid && opt->bench_seconds > 0 && opt->mode != RUN && opt->mode != MODEL_TEST && opt->mode != LOOP_TEST) {
        fputs("--bench-cpu needs a policy run, --model-test, or --loop-test\n", stderr);
        valid = false;
    }
    if (!valid || optind != argc || (opt->hold && opt->wheels_only)) {
        usage(stderr, opt->program);
        return -1;
    }
    return 0;
}

int run_policy_main(int argc, char **argv)
{
    options_t opt;
    int parsed = options(argc, argv, &opt);
    if (parsed)
        return parsed < 0 ? 2 : 0;
    if (opt.mode == TERMS) {
        puts("Observation terms in policy.json:");
        for (size_t i = 0; i < OBS_TERM_COUNT; ++i) {
            const obs_definition_t *term = POLICY_TERMS + i;
            printf("  %-24s", term->name);
            if (i == OBS_CONSTANT)
                fputs("fixed values: \"value\": number or list", stdout);
            else if (term->width)
                printf("%zu values", term->width);
            else
                fputs("one value per action", stdout);
            if (i == OBS_LAST_RAW)
                fputs(", the network output before the clip (last_action: after it)", stdout);
            else if (i == OBS_JOINT_POS)
                fputs(", ref is default_pose or a hip/knee angle pair", stdout);
            else if (i == OBS_PITCH_ERROR || i == OBS_HIP_ERROR || i == OBS_KNEE_ERROR)
                fputs(", requires ref_rad or ref_deg", stdout);
            else if (i == OBS_HEIGHT)
                fputs(", requires value in meters and accepts a range", stdout);
            else if (i == OBS_LAST_WHEEL_HIP_FILTERED)
                fputs(", filter states of actions 0-3 (wheels, hips) only", stdout);
            else if (i == OBS_LAST_KNEE_FILTERED)
                fputs(", filter states of actions 4-5 (knees); last term of obs layout compact132", stdout);
            else if (i == OBS_HEIGHT_INPUT)
                fputs(", live: (slewed mm - neutral_mm) / scale_mm; needs neutral_mm scale_mm;"
                      " usually in obs.context", stdout);
            if (term->needs & OBS_NEEDS_COMMAND)
                fputs(", requires command ranges", stdout);
            if (term->needs & OBS_NEEDS_FILTER)
                fputs(", requires an action filter", stdout);
            putchar('\n');
        }
        puts("Every term also takes \"select\": [indices or column names] (which values, in this order), "
             "\"clip\": [lo, hi] and \"scale\": number or list, applied in this order.");
        return 0;
    }

    char here[PATH_MAX], sibling[PATH_MAX], path[PATH_MAX], log_folder[PATH_MAX];
    home_folder(here);
    int n = snprintf(sibling, sizeof(sibling), "%s/../rv1106", here);
    bool have_sibling = n >= 0 && n < (int)sizeof(sibling) && access(sibling, R_OK | X_OK) == 0;
    if (opt.mode == MODELS) {
        const char *root = opt.root ? opt.root : here;
        printf("policy files under %s\n", root);
        list_tree(root, root, 0, false);
        if (!opt.root && have_sibling) {
            printf("policy files under %s\n", sibling);
            list_tree(sibling, sibling, 0, false);
        }
        return 0;
    }
    if (policy_resolve(opt.model, opt.root ? opt.root : here, path) != 0 &&
        (opt.root || !have_sibling || policy_resolve(opt.model, sibling, path) != 0)) {
        fprintf(stderr, "cannot find model %s as a policy file or a folder containing policy.json\n", opt.model);
        return 1;
    }
    if (!opt.log_dir) {
        n = snprintf(log_folder, sizeof(log_folder), "%s/log_file", here);
        if (n < 0 || n >= (int)sizeof(log_folder)) {
            fputs("log directory path is too long\n", stderr);
            return 1;
        }
        opt.log_dir = log_folder;
    }
    policy_config_t cfg;
    char error[POLICY_ERROR_SIZE];
    if (policy_config_load(&cfg, path, error) != 0) {
        fprintf(stderr, "%s: %s\n", path, error);
        return 1;
    }
    /* every command (gamepad, UDP, command hook) and the model use these */
    cfg.limits = default_limits;
    if (opt.max_speed > 0)
        cfg.limits.vx = opt.max_speed;
    if (opt.max_speed > 0 && !cfg.commands)
        fputs("--max-speed does nothing: this model takes no velocity command\n", stderr);

    if (opt.expert >= 0 && !cfg.npu) {
        fputs("--expert is only for policy.json type npu_multi\n", stderr);
        policy_config_free(&cfg);
        return 1;
    }
    if (cfg.npu && policy_npu_select(&cfg, opt.expert < 0 ? POLICY_NPU_MULTI : opt.expert, error) != 0) {
        fprintf(stderr, "%s: %s\n", path, error);
        policy_config_free(&cfg);
        return 1;
    }
    /* The RV1106 shares one NPU. A single YOLO job can hold it longer than a control cycle. */
    if (opt.mode == RUN && (cfg.rknn || cfg.npu) && (command_hook || getenv("RV1106_CAMERA_YOLO_ACTIVE"))) {
        fputs("Camera YOLO shares the NPU and can miss live policy deadlines. "
              "Use a CPU model, a separate camera preview or no YOLO with this NPU policy.\n", stderr);
        policy_config_free(&cfg);
        return 1;
    }

    struct sigaction action = {.sa_handler = stop};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, NULL) != 0 || sigaction(SIGTERM, &action, NULL) != 0) {
        perror("install stop handlers");
        policy_config_free(&cfg);
        return 1;
    }

    int result = 0;
    settings(&cfg);
    if (opt.mode == CHECK) {
        runner_t runner;
        if (runner_open(&runner, &cfg, opt.library) != 0) {
            fprintf(stderr, "%s\n", runner.error);
            result = -1;
        } else {
            puts(runner.description);
            result = check_replay(&runner);
        }
        runner_close(&runner);
    } else if (opt.mode == IMU_TEST) {
        scheduling();
        result = imu_test(&cfg, &opt);
    } else if ((opt.mode == RUN || opt.mode == LOOP_TEST) && cfg.period <= .002) {
        fputs("hardware control needs a period longer than the 2 ms reserved after feedback\n", stderr);
        result = -1;
    } else {
        if (opt.mode == RUN || opt.mode == LOOP_TEST || cfg.cpu || cfg.npu)
            scheduling();
        runner_t runner;
        if (runner_open(&runner, &cfg, opt.library) != 0) {
            fprintf(stderr, "policy backend: %s\n", runner.error);
            result = -1;
        } else if ((cfg.needs & OBS_NEEDS_HEIGHT) && opt.height_mm &&
                   (opt.height_mm < cfg.height.min_mm || opt.height_mm > cfg.height.max_mm)) {
            fprintf(stderr, "--height-mm %.6g is outside %.6g..%.6g mm\n", opt.height_mm,
                    cfg.height.min_mm, cfg.height.max_mm);
            result = -1;
        } else {
            runner.obs.height_target_mm = opt.height_mm;   /* --model-test; a run takes it from the receiver */
            puts(runner.description);
            cpu_bench_t bench;
            if (cpu_bench_open(&bench, opt.bench_seconds, cfg.lqr ? "lqr" : cfg.cpu ? "cpu" : "npu") != 0) {
                perror("open CPU benchmark CSV");
                cpu_bench_close(&bench);
                result = -1;
            } else if (opt.mode == MODEL_TEST) {
                result = model_test(&runner, opt.steps, opt.device, &bench);
            } else {
                result = hardware(&runner, &opt, opt.log_dir, &bench);
                if (cpu_bench_close(&bench) != 0)
                    result = -1;
            }
        }
        runner_close(&runner);
    }
    policy_config_free(&cfg);
    return result == 0 ? 0 : 1;
}
