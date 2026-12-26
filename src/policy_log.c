#include "policy_log.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static unsigned long next_log_index(const char *folder)
{
    DIR *dir = opendir(folder);
    if (!dir)
        return 1;
    unsigned long max = 0;
    struct dirent *item;
    while ((item = readdir(dir))) {
        if (strncmp(item->d_name, "test_", 5) != 0 ||
            item->d_name[5] < '0' || item->d_name[5] > '9')
            continue;
        char *end;
        unsigned long index = strtoul(item->d_name + 5, &end, 10);
        if (index > max && (strcmp(end, ".csv") == 0 || strcmp(end, "_obs.f32") == 0))
            max = index;
    }
    closedir(dir);
    return max + 1;
}

static FILE *new_file(const char *path, bool binary)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0)
        return NULL;
    FILE *file = fdopen(fd, binary ? "wb" : "w");
    if (!file) {
        int saved = errno;
        close(fd);
        unlink(path);
        errno = saved;
    }
    return file;
}

static void stop_log(policy_log_t *log)
{
    fprintf(stderr, "log stopped after %zu rows: %s\n", log->rows, strerror(errno));
    policy_log_close(log);
}

void policy_log_open(policy_log_t *log, const char *folder, const policy_config_t *cfg,
                     policy_log_input_t input, const policy_lqr_t *lqr, const char *model,
                     const char *imu, const char *source, const char *program)
{
    *log = (policy_log_t){.cfg = cfg, .input = input};
    if (mkdir(folder, 0755) != 0 && errno != EEXIST) {
        stop_log(log);
        return;
    }
    char binary_path[PATH_MAX];
    for (unsigned long n = next_log_index(folder);; ++n) {
        int len = snprintf(log->path, sizeof(log->path), "%s/test_%lu.csv", folder, n);
        if (n == 0 || len < 0 || len >= (int)sizeof(log->path)) {
            errno = ENAMETOOLONG;
            stop_log(log);
            return;
        }
        log->csv = new_file(log->path, false);
        if (log->csv)
            break;
        if (errno != EEXIST) {
            stop_log(log);
            return;
        }
    }

    if (input == LOG_INPUT_BINARY) {
        size_t stem = strlen(log->path) - 4;
        int n = snprintf(binary_path, sizeof(binary_path), "%.*s_obs.f32", (int)stem, log->path);
        if (n < 0 || n >= (int)sizeof(binary_path)) {
            errno = ENAMETOOLONG;
        } else {
            log->binary = new_file(binary_path, true);
            if (log->binary)
                log->binary_row = malloc((cfg->n_obs + 1) * sizeof(float));
        }
        if (!log->binary || !log->binary_row) {
            bool created_binary = log->binary != NULL;
            stop_log(log);
            unlink(log->path);
            if (created_binary)
                unlink(binary_path);
            return;
        }
    }

    time_t now = time(NULL);
    struct tm local;
    char started[40] = "";
    if (localtime_r(&now, &local))
        strftime(started, sizeof(started), "%Y-%m-%d %H:%M:%S", &local);
    FILE *f = log->csv;
    fprintf(f, "# started: %s\n# program: %s\n# policy_file: %s\n# policy: %s %s\n",
            started, program, cfg->path,
            cfg->lqr ? "lqr" : cfg->cpu ? "cpu" : cfg->npu ? "npu_multi" : "rknn", cfg->model_path);
    fprintf(f, "# rate_hz: %.9g\n# obs: %zu values x %zu frames + %zu context = %zu\n"
               "# IMU_FILTER: %s\n# %s: %s\n# COMMAND_SOURCE: %s\n"
               "# default_pose: hip %.9g knee %.9g rad from homing\n",
            cfg->rate, cfg->n_frame, cfg->history, cfg->n_context, cfg->n_obs, imu, cfg->cpu ? "CPU_IO" : "NPU_IO",
            model, source, cfg->pose[0], cfg->pose[2]);
    if (log->binary)
        fprintf(f, "# input_file: %s (float32 rows of %zu: step, obs[%zu])\n",
                strrchr(binary_path, '/') + 1, cfg->n_obs + 1, cfg->n_obs);

    fputs("t,step,fb_ok,sent", f);
    for (size_t i = 0; i < ESP_FEEDBACK_COUNT; ++i)
        fprintf(f, ",fb_%s", ESP_FEEDBACK_NAMES[i]);
    for (size_t i = 0; i < cfg->n_values; ++i) {
        char column[64];
        policy_obs_columns(cfg, i, column, sizeof(column));
        fprintf(f, ",obs_%s", column);
    }
    for (size_t i = 0; i < cfg->n_actions; ++i)
        fprintf(f, ",a%zu", i);
    for (size_t i = 0; i < cfg->n_actions; ++i)
        fprintf(f, ",af%zu", i);
    for (size_t i = 0; i < ESP_ACTION_COUNT; ++i)
        fprintf(f, ",esp_%s", ESP_ACTION_NAMES[i]);
    if (lqr) {
        policy_lqr_status_t status;
        policy_lqr_status(lqr, &status);
        fputs(",lqr_mode,lqr_blend,lqr_dir,lqr_pitch_est", f);
        if (status.motion)
            fputs(",lqr_motion,lqr_v_ref,lqr_w_ref", f);
    }
    if (input == LOG_INPUT_CSV)
        for (size_t i = 0; i < cfg->n_obs; ++i)
            fprintf(f, ",in_%zu", i);
    fputc('\n', f);
    log->flush_every = (size_t)fmax(1, nearbyint(cfg->rate));
    if (ferror(f) || fflush(f) != 0)
        stop_log(log);
    else
        printf("logging to %s%s\n", log->path, log->binary ? " with binary model inputs" : "");
}

static double input_at(const double *frame, const int16_t *raw, double scale, int32_t zero,
                       const float *float_input, size_t i)
{
    if (float_input)
        return float_input[i];
    return raw ? ((double)raw[i] - zero) * scale : frame[i];
}

static void log_values(FILE *file, const double *values, size_t count)
{
    size_t i = 0;
    for (; count - i >= 4; i += 4)
        fprintf(file, ",%.6g,%.6g,%.6g,%.6g", values[i], values[i + 1], values[i + 2], values[i + 3]);
    for (; i < count; ++i)
        fprintf(file, ",%.6g", values[i]);
}

void policy_log_cycle(policy_log_t *log, double time, size_t step, bool fb_ok, const char *sent,
                      const int16_t *feedback, const double *frame, const double *action,
                      const double *smoothed, const int16_t *motor, const int16_t *raw_input,
                      double scale, int32_t zero, const float *float_input, const policy_lqr_t *lqr)
{
    if (!log->csv)
        return;
    FILE *f = log->csv;
    const policy_config_t *cfg = log->cfg;
    fprintf(f, "%.4f,%zu,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", time, step, fb_ok, sent,
            feedback[0], feedback[1], feedback[2], feedback[3], feedback[4], feedback[5],
            feedback[6], feedback[7], feedback[8], feedback[9]);
    log_values(f, frame, cfg->n_values);
    log_values(f, action, cfg->n_actions);
    log_values(f, smoothed, cfg->n_actions);
    fprintf(f, ",%d,%d,%d,%d,%d,%d", motor[0], motor[1], motor[2], motor[3], motor[4], motor[5]);
    if (lqr) {
        policy_lqr_status_t status;
        policy_lqr_status(lqr, &status);
        fprintf(f, ",%d,%.4f,%d,%.6g", status.mode, status.blend, status.direction, status.pitch);
        if (status.motion)
            fprintf(f, ",%d,%.4f,%.4f", status.active, status.velocity[0], status.velocity[1]);
    }
    if (log->input == LOG_INPUT_CSV) {
        size_t i = 0;
        for (; cfg->n_obs - i >= 4; i += 4)
            fprintf(f, ",%.5g,%.5g,%.5g,%.5g", input_at(frame, raw_input, scale, zero, float_input, i),
                    input_at(frame, raw_input, scale, zero, float_input, i + 1),
                    input_at(frame, raw_input, scale, zero, float_input, i + 2),
                    input_at(frame, raw_input, scale, zero, float_input, i + 3));
        for (; i < cfg->n_obs; ++i)
            fprintf(f, ",%.5g", input_at(frame, raw_input, scale, zero, float_input, i));
    }
    fputc('\n', f);
    if (log->binary) {
        log->binary_row[0] = (float)step;
        for (size_t i = 0; i < cfg->n_obs; ++i)
            log->binary_row[i + 1] = (float)input_at(frame, raw_input, scale, zero, float_input, i);
        if (fwrite(log->binary_row, sizeof(float), cfg->n_obs + 1, log->binary) != cfg->n_obs + 1) {
            stop_log(log);
            return;
        }
    }
    ++log->rows;
    if (ferror(f) || (log->rows % log->flush_every == 0 &&
                      (fflush(f) != 0 || (log->binary && fflush(log->binary) != 0))))
        stop_log(log);
}

void policy_log_close(policy_log_t *log)
{
    if (log->csv && fclose(log->csv) != 0)
        perror("closing policy log");
    if (log->binary && fclose(log->binary) != 0)
        perror("closing policy input log");
    log->csv = log->binary = NULL;
    free(log->binary_row);
    log->binary_row = NULL;
}
