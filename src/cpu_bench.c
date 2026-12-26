#define _GNU_SOURCE
#include "cpu_bench.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define BENCH_DIR "/root/rv1106_c/log_bench_cpu"
#define SAMPLE_PERIOD 0.05

static double clock_seconds(clockid_t clock)
{
    struct timespec now;
    if (clock_gettime(clock, &now) != 0)
        return NAN;
    return now.tv_sec + now.tv_nsec * 1e-9;
}

static int read_sample(int fd, cpu_bench_sample_t *sample)
{
    char line[256];
    ssize_t length;
    do {
        length = pread(fd, line, sizeof(line) - 1, 0);
    } while (length < 0 && errno == EINTR);
    if (length < 0)
        return -1;
    line[length] = '\0';
    unsigned long long ticks[8] = {0};
    if (sscanf(line, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", ticks, ticks + 1, ticks + 2,
               ticks + 3, ticks + 4, ticks + 5, ticks + 6, ticks + 7) < 4) {
        errno = EIO;
        return -1;
    }
    /* Guest time is already in user/nice. I/O wait counts as idle. */
    sample->total = 0;
    for (size_t i = 0; i < sizeof(ticks) / sizeof(ticks[0]); ++i)
        sample->total += ticks[i];
    sample->idle = ticks[3] + ticks[4];
    sample->process = clock_seconds(CLOCK_PROCESS_CPUTIME_ID);
    sample->wall = clock_seconds(CLOCK_MONOTONIC);
    return isfinite(sample->process) && isfinite(sample->wall) ? 0 : -1;
}

static int write_sample(cpu_bench_t *bench, double start)
{
    cpu_bench_sample_t sample;
    if (read_sample(bench->stat_fd, &sample) < 0)
        return -1;
    cpu_bench_sample_t previous = bench->previous;
    double interval = sample.wall - previous.wall;
    if (interval <= 0)
        return 0;
    double policy_cpu = 100 * (sample.process - previous.process) / interval;
    char system_cpu[16] = "";
    if (sample.total > previous.total) {
        uint64_t total = sample.total - previous.total;
        uint64_t idle = sample.idle >= previous.idle ? sample.idle - previous.idle : 0;
        snprintf(system_cpu, sizeof(system_cpu), "%.3f", idle < total ? 100.0 * (total - idle) / total : 0.0);
    }
    if (fprintf(bench->csv, "%.6f,%.6f,%s,%.3f\n", sample.wall - start, interval, system_cpu, policy_cpu) < 0)
        return -1;
    bench->previous = sample;
    ++bench->rows;
    return 0;
}

static void *sample_cpu(void *context)
{
    cpu_bench_t *bench = context;
    double start = bench->previous.wall;
    double next = start + SAMPLE_PERIOD;
    struct pollfd wake = {.fd = bench->wake[0], .events = POLLIN};
    for (;;) {
        double due = fmin(next, bench->deadline);
        double now = clock_seconds(CLOCK_MONOTONIC);
        int ready = poll(&wake, 1, (int)ceil(1000 * fmax(0, due - now)));
        if (ready < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        now = clock_seconds(CLOCK_MONOTONIC);
        if (!ready && now < due)
            continue;
        /* Capture an early stop without adding a duplicate row near a scheduled sample. */
        if ((!bench->rows || now - bench->previous.wall >= .001) && write_sample(bench, start) < 0)
            break;
        if (ready || now >= bench->deadline)
            return NULL;
        next = start + (floor((now - start) / SAMPLE_PERIOD) + 1) * SAMPLE_PERIOD;
        if (next <= now)
            next = now + SAMPLE_PERIOD;
    }
    bench->error = errno ? errno : EIO;
    return NULL;
}

int cpu_bench_open(cpu_bench_t *bench, double seconds, const char *backend)
{
    *bench = (cpu_bench_t){.seconds = seconds, .deadline = INFINITY, .stat_fd = -1, .wake = {-1, -1}};
    if (seconds == 0)
        return 0;
    if (mkdir(BENCH_DIR, 0755) < 0 && errno != EEXIST)
        return -1;
    bench->stat_fd = open("/proc/stat", O_RDONLY | O_CLOEXEC);
    if (bench->stat_fd < 0 || pipe2(bench->wake, O_CLOEXEC) < 0)
        return -1;
    char path[PATH_MAX];
    snprintf(path, sizeof(path), BENCH_DIR "/%s_%lld_XXXXXX.csv", backend, (long long)time(NULL));
    int fd = mkstemps(path, 4);
    if (fd < 0)
        return -1;
    snprintf(bench->path, sizeof(bench->path), "%s", path);
    bench->csv = fdopen(fd, "w");
    if (!bench->csv) {
        int error = errno;
        close(fd);
        errno = error;
        return -1;
    }
    return fputs("elapsed_s,interval_s,system_cpu_pct,policy_cpu_pct\n", bench->csv) < 0 ? -1 : 0;
}

int cpu_bench_start(cpu_bench_t *bench)
{
    if (!bench->seconds)
        return 0;
    pthread_attr_t attr;
    int error = pthread_attr_init(&attr);
    if (!error) {
        /* Keep procfs reads and CSV writes out of the real-time policy thread. */
        error = pthread_attr_setinheritsched(&attr, PTHREAD_EXPLICIT_SCHED);
        if (!error)
            error = pthread_attr_setschedpolicy(&attr, SCHED_OTHER);
        if (!error && read_sample(bench->stat_fd, &bench->previous) < 0)
            error = errno ? errno : EIO;
        if (!error) {
            bench->deadline = bench->previous.wall + bench->seconds;
            error = pthread_create(&bench->thread, &attr, sample_cpu, bench);
        }
        pthread_attr_destroy(&attr);
    }
    if (error) {
        errno = error;
        perror("start CPU benchmark");
        return -1;
    }
    bench->started = true;
    printf("CPU benchmark: %.9g s at 20 Hz, %s\n", bench->seconds, bench->path);
    return 0;
}

void cpu_bench_stop(cpu_bench_t *bench)
{
    if (bench->wake[1] >= 0) {
        close(bench->wake[1]);
        bench->wake[1] = -1;
    }
}

int cpu_bench_close(cpu_bench_t *bench)
{
    cpu_bench_stop(bench);
    if (bench->started)
        pthread_join(bench->thread, NULL);
    if (bench->stat_fd >= 0)
        close(bench->stat_fd);
    if (bench->wake[0] >= 0)
        close(bench->wake[0]);
    if (bench->csv && fclose(bench->csv) != 0 && !bench->error)
        bench->error = errno;
    if (bench->started)
        printf("CPU benchmark CSV: %s (%zu samples)\n", bench->path, bench->rows);
    else if (bench->path[0])
        unlink(bench->path);
    if (bench->error) {
        errno = bench->error;
        perror("record CPU benchmark");
        return -1;
    }
    return 0;
}
