#ifndef CPU_BENCH_H
#define CPU_BENCH_H

#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    double wall, process;
    uint64_t total, idle;
} cpu_bench_sample_t;

typedef struct {
    double seconds, deadline;
    FILE *csv;
    char path[PATH_MAX];
    int stat_fd, wake[2], error;
    pthread_t thread;
    bool started;
    size_t rows;
    cpu_bench_sample_t previous;
} cpu_bench_t;

int cpu_bench_open(cpu_bench_t *bench, double seconds, const char *backend);
int cpu_bench_start(cpu_bench_t *bench);
void cpu_bench_stop(cpu_bench_t *bench);
int cpu_bench_close(cpu_bench_t *bench);

#endif
