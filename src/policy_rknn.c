#include "policy_rknn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef POLICY_STATIC_RKNN
#include "elf_loader.h"
#include "uclibc_compat.h"
#else
#include <dlfcn.h>
#endif

/* MLP subset of the librknnmrt ABI used by rknn_model.py. Do not change the
 * fields or their order independently of the runtime's tensor attributes. */
typedef uintptr_t rknn_context_t;
enum {
    QUERY_IO = 0, QUERY_INPUT = 1, QUERY_OUTPUT = 2, QUERY_VERSION = 5,
    QUERY_NATIVE_INPUT = 8, QUERY_NATIVE_OUTPUT = 9,
    TENSOR_NHWC = 1, TENSOR_NC1HWC2 = 2, TENSOR_INT16 = 4,
    QNT_NONE = 0, QNT_DFP = 1, QNT_AFFINE = 2, SYNC_TO_NPU = 1, SYNC_FROM_NPU = 2
};

typedef struct {
    uint32_t index, n_dims, dims[16];
    char name[256];
    uint32_t n_elems, size;
    int format, type, quantization;
    int8_t fractional_bits;
    int32_t zero;
    float scale;
    uint32_t w_stride, size_with_stride;
    uint8_t pass_through;
    uint32_t h_stride;
} rknn_attr_t;

typedef struct {
    void *address;
    uint64_t physical_address;
    int32_t fd, offset;
    uint32_t size, flags;
    void *private_data;
} rknn_mem_t;

_Static_assert(sizeof(rknn_attr_t) == 376 && offsetof(rknn_attr_t, scale) == 356,
               "RKNN tensor attribute ABI");

typedef struct {
    rknn_mem_t *mem;
    rknn_attr_t logical, native;
    double scale;
    int32_t zero;
} tensor_t;

struct policy_rknn {
#ifdef POLICY_STATIC_RKNN
    elf_lib_t library;
#else
    void *library;
#endif
    rknn_context_t context;
    bool initialized;
    void *binary;
    char api[256], driver[256];
    tensor_t input, output;
    int (*init)(rknn_context_t *, void *, uint32_t, uint32_t, void *);
    int (*query)(rknn_context_t, int, void *, uint32_t);
    rknn_mem_t *(*create_mem)(rknn_context_t, uint32_t);
    int (*set_io_mem)(rknn_context_t, rknn_mem_t *, rknn_attr_t *);
    int (*mem_sync)(rknn_context_t, rknn_mem_t *, int);
    int (*run)(rknn_context_t, void *);
    int (*destroy_mem)(rknn_context_t, rknn_mem_t *);
    int (*destroy)(rknn_context_t);
};

static bool load_library(policy_rknn_t *model, const char *path, char *error)
{
#ifdef POLICY_STATIC_RKNN
    return elf_load(&model->library, path, UCLIBC_IMPORTS, UCLIBC_IMPORT_COUNT,
                    error, POLICY_ERROR_SIZE) == 0;
#else
    model->library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!model->library)
        snprintf(error, POLICY_ERROR_SIZE, "%s", dlerror());
    return model->library != NULL;
#endif
}

static void *symbol(const policy_rknn_t *model, const char *name)
{
#ifdef POLICY_STATIC_RKNN
    return elf_symbol(&model->library, name);
#else
    return dlsym(model->library, name);
#endif
}

static bool load_api(policy_rknn_t *model, const char *library, char *error)
{
    const char *paths[] = {"/oem/usr/lib/librknnmrt.so", "/usr/lib/librknnmrt.so", "librknnmrt.so"};
    if (library) {
        if (!load_library(model, library, error))
            return false;
    } else {
        bool found = false;
        char reason[POLICY_ERROR_SIZE];
        error[0] = 0;
        for (size_t i = 0; i < sizeof(paths) / sizeof(*paths); ++i) {
            if (load_library(model, paths[i], reason)) {
                found = true;
                break;
            }
            size_t used = strlen(error);
            snprintf(error + used, POLICY_ERROR_SIZE - used, "%s%.150s", used ? "; " : "", reason);
        }
        if (!found)
            return false;
    }
#define LOAD(name) do { \
        model->name = (__typeof__(model->name))symbol(model, "rknn_" #name); \
        if (!model->name) { \
            snprintf(error, POLICY_ERROR_SIZE, "RKNN runtime does not export rknn_" #name); \
            return false; \
        } \
    } while (0)
    LOAD(init);
    LOAD(query);
    LOAD(create_mem);
    LOAD(set_io_mem);
    LOAD(mem_sync);
    LOAD(run);
    LOAD(destroy_mem);
    LOAD(destroy);
#undef LOAD
    return true;
}

static bool success(int result, const char *operation, char *error)
{
    if (result == 0)
        return true;
    snprintf(error, POLICY_ERROR_SIZE, "%s failed (%d)", operation, result);
    return false;
}

static bool tensor(policy_rknn_t *m, tensor_t *t, bool input, size_t expected, char *error)
{
    rknn_attr_t *a = &t->native;
    unsigned logical = input ? QUERY_INPUT : QUERY_OUTPUT;
    unsigned native = input ? QUERY_NATIVE_INPUT : QUERY_NATIVE_OUTPUT;
    if (!success(m->query(m->context, logical, &t->logical, sizeof(t->logical)), "query logical tensor", error) ||
        !success(m->query(m->context, native, a, sizeof(*a)), "query native tensor", error))
        return false;
    bool spatial = (a->format == TENSOR_NC1HWC2 && a->n_dims == 5 && (a->dims[2] != 1 || a->dims[3] != 1)) ||
                   (a->format == TENSOR_NHWC && a->n_dims == 4 && (a->dims[1] != 1 || a->dims[2] != 1));
    uint32_t bytes = a->size_with_stride ? a->size_with_stride : a->size;
    if (t->logical.n_elems != expected || a->n_elems < expected || a->type != TENSOR_INT16 ||
        spatial || a->n_dims > 16 || t->logical.n_dims > 16 || bytes / sizeof(int16_t) < expected) {
        snprintf(error, POLICY_ERROR_SIZE,
                 "RKNN %s requires %zu contiguous int16 values (runtime reports %u logical, %u native; type %d)",
                 input ? "input" : "output", expected, t->logical.n_elems, a->n_elems, a->type);
        return false;
    }
    if (a->quantization == QNT_DFP)
        t->scale = ldexp(1, -(int)a->fractional_bits);
    else if (a->quantization == QNT_AFFINE) {
        t->scale = a->scale;
        t->zero = a->zero;
    } else if (a->quantization == QNT_NONE)
        t->scale = 1;
    if (!isfinite(t->scale) || t->scale <= 0) {
        snprintf(error, POLICY_ERROR_SIZE, "invalid RKNN tensor quantization");
        return false;
    }
    t->mem = m->create_mem(m->context, bytes);
    if (!t->mem || !t->mem->address || t->mem->size < bytes) {
        snprintf(error, POLICY_ERROR_SIZE, "rknn_create_mem failed for %s", input ? "input" : "output");
        return false;
    }
    if (input)
        memset(t->mem->address, 0, bytes);
    a->pass_through = 1;
    return success(m->set_io_mem(m->context, t->mem, a), "rknn_set_io_mem", error);
}

static bool model_init(policy_rknn_t *model, const policy_config_t *cfg, char *error)
{
    FILE *f = fopen(cfg->model_path, "rb");
    if (!f) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot open RKNN model %.400s", cfg->model_path);
        return false;
    }
    long length = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (length > 0 && (unsigned long)length <= UINT32_MAX && fseek(f, 0, SEEK_SET) == 0)
        model->binary = malloc((size_t)length);
    bool read_ok = model->binary && fread(model->binary, 1, (size_t)length, f) == (size_t)length;
    fclose(f);
    if (!read_ok) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot read RKNN model %.400s", cfg->model_path);
        return false;
    }
    if (!success(model->init(&model->context, model->binary, (uint32_t)length, 0, NULL), "rknn_init", error))
        return false;
    model->initialized = true;
    uint32_t counts[2] = {0};
    char version[512] = {0};
    if (!success(model->query(model->context, QUERY_VERSION, version, sizeof(version)), "query SDK version", error) ||
        !success(model->query(model->context, QUERY_IO, counts, sizeof(counts)), "query RKNN I/O", error))
        return false;
    snprintf(model->api, sizeof(model->api), "%.255s", version);
    snprintf(model->driver, sizeof(model->driver), "%.255s", version + 256);
    if (counts[0] != 1 || counts[1] != 1) {
        snprintf(error, POLICY_ERROR_SIZE, "MLP expects one RKNN input and output (got %u and %u)",
                 counts[0], counts[1]);
        return false;
    }
    return tensor(model, &model->input, true, cfg->n_obs, error) &&
           tensor(model, &model->output, false, cfg->n_actions, error);
}

policy_rknn_t *policy_rknn_open(const policy_config_t *cfg, const char *library, char error[POLICY_ERROR_SIZE])
{
    policy_rknn_t *model = calloc(1, sizeof(*model));
    if (!model) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot allocate RKNN model");
        return NULL;
    }
    if (load_api(model, library, error) && model_init(model, cfg, error))
        return model;
    policy_rknn_close(model);
    return NULL;
}

void policy_rknn_close(policy_rknn_t *model)
{
    if (!model)
        return;
    if (model->initialized) {
        if (model->input.mem)
            model->destroy_mem(model->context, model->input.mem);
        if (model->output.mem)
            model->destroy_mem(model->context, model->output.mem);
        model->destroy(model->context);
    }
#ifdef POLICY_STATIC_RKNN
    elf_unload(&model->library);
#else
    if (model->library)
        dlclose(model->library);
#endif
    free(model->binary);
    free(model);
}

void policy_rknn_describe(const policy_rknn_t *m, char *text, size_t size)
{
    snprintf(text, size, "RKNN API %.60s driver %.60s; %u int16 (scale %.9g, zp %d) -> %u int16 (scale %.9g, zp %d)",
             m->api, m->driver, m->input.logical.n_elems, m->input.scale, m->input.zero,
             m->output.logical.n_elems, m->output.scale, m->output.zero);
}

int16_t *policy_rknn_input(policy_rknn_t *model, double *scale, int32_t *zero)
{
    *scale = model->input.scale;
    *zero = model->input.zero;
    return model->input.mem->address;
}

const int16_t *policy_rknn_output(const policy_rknn_t *model, double *scale, int32_t *zero)
{
    *scale = model->output.scale;
    *zero = model->output.zero;
    return model->output.mem->address;
}

static double rknn_clock(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

int policy_rknn_run(policy_rknn_t *m, char error[POLICY_ERROR_SIZE], double phases[3])
{
    double start = phases ? rknn_clock() : 0;
    if (!success(m->mem_sync(m->context, m->input.mem, SYNC_TO_NPU), "rknn_mem_sync input", error))
        return -1;
    double synced = phases ? rknn_clock() : 0;
    if (!success(m->run(m->context, NULL), "rknn_run", error))
        return -1;
    double inferred = phases ? rknn_clock() : 0;
    if (!success(m->mem_sync(m->context, m->output.mem, SYNC_FROM_NPU), "rknn_mem_sync output", error))
        return -1;
    if (phases) {
        phases[0] = synced - start;
        phases[1] = inferred - synced;
        phases[2] = rknn_clock() - inferred;
    }
    return 0;
}
