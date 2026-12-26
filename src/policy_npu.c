/* NPU backend of the split GRU folders ("npu_multi"). See policy_npu.h. */
#include "policy_npu.h"
#include "policy_cpu.h"
#include "policy_switch.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The part of the librknnmrt ABI used here, the same as in policy_rknn.c */
typedef uintptr_t rknn_context_t;
enum {
    QUERY_VERSION = 5, QUERY_NATIVE_INPUT = 8, QUERY_NATIVE_OUTPUT = 9,
    TENSOR_INT16 = 4, QNT_DFP = 1, SYNC_TO_NPU = 1, SYNC_FROM_NPU = 2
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

_Static_assert(sizeof(rknn_attr_t) == 376 && offsetof(rknn_attr_t, scale) == 356, "RKNN tensor attribute ABI");

enum { HIDDEN = 256, GATES = 3, MAX_TENSORS = 8, OBS = POLICY_MIX_OBS, ACTIONS = POLICY_SWITCH_ACTIONS };

typedef struct {
    rknn_context_t context;
    bool open;
    size_t inputs, tensors;                 /* tensors: the inputs, then the outputs */
    rknn_mem_t *mem[MAX_TENSORS];
    float scale[MAX_TENSORS];               /* value = int16 * scale */
} net_t;

typedef struct {                            /* npu_policy.bin after its 8-byte header, in file order */
    float params[sizeof(policy_switch_params_t) / sizeof(float)];
    float mean_scale[2][2][OBS];            /* per expert: mean, 1 / std */
    float selector_mean[SELECTOR_MIX_IN], selector_scale[SELECTOR_MIX_IN];
} npu_file_t;

struct policy_npu {
    void *library;
    int (*init)(rknn_context_t *, void *, uint32_t, uint32_t, void *);
    int (*query)(rknn_context_t, int, void *, uint32_t);
    rknn_mem_t *(*create_mem)(rknn_context_t, uint32_t);
    int (*set_io_mem)(rknn_context_t, rknn_mem_t *, rknn_attr_t *);
    int (*mem_sync)(rknn_context_t, rknn_mem_t *, int);
    int (*run)(rknn_context_t, void *);
    int (*destroy_mem)(rknn_context_t, rknn_mem_t *);
    int (*destroy)(rknn_context_t);

    policy_npu_expert_t expert;
    npu_file_t file;
    net_t gates[2], mlp[2], selector;       /* [POLICY_EXPERT_TERRAIN] = motion, [POLICY_EXPERT_RECOVERY] */
    float state[2][HIDDEN];
    policy_switch_t mix;                    /* multi only */
    bool quiet;                             /* no [SWITCH] lines */
    double *phases;                         /* of the current tick, or NULL */
    char *error;                            /* of the current call */
    bool failed;
    char version[512];
};

static const char *const EXPERT_FILES[2] = {"motion", "recovery"};

static double npu_clock(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---- opening ---------------------------------------------------------------------------------------------- */

static bool read_file(const policy_config_t *cfg, npu_file_t *data, char *error)
{
    char header[8];
    FILE *file = fopen(cfg->model_path, "rb");
    bool ok = file && fread(header, 1, sizeof(header), file) == sizeof(header) &&
              memcmp(header, "RBR1NPU\1", sizeof(header)) == 0 && fread(data, sizeof(*data), 1, file) == 1 &&
              fgetc(file) == EOF;
    if (file)
        fclose(file);
    const float *values = (const float *)data;
    for (size_t i = 0; ok && i < sizeof(*data) / sizeof(float); ++i)
        ok = isfinite(values[i]);
    policy_switch_t mix;
    ok = ok && policy_switch_init(&mix, data->params, sizeof(data->params) / sizeof(float));
    if (!ok)
        snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable NPU parameters %.400s", cfg->model_path);
    return ok;
}

int policy_npu_select(policy_config_t *cfg, policy_npu_expert_t expert, char error[POLICY_ERROR_SIZE])
{
    npu_file_t file;
    if (cfg->layout != POLICY_LAYOUT_KNEE109 || cfg->n_obs != OBS || cfg->n_actions != ACTIONS || cfg->rate != 100) {
        snprintf(error, POLICY_ERROR_SIZE, "npu_multi needs obs layout knee109, %d actions and 100 Hz", ACTIONS);
        return -1;
    }
    if (!read_file(cfg, &file, error))
        return -1;
    policy_switch_params_t p;
    memcpy(&p, file.params, sizeof(p));
    cfg->npu_expert = expert;
    /* the *_mlp.rknn outputs are made for -1 .. 1 (they saturate at 2), not for the wider leg clips of policy.json */
    for (size_t i = 0; i < ACTIONS; ++i) {
        cfg->clip_lo[i] = -1;
        cfg->clip_hi[i] = 1;
    }
    if (expert == POLICY_NPU_RECOVERY) {
        cfg->limits.vx = cfg->limits.wz = 0;    /* it only gets up */
        /* the keep limits and the fade of policy_gate_update */
        cfg->gate = (policy_odom_gate_t){true, p.gate.deg, p.gate.rate, 18, 1.5, .25, (unsigned)p.gate.ticks};
        const size_t columns[4] = {MIX_ODOM_X, MIX_ODOM_V, MIX_SIN_YAW, MIX_COS_YAW};
        memcpy(cfg->odom_cols, columns, sizeof(columns));
    }
    return 0;
}

static bool load_api(policy_npu_t *m, const char *library)
{
    const char *paths[] = {library ? library : "/oem/usr/lib/librknnmrt.so", library ? NULL : "librknnmrt.so"};
    for (size_t i = 0; !m->library && i < 2 && paths[i]; ++i)
        m->library = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
    if (!m->library) {
        snprintf(m->error, POLICY_ERROR_SIZE, "load librknnmrt.so: %.400s", dlerror());
        return false;
    }
#define LOAD(name) do { \
        m->name = (__typeof__(m->name))dlsym(m->library, "rknn_" #name); \
        if (!m->name) { \
            snprintf(m->error, POLICY_ERROR_SIZE, "RKNN runtime does not export rknn_" #name); \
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

/* folder/<name><part>.rknn; sizes: the values of each input, then of each output */
static bool net_open(policy_npu_t *m, net_t *net, const policy_config_t *cfg, const char *name, const char *part,
                     size_t inputs, size_t tensors, const uint32_t *sizes)
{
    const char *slash = strrchr(cfg->model_path, '/');
    char path[PATH_MAX];
    int n = snprintf(path, sizeof(path), "%.*s%s%s.rknn", slash ? (int)(slash - cfg->model_path + 1) : 0,
                     cfg->model_path, name, part);
    int code = n < 0 || n >= (int)sizeof(path) ? -1 : m->init(&net->context, path, 0, 0, NULL);
    if (code != 0) {
        snprintf(m->error, POLICY_ERROR_SIZE, "rknn_init failed (%d) for %.400s", code, path);
        return false;
    }
    net->open = true;
    net->inputs = inputs;
    net->tensors = tensors;
    for (size_t i = 0; i < tensors; ++i) {
        bool input = i < inputs;
        rknn_attr_t a = {.index = (uint32_t)(input ? i : i - inputs)};
        code = m->query(net->context, input ? QUERY_NATIVE_INPUT : QUERY_NATIVE_OUTPUT, &a, sizeof(a));
        if (code != 0) {
            snprintf(m->error, POLICY_ERROR_SIZE, "%s%s.rknn: query tensor %zu failed (%d)", name, part, i, code);
            return false;
        }
        net->scale[i] = a.quantization == QNT_DFP ? ldexpf(1, -a.fractional_bits) : a.scale;
        if (a.type != TENSOR_INT16 || a.zero != 0 || a.n_elems != sizes[i] || !(net->scale[i] > 0) ||
            !isfinite(net->scale[i]) || a.size_with_stride < sizes[i] * sizeof(int16_t)) {
            snprintf(m->error, POLICY_ERROR_SIZE, "%s%s.rknn: tensor %zu is not %u int16 values with zero point 0",
                     name, part, i, sizes[i]);
            return false;
        }
        net->mem[i] = m->create_mem(net->context, a.size_with_stride);
        if (!net->mem[i] || !net->mem[i]->address) {
            snprintf(m->error, POLICY_ERROR_SIZE, "%s%s.rknn: rknn_create_mem failed", name, part);
            return false;
        }
        /* outputs too: without this first sync the first result is damaged */
        memset(net->mem[i]->address, 0, a.size_with_stride);
        code = m->mem_sync(net->context, net->mem[i], SYNC_TO_NPU);
        if (code == 0)
            code = m->set_io_mem(net->context, net->mem[i], &a);
        if (code != 0) {
            snprintf(m->error, POLICY_ERROR_SIZE, "%s%s.rknn: rknn_set_io_mem failed (%d)", name, part, code);
            return false;
        }
    }
    return true;
}

static void net_close(policy_npu_t *m, net_t *net)
{
    if (!net->open)
        return;
    for (size_t i = 0; i < net->tensors; ++i)
        if (net->mem[i])
            m->destroy_mem(net->context, net->mem[i]);
    m->destroy(net->context);
}

static bool runs(const policy_npu_t *m, int expert)
{
    return m->expert == POLICY_NPU_MULTI ||
           expert == (m->expert == POLICY_NPU_MOTION ? POLICY_EXPERT_TERRAIN : POLICY_EXPERT_RECOVERY);
}

static void run_selector(void *user, const float *input, float output[2]);

static bool model_open(policy_npu_t *m, const policy_config_t *cfg, const char *library)
{
    static const uint32_t gates[MAX_TENSORS] = {OBS, HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN};
    static const uint32_t mlp[2] = {HIDDEN, ACTIONS}, selector[2] = {SELECTOR_MIX_IN, 2};
    if (!read_file(cfg, &m->file, m->error) || !load_api(m, library))
        return false;
    for (int i = 0; i < 2; ++i)
        if (runs(m, i) && (!net_open(m, m->gates + i, cfg, EXPERT_FILES[i], "_gates", 2, 2 + 2 * GATES, gates) ||
                           !net_open(m, m->mlp + i, cfg, EXPERT_FILES[i], "_mlp", 1, 2, mlp)))
            return false;
    if (m->expert == POLICY_NPU_MULTI) {
        if (!net_open(m, &m->selector, cfg, "selector", "", 1, 2, selector))
            return false;
        policy_switch_init(&m->mix, m->file.params, sizeof(m->file.params) / sizeof(float));
        policy_switch_limits(&m->mix, &cfg->limits);
        m->mix.select = run_selector;
        m->mix.select_user = m;
    }
    const net_t *any = m->expert == POLICY_NPU_RECOVERY ? m->gates + POLICY_EXPERT_RECOVERY : m->gates;
    if (m->query(any->context, QUERY_VERSION, m->version, sizeof(m->version)) != 0)
        m->version[0] = m->version[256] = 0;
    return true;
}

policy_npu_t *policy_npu_open(const policy_config_t *cfg, const char *library, char error[POLICY_ERROR_SIZE])
{
    policy_npu_t *m = calloc(1, sizeof(*m));
    if (!m) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot allocate the NPU model");
        return NULL;
    }
    m->expert = cfg->npu_expert;
    m->error = error;
    if (model_open(m, cfg, library))
        return m;
    policy_npu_close(m);
    return NULL;
}

void policy_npu_close(policy_npu_t *m)
{
    if (!m)
        return;
    for (int i = 0; i < 2; ++i) {
        net_close(m, m->gates + i);
        net_close(m, m->mlp + i);
    }
    net_close(m, &m->selector);
    if (m->library)
        dlclose(m->library);
    free(m);
}

void policy_npu_describe(const policy_npu_t *m, char *text, size_t size)
{
    static const char *const experts[] = {
        [POLICY_NPU_MULTI] = "multi-expert: motion GRU + recovery GRU, one at a time, chosen by the trained selector",
        [POLICY_NPU_MOTION] = "motion GRU alone: drives, does not get up after a fall",
        [POLICY_NPU_RECOVERY] = "recovery GRU alone: gets up and stands, the sticks do nothing",
    };
    snprintf(text, size, "NPU int16 %s (%d inputs -> %d actions); RKNN API %.60s driver %.60s", experts[m->expert],
             OBS, ACTIONS, m->version, m->version + 256);
}

/* ---- running ---------------------------------------------------------------------------------------------- */

static bool net_run(policy_npu_t *m, net_t *net)
{
    double start = m->phases ? npu_clock() : 0;
    int code = 0;
    for (size_t i = 0; code == 0 && i < net->inputs; ++i)
        code = m->mem_sync(net->context, net->mem[i], SYNC_TO_NPU);
    double synced = m->phases ? npu_clock() : 0;
    if (code == 0)
        code = m->run(net->context, NULL);
    double inferred = m->phases ? npu_clock() : 0;
    for (size_t i = net->inputs; code == 0 && i < net->tensors; ++i)
        code = m->mem_sync(net->context, net->mem[i], SYNC_FROM_NPU);
    if (m->phases) {
        m->phases[0] += synced - start;
        m->phases[1] += inferred - synced;
        m->phases[2] += npu_clock() - inferred;
    }
    if (code != 0) {
        snprintf(m->error, POLICY_ERROR_SIZE, "NPU run failed (%d)", code);
        m->failed = true;
    }
    return code == 0;
}

static int16_t to_int16(float value)
{
    return value >= 32767 ? 32767 : value <= -32767 ? -32767 : (int16_t)(value + (value < 0 ? -.5f : .5f));
}

/* (values - mean) * scale into an input tensor; mean NULL: the values as they are */
static void put(net_t *net, size_t tensor, const float *values, const float *mean, const float *scale, size_t count)
{
    int16_t *out = net->mem[tensor]->address;
    const float units = 1 / net->scale[tensor];
    for (size_t i = 0; i < count; ++i)
        out[i] = to_int16((mean ? (values[i] - mean[i]) * scale[i] : values[i]) * units);
}

static void take(const net_t *net, size_t tensor, float *values, size_t count)
{
    const int16_t *in = net->mem[tensor]->address;
    for (size_t i = 0; i < count; ++i)
        values[i] = in[i] * net->scale[tensor];
}

/* policy_switch_t.select */
static void run_selector(void *user, const float *input, float output[2])
{
    policy_npu_t *m = user;
    put(&m->selector, 0, input, m->file.selector_mean, m->file.selector_scale, SELECTOR_MIX_IN);
    output[0] = output[1] = 0;
    if (net_run(m, &m->selector))
        take(&m->selector, 1, output, 2);
}

static bool gru_run(policy_npu_t *m, int expert, const float *input, double *actions)
{
    net_t *gates = m->gates + expert, *mlp = m->mlp + expert;
    float *state = m->state[expert];
    put(gates, 0, input, m->file.mean_scale[expert][0], m->file.mean_scale[expert][1], OBS);
    put(gates, 1, state, NULL, NULL, HIDDEN);
    if (!net_run(m, gates))
        return false;
    /* outputs: Wi x + bi of the gates r, z, n, then Wh h + bh of r, z, n */
    float sums[2][GATES * HIDDEN], out[ACTIONS];
    for (size_t i = 0; i < 2 * GATES; ++i)
        take(gates, gates->inputs + i, sums[i / GATES] + i % GATES * HIDDEN, HIDDEN);
    policy_gru_update(sums[0], sums[1], state, HIDDEN);
    put(mlp, 0, state, NULL, NULL, HIDDEN);
    if (!net_run(m, mlp))
        return false;
    take(mlp, 1, out, ACTIONS);
    for (size_t i = 0; i < ACTIONS; ++i)
        actions[i] = out[i];
    return true;
}

static bool multi_run(policy_npu_t *m, const float *obs, double *actions)
{
    policy_switch_t *s = &m->mix;
    bool locked = s->locked;
    float input[OBS];
    int expert = policy_switch_choose(s, obs, input);
    if (m->failed)
        return false;
    if (s->changed)
        memset(m->state[expert], 0, sizeof(m->state[expert]));
    if (!gru_run(m, expert, input, actions))
        return false;
    policy_switch_blend(s, actions);
    if (m->quiet)
        return true;
    if (s->changed)
        fputs(expert == POLICY_EXPERT_RECOVERY ? "[SWITCH] -> RECOVERY\n" : "[SWITCH] -> MOTION, speed 0\n", stderr);
    else if (locked && !s->locked)
        fputs("[SWITCH] driving allowed again\n", stderr);
    return true;
}

int policy_npu_run(policy_npu_t *m, const float *obs, double *actions, char error[POLICY_ERROR_SIZE],
                   double phases[3])
{
    m->error = error;
    m->phases = phases;
    m->failed = false;
    if (phases)
        phases[0] = phases[1] = phases[2] = 0;
    bool ok = m->expert == POLICY_NPU_MULTI ? multi_run(m, obs, actions) :
              gru_run(m, m->expert == POLICY_NPU_MOTION ? POLICY_EXPERT_TERRAIN : POLICY_EXPERT_RECOVERY, obs, actions);
    return ok ? 0 : -1;
}

/* test_case.bin: int32 runs, ticks; then per tick float32 obs[109], actions[6], expert */
int policy_npu_replay(policy_npu_t *m, const char *path)
{
    enum { ROW = OBS + ACTIONS + 1 };
    static const double limit[2] = {.01, .06};      /* motion, recovery: those of the folder's npu_check */
    FILE *file = fopen(path, "rb");
    if (!file) {
        printf("replay: no %s\n", path);
        return 0;
    }
    int32_t size[2] = {0};
    char error[POLICY_ERROR_SIZE] = "the file is too short";
    bool ok = fread(size, sizeof(*size), 2, file) == 2 && size[0] > 0 && size[1] > 0;
    double worst[2] = {0}, total = 0, slowest = 0;
    long count = 0, wrong = 0;
    m->quiet = true;
    for (int32_t run = 0; ok && run < size[0]; ++run) {
        policy_switch_reset(&m->mix);
        memset(m->state, 0, sizeof(m->state));
        bool same = true;                           /* after another choice the two runs are not comparable */
        for (int32_t tick = 0; ok && tick < size[1]; ++tick) {
            float row[ROW];
            double actions[ACTIONS];
            if (!(ok = fread(row, sizeof(row), 1, file) == 1))
                break;
            double start = npu_clock();
            if (!(ok = policy_npu_run(m, row, actions, error, NULL) == 0))
                break;
            double elapsed = npu_clock() - start;
            total += elapsed;
            slowest = fmax(slowest, elapsed);
            ++count;
            if (m->mix.expert != (row[ROW - 1] > .5f)) {
                ++wrong;
                same = false;
            }
            for (size_t i = 0; same && i < ACTIONS; ++i)
                worst[m->mix.expert] = fmax(worst[m->mix.expert], fabs(actions[i] - row[OBS + i]));
        }
    }
    fclose(file);
    m->quiet = false;
    policy_switch_reset(&m->mix);
    memset(m->state, 0, sizeof(m->state));
    if (!ok) {
        fprintf(stderr, "replay %s: %s\n", path, error);
        return -1;
    }
    bool pass = !wrong && worst[0] <= limit[0] && worst[1] <= limit[1];
    printf("replay test_case.bin: %ld ticks, largest action difference to float32: motion %.4f (limit %.2f), "
           "recovery %.4f (limit %.2f), other expert chosen %ld times, %.2f ms mean, %.2f ms max  %s\n",
           count, worst[0], limit[0], worst[1], limit[1], wrong, 1e3 * total / count, 1e3 * slowest,
           pass ? "PASS" : "FAIL");
    return pass ? 0 : -1;
}
