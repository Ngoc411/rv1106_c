/* CPU inference backend (policy.json type "cpu") for the shared policy loop. */
#include "policy_cpu.h"
#include "policy_switch.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

/* Weights file, all little-endian:
 *   "RBR1F32\0"  100 inputs -> 4 actions, 256/256/128 drive and 64/32 yaw MLPs (the first exports)
 *   "RBR1F32\2"  100 inputs -> 4 actions, then five uint32 layer sizes (drive 0, 1, 2, yaw 0, 1)
 *   "RBR1F32\3"  seven uint32: inputs, actions, then the five layer sizes (e.g. 101 -> 6: height + knees)
 * then the layers: weights [outputs][inputs], then biases [outputs], float32. The drive MLP takes all inputs,
 * the yaw MLP the first 25 (the newest frame); the output layer takes [drive 2, yaw 1, first 25 inputs].
 *
 *   "RBR1GRU\1"  rsl_rl recurrent actor (the w100_gru256 exports, run by run_policy_gru_cpu): six uint32
 *               inputs, GRU hidden, MLP 0, 1, 2, actions (109 256 256 256 128 6); then mean[inputs] and
 *               std[inputs] applied after host_normalization.json (identity in these exports); then the
 *               torch.nn.GRU layer in its parameter order: weight_ih [3 hidden][inputs], weight_hh
 *               [3 hidden][hidden], bias_ih [3 hidden], bias_hh [3 hidden], gates r, z, n; then the actor MLP
 *               hidden -> MLP 0 -> MLP 1 -> MLP 2 (ELU) -> actions (linear), weights then biases per layer.
 *               One GRU step per control tick; the hidden state starts at zero when the model is opened.
 *
 *   "RBR1NET\1"  any actor, layer after layer (tools/export_net.py writes it): uint32 inputs, actions, layers; per
 *               layer uint32 type (0 dense, 1 GRU, 2 LSTM), outputs, activation (NET_ACTIVATIONS; 0 for GRU and
 *               LSTM); then mean[inputs] and std[inputs], applied after host_normalization.json; then the weights
 *               of each layer: dense weights [outputs][inputs], biases; GRU and LSTM as torch.nn.GRU / LSTM,
 *               weight_ih [g outputs][inputs], weight_hh [g outputs][outputs], bias_ih, bias_hh, g = 3 gates r, z, n
 *               or 4 gates i, f, g, o. States start at zero.
 *
 *   "RBR1MIX\1"  uint32 count, float32 [count], then whole RBR1GRU files. The count tells the kind:
 *               12, 16, 20      one GRU behind a command filter: drive and recover (policy_drive.h); 20: with the
 *                               tilt correction
 *               14, 17          terrain GRU, recovery GRU, switched by a rule (policy_switch.h)
 *               15, 18          the same, then the weights of a trained selector (policy_switch.h)
 *               In these GRUs the normalizer is mean and 1 / std.
 *               With 14 .. 18 values the terrain GRU may be another driving model (combine_models.py): "RBR1DRV\1", then
 *               float32 offset[6] (added to its actions: its default pose seen from the recovery GRU's), low[6],
 *               high[6] (limits of the sum), mean[109], 1 / std[109] of its inputs, then a whole "RBR1F32\3" or
 *               "RBR1GRU\1" (that one with mean 0, std 1). */
enum { MAX_HIDDEN = 1024, MAX_MIX_VALUES = 20 };

typedef enum { NET_DENSE, NET_GRU, NET_LSTM } net_type_t;
typedef enum { NET_LINEAR, NET_ELU, NET_RELU, NET_TANH, NET_SIGMOID, NET_SILU, NET_ACTIVATIONS } net_activation_t;
enum { MAX_LAYERS = 16 };

typedef struct {
    uint32_t type, in, out, activation;
    const float *w, *b, *wh, *bh;
    float *state;                           /* GRU: h; LSTM: h, then c */
} net_layer_t;

struct policy_cpu {
    uint32_t obs, actions;
    net_layer_t *net;                       /* RBR1NET, with g_mean and g_std; else NULL */
    uint32_t layers;
    uint32_t drive[3], yaw[2], features;    /* layer sizes; features = drive[2] + yaw[1] + frame */
    const float *d0_w, *d0_b, *d1_w, *d1_b, *d2_w, *d2_b, *y0_w, *y0_b, *y1_w, *y1_b, *out_w, *out_b;
    bool gru;                               /* RBR1GRU: the fields below */
    uint32_t hidden, mlp[3];
    const float *g_mean, *g_std, *g_wi, *g_wh, *g_bi, *g_bh, *m_w[4], *m_b[4];
    float *state;                           /* the GRU hidden state [hidden] */
    policy_drive_t *filter;                 /* RBR1MIX drive and recover; else NULL */
    policy_switch_t *mix;                   /* RBR1MIX terrain + recovery; else NULL. This model is the driver */
    policy_cpu_t *recovery;                 /* the second GRU of mix */
    float *driver;                          /* RBR1DRV: offset, low, high [6], mean, 1 / std [109]; else NULL */
    double last_run;                        /* RBR1MIX: monotonic seconds of the last step, 0 = none */
    float values[];
};

static const policy_cpu_t *mix_model;       /* the open RBR1MIX model, for policy_cpu_locked */

const char *policy_cpu_name(const policy_cpu_t *model)
{
    if (model->mix || model->filter)
        return "GRU with switch or command filter (RBR1MIX)";
    return model->gru ? "GRU" : model->net ? "network (RBR1NET)" : "MLP";
}

static void reset_states(policy_cpu_t *d)
{
    if (d && d->gru)
        memset(d->state, 0, d->hidden * sizeof(*d->state));
}

void policy_cpu_reset(policy_cpu_t *d)
{
    reset_states(d);
    reset_states(d->recovery);
    d->last_run = 0;                        /* RBR1MIX: the next step starts over */
    for (uint32_t i = 0; i < d->layers; ++i)
        if (d->net[i].state)
            memset(d->net[i].state, 0, d->net[i].type * d->net[i].out * sizeof(float));
}

_Static_assert(sizeof(float) == 4, "CPU model requires 32-bit float");
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error CPU model requires a little-endian target
#endif

static bool read_floats(FILE *file, float *values, size_t count)
{
    if (fread(values, sizeof(*values), count, file) != count)
        return false;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(values[i]))
            return false;
    return true;
}

/* Layers are kept in memory in blocks of 8 outputs, [block][input][8], so that layer() reads them straight through;
 * the rows after the last whole block stay [output][input]. In place, once, when the model is opened. */
enum { BLOCK = 8 };

static bool pack(const float *weights, size_t width, size_t height)
{
    float *w = (float *)weights, *block = malloc(BLOCK * width * sizeof(*block));
    if (!block)
        return false;
    for (size_t j = 0; j + BLOCK <= height; j += BLOCK, w += BLOCK * width) {
        for (size_t i = 0; i < width; ++i)
            for (size_t k = 0; k < BLOCK; ++k)
                block[i * BLOCK + k] = w[k * width + i];
        memcpy(w, block, BLOCK * width * sizeof(*block));
    }
    free(block);
    return true;
}

policy_cpu_t *policy_cpu_open(const policy_config_t *cfg, char error[POLICY_ERROR_SIZE])
{
    return policy_cpu_open_file(cfg, cfg->model_path, error);
}

/* last: nothing may follow the GRU in the file */
static policy_cpu_t *gru_open(const policy_config_t *cfg, FILE *file, const char *path, bool last,
                              char error[POLICY_ERROR_SIZE])
{
    uint32_t io[6];
    bool loaded = fread(io, sizeof(*io), 6, file) == 6;
    for (size_t i = 1; loaded && i < 5; ++i)
        loaded = io[i] >= 1 && io[i] <= MAX_HIDDEN;
    if (loaded && (io[0] != cfg->n_obs || io[5] != cfg->n_actions)) {
        snprintf(error, POLICY_ERROR_SIZE, "GRU weights are %u inputs -> %u actions, policy.json %zu -> %zu",
                 io[0], io[5], cfg->n_obs, cfg->n_actions);
        return NULL;
    }
    policy_cpu_t *d = NULL;
    if (loaded) {
        const size_t in = io[0], h = io[1], out = io[5];
        const size_t mlp[5] = {h, io[2], io[3], io[4], out};
        size_t count = 2 * in + 3 * h * (in + h + 2);
        for (size_t i = 0; i < 4; ++i)
            count += (mlp[i] + 1) * mlp[i + 1];
        d = calloc(1, sizeof(*d) + (count + h) * sizeof(float));
        loaded = d && read_floats(file, d->values, count) && (!last || (fgetc(file) == EOF && !ferror(file)));
        if (loaded) {
            d->gru = true;
            d->obs = io[0];
            d->actions = io[5];
            d->hidden = io[1];
            memcpy(d->mlp, io + 2, sizeof(d->mlp));
            const float *next = d->values;
            d->g_mean = next, next += in;
            d->g_std = next, next += in;
            for (size_t i = 0; loaded && i < in; ++i)
                loaded = d->g_std[i] != 0;
            d->g_wi = next, next += 3 * h * in;
            d->g_wh = next, next += 3 * h * h;
            d->g_bi = next, next += 3 * h;
            d->g_bh = next, next += 3 * h;
            loaded = loaded && pack(d->g_wi, in, 3 * h) && pack(d->g_wh, h, 3 * h);
            for (size_t i = 0; i < 4; ++i) {
                d->m_w[i] = next, next += mlp[i] * mlp[i + 1];
                d->m_b[i] = next, next += mlp[i + 1];
                loaded = loaded && pack(d->m_w[i], mlp[i], mlp[i + 1]);
            }
            d->state = d->values + count;    /* zeroed by calloc */
        }
    }
    if (!loaded) {
        free(d);
        snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable RBR1 GRU weights %.410s", path);
        return NULL;
    }
    return d;
}

/* A folded MLP after its 8-byte header. last: nothing may follow it in the file */
static policy_cpu_t *mlp_open(const policy_config_t *cfg, FILE *file, const char *path, const char header[8], bool last,
                              char error[POLICY_ERROR_SIZE])
{
    uint32_t io[2] = {4 * POLICY_CPU_FRAME, 4}, sizes[5] = {256, 256, 128, 64, 32};
    bool loaded = memcmp(header, "RBR1F32", 7) == 0;
    if (loaded && header[7] == 3)
        loaded = fread(io, sizeof(*io), 2, file) == 2 && fread(sizes, sizeof(*sizes), 5, file) == 5;
    else if (loaded && header[7] == 2)
        loaded = fread(sizes, sizeof(*sizes), 5, file) == 5;
    else if (loaded && header[7] != 0)
        loaded = false;
    for (size_t i = 0; loaded && i < 5; ++i)
        loaded = sizes[i] >= 1 && sizes[i] <= MAX_HIDDEN;
    bool matches = !loaded || (io[0] == cfg->n_obs && io[1] == cfg->n_actions);
    loaded = loaded && io[0] >= POLICY_CPU_FRAME;   /* the yaw branch reads the first 25 inputs */
    loaded = loaded && matches;
    policy_cpu_t *d = NULL;
    if (loaded) {
        const uint32_t features = sizes[2] + sizes[4] + POLICY_CPU_FRAME;
        const size_t layers[6][2] = {{io[0], sizes[0]}, {sizes[0], sizes[1]}, {sizes[1], sizes[2]},
                                     {POLICY_CPU_FRAME, sizes[3]}, {sizes[3], sizes[4]},
                                     {features, io[1]}};
        size_t count = 0;
        for (size_t i = 0; i < 6; ++i)
            count += (layers[i][0] + 1) * layers[i][1];
        d = calloc(1, sizeof(*d) + count * sizeof(float));
        loaded = d && read_floats(file, d->values, count) && (!last || (fgetc(file) == EOF && !ferror(file)));
        if (loaded) {
            d->obs = io[0];
            d->actions = io[1];
            memcpy(d->drive, sizes, sizeof(d->drive));
            memcpy(d->yaw, sizes + 3, sizeof(d->yaw));
            d->features = features;
            const float **fields[6][2] = {{&d->d0_w, &d->d0_b}, {&d->d1_w, &d->d1_b}, {&d->d2_w, &d->d2_b},
                                          {&d->y0_w, &d->y0_b}, {&d->y1_w, &d->y1_b}, {&d->out_w, &d->out_b}};
            const float *next = d->values;
            for (size_t i = 0; i < 6; ++i) {
                *fields[i][0] = next;
                loaded = loaded && pack(next, layers[i][0], layers[i][1]);
                next += layers[i][0] * layers[i][1];
                *fields[i][1] = next;
                next += layers[i][1];
            }
        }
    }
    if (!loaded) {
        free(d);
        if (!matches)
            snprintf(error, POLICY_ERROR_SIZE, "CPU weights are %u inputs -> %u actions, policy.json %zu -> %zu",
                     io[0], io[1], cfg->n_obs, cfg->n_actions);
        else
            snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable RBR1 CPU weights %.410s", path);
        return NULL;
    }
    return d;
}

/* RBR1NET after its header: see the top of this file */
static policy_cpu_t *net_open(const policy_config_t *cfg, FILE *file, const char *path, char error[POLICY_ERROR_SIZE])
{
    static const size_t gates[] = {[NET_DENSE] = 1, [NET_GRU] = 3, [NET_LSTM] = 4};
    uint32_t io[3], shape[MAX_LAYERS][3];
    bool loaded = fread(io, sizeof(*io), 3, file) == 3 && io[0] >= 1 && io[0] <= POLICY_CPU_MAX_OBS && io[2] >= 1 &&
                  io[2] <= MAX_LAYERS && fread(shape, sizeof(*shape), io[2], file) == io[2];
    size_t count = 2 * (size_t)io[0], states = 0;
    for (size_t i = 0, in = io[0]; loaded && i < io[2]; in = shape[i++][1]) {
        const uint32_t type = shape[i][0], out = shape[i][1];
        loaded = type <= NET_LSTM && out >= 1 && out <= MAX_HIDDEN && shape[i][2] < NET_ACTIVATIONS &&
                 (type == NET_DENSE || shape[i][2] == NET_LINEAR);
        if (!loaded)
            break;
        count += gates[type] * out * (in + 1);
        if (type != NET_DENSE)
            count += gates[type] * out * ((size_t)out + 1);
        states += type * out;               /* GRU 1, LSTM 2 */
    }
    loaded = loaded && shape[io[2] - 1][1] == io[1];
    if (loaded && (io[0] != cfg->n_obs || io[1] != cfg->n_actions)) {
        snprintf(error, POLICY_ERROR_SIZE, "network weights are %u inputs -> %u actions, policy.json %zu -> %zu",
                 io[0], io[1], cfg->n_obs, cfg->n_actions);
        return NULL;
    }
    policy_cpu_t *d = loaded ? calloc(1, sizeof(*d) + (count + states) * sizeof(float)) : NULL;
    loaded = d && (d->net = calloc(io[2], sizeof(*d->net))) && read_floats(file, d->values, count) &&
             fgetc(file) == EOF && !ferror(file);
    if (loaded) {
        d->obs = io[0];
        d->actions = io[1];
        d->layers = io[2];
        const float *next = d->values;
        float *state = d->values + count;
        d->g_mean = next, next += io[0];
        d->g_std = next, next += io[0];
        for (size_t i = 0; loaded && i < io[0]; ++i)
            loaded = d->g_std[i] != 0;
        for (size_t i = 0, in = io[0]; loaded && i < io[2]; in = shape[i++][1]) {
            net_layer_t *l = d->net + i;
            const size_t out = shape[i][1], rows = gates[shape[i][0]] * out;
            *l = (net_layer_t){.type = shape[i][0], .in = (uint32_t)in, .out = (uint32_t)out,
                               .activation = shape[i][2]};
            l->w = next, next += rows * in;
            loaded = pack(l->w, in, rows);
            if (l->type != NET_DENSE) {
                l->wh = next, next += rows * out;
                loaded = loaded && pack(l->wh, out, rows);
                l->state = state, state += l->type * out;
            }
            l->b = next, next += rows;
            if (l->type != NET_DENSE)
                l->bh = next, next += rows;
        }
    }
    if (!loaded) {
        policy_cpu_close(d);
        snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable RBR1NET weights %.410s", path);
        return NULL;
    }
    return d;
}

/* The driver part of an RBR1MIX file, after "RBR1DRV\1": see the top of this file */
static policy_cpu_t *driver_open(const policy_config_t *cfg, FILE *file, const char *path, policy_switch_t *mix,
                                 char error[POLICY_ERROR_SIZE])
{
    enum { N = POLICY_SWITCH_ACTIONS };
    float head[3 * N + 2 * POLICY_MIX_OBS];
    char header[8];
    if (!read_floats(file, head, sizeof(head) / sizeof(*head)) || fread(header, 1, 8, file) != 8) {
        snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable RBR1MIX driver %.410s", path);
        return NULL;
    }
    policy_cpu_t *d = memcmp(header, "RBR1GRU\1", 8) == 0 ? gru_open(cfg, file, path, false, error)
                                                          : mlp_open(cfg, file, path, header, false, error);
    if (!d)
        return NULL;
    if (!(d->driver = malloc(sizeof(head)))) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot allocate the RBR1MIX driver");
        policy_cpu_close(d);
        return NULL;
    }
    memcpy(d->driver, head, sizeof(head));
    memcpy(mix->low[POLICY_EXPERT_TERRAIN], head + N, N * sizeof(*head));
    memcpy(mix->high[POLICY_EXPERT_TERRAIN], head + 2 * N, N * sizeof(*head));
    return d;
}

static policy_cpu_t *mix_open(const policy_config_t *cfg, FILE *file, const char *path,
                              char error[POLICY_ERROR_SIZE])
{
    uint32_t count = 0;
    float values[MAX_MIX_VALUES];
    policy_drive_t drive;
    policy_switch_t mix = {0};
    bool ok = fread(&count, sizeof(count), 1, file) == 1 && count <= MAX_MIX_VALUES &&
              read_floats(file, values, count);
    bool is_drive = ok && policy_drive_init(&drive, values, count);
    if (!is_drive && !(ok && policy_switch_init(&mix, values, count))) {
        snprintf(error, POLICY_ERROR_SIZE, "%.380s: unknown or invalid RBR1MIX parameters (%u)", path, count);
        return NULL;
    }
    if (cfg->layout != POLICY_LAYOUT_KNEE109 || cfg->n_obs != POLICY_MIX_OBS || cfg->rate != 100 ||
        cfg->n_actions != POLICY_SWITCH_ACTIONS) {
        snprintf(error, POLICY_ERROR_SIZE, "%.380s needs obs layout knee109, 6 actions and 100 Hz", path);
        return NULL;
    }
    if (is_drive)
        policy_drive_limits(&drive, &cfg->limits);
    else
        policy_switch_limits(&mix, &cfg->limits);
    bool selector = !is_drive && policy_switch_has_selector(count);
    policy_cpu_t *d = NULL;
    for (int i = 0; i < (is_drive ? 1 : 2); ++i) {
        char header[8];
        policy_cpu_t *gru = NULL;
        bool have = fread(header, 1, sizeof(header), file) == sizeof(header);
        if (have && i == 0 && !is_drive && memcmp(header, "RBR1DRV\1", 8) == 0)
            gru = driver_open(cfg, file, path, &mix, error);
        else if (!have || memcmp(header, "RBR1GRU\1", 8) != 0)
            snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable RBR1MIX weights %.410s", path);
        else
            gru = gru_open(cfg, file, path, is_drive || (i == 1 && !selector), error);
        if (!gru) {
            policy_cpu_close(d);
            return NULL;
        }
        for (uint32_t k = 0; !gru->driver && k < gru->obs; ++k) /* here the file has 1 / std; gru_run divides */
            gru->values[gru->obs + k] = 1 / gru->values[gru->obs + k];
        if (i == 0)
            d = gru;
        else
            d->recovery = gru;
    }
    if (selector && (!policy_switch_read_selector(&mix, file) || fgetc(file) != EOF)) {
        snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable RBR1MIX selector %.410s", path);
        policy_switch_close(&mix);
        policy_cpu_close(d);
        return NULL;
    }
    if (is_drive && (d->filter = malloc(sizeof(drive))))
        *d->filter = drive;
    if (!is_drive && (d->mix = malloc(sizeof(mix))))
        *d->mix = mix;
    if (!d->filter && !d->mix) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot allocate the RBR1MIX state");
        policy_switch_close(&mix);
        policy_cpu_close(d);
        return NULL;
    }
    printf("policy: %s\n", is_drive ? "one GRU that drives and gets up, command filter in the model file" :
           d->driver ? selector ? "driving model + recovery GRU, one at a time, chosen by the trained selector" :
                                  "driving model + recovery GRU, one at a time, chosen by the rule in the model file" :
           selector ? "terrain + recovery GRU, one at a time, chosen by the trained selector" :
                      "terrain + recovery GRU, one at a time, chosen by the rule in the model file");
    mix_model = d;
    return d;
}

bool policy_cpu_locked(void)
{
    return mix_model && (mix_model->filter ? mix_model->filter->blocked : mix_model->mix->locked);
}

policy_cpu_t *policy_cpu_open_file(const policy_config_t *cfg, const char *path, char error[POLICY_ERROR_SIZE])
{
    /* any observation of the size of the weights file; how it is built is up to policy.json */
    if (!cfg->cpu || cfg->n_obs > POLICY_CPU_MAX_OBS || cfg->n_actions > POLICY_CPU_MAX_ACTIONS) {
        snprintf(error, POLICY_ERROR_SIZE, "a CPU model has at most %d inputs and %d actions (policy.json: %zu, %zu)",
                 POLICY_CPU_MAX_OBS, POLICY_CPU_MAX_ACTIONS, cfg->n_obs, cfg->n_actions);
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    if (!file) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot open CPU model %.430s", path);
        return NULL;
    }
    char header[8];
    bool have_header = fread(header, 1, sizeof(header), file) == sizeof(header);
    bool mix = have_header && memcmp(header, "RBR1MIX\1", 8) == 0;
    policy_cpu_t *d = NULL;
    if (mix)
        d = mix_open(cfg, file, path, error);
    else if (have_header && memcmp(header, "RBR1GRU\1", 8) == 0)
        d = gru_open(cfg, file, path, true, error);
    else if (have_header && memcmp(header, "RBR1NET\1", 8) == 0)
        d = net_open(cfg, file, path, error);
    else if (have_header)
        d = mlp_open(cfg, file, path, header, true, error);
    else
        snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable RBR1 CPU weights %.410s", path);
    fclose(file);
    return d;
}

void policy_cpu_close(policy_cpu_t *model)
{
    if (!model)
        return;
    if (model == mix_model)
        mix_model = NULL;
    if (model->mix)
        policy_switch_close(model->mix);
    free(model->mix);
    free(model->filter);
    free(model->driver);
    free(model->net);
    policy_cpu_close(model->recovery);
    free(model);
}

static inline float dot(const float *w, const float *x, size_t n)
{
    size_t i = 0;
    float sum = 0;
#ifdef __ARM_NEON
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (; i + 16 <= n; i += 16) {
        a = vmlaq_f32(a, vld1q_f32(w + i), vld1q_f32(x + i));
        b = vmlaq_f32(b, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
        c = vmlaq_f32(c, vld1q_f32(w + i + 8), vld1q_f32(x + i + 8));
        d = vmlaq_f32(d, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    a = vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d));
    for (; i + 4 <= n; i += 4)
        a = vmlaq_f32(a, vld1q_f32(w + i), vld1q_f32(x + i));
    float32x2_t pair = vadd_f32(vget_low_f32(a), vget_high_f32(a));
    sum = vget_lane_f32(vpadd_f32(pair, pair), 0);
#endif
    for (; i < n; ++i)
        sum += w[i] * x[i];
    return sum;
}

/* output = weights input + bias, weights packed by pack() */
static void layer(const float *weights, const float *bias, const float *input, size_t width,
                  float *output, size_t height)
{
    size_t j = 0;
    for (; j + BLOCK <= height; j += BLOCK) {
#ifdef __ARM_NEON
        float32x4_t a = vld1q_f32(bias + j), b = vld1q_f32(bias + j + 4), c = vdupq_n_f32(0), d = c;
        size_t i = 0;
        for (; i + 4 <= width; i += 4, weights += 4 * BLOCK) {
            __builtin_prefetch(weights + 64);        /* 256 bytes ahead: the weights do not fit in the caches */
            __builtin_prefetch(weights + 80);
            float32x4_t x = vld1q_f32(input + i);
            a = vmlaq_lane_f32(a, vld1q_f32(weights), vget_low_f32(x), 0);
            b = vmlaq_lane_f32(b, vld1q_f32(weights + 4), vget_low_f32(x), 0);
            c = vmlaq_lane_f32(c, vld1q_f32(weights + 8), vget_low_f32(x), 1);
            d = vmlaq_lane_f32(d, vld1q_f32(weights + 12), vget_low_f32(x), 1);
            a = vmlaq_lane_f32(a, vld1q_f32(weights + 16), vget_high_f32(x), 0);
            b = vmlaq_lane_f32(b, vld1q_f32(weights + 20), vget_high_f32(x), 0);
            c = vmlaq_lane_f32(c, vld1q_f32(weights + 24), vget_high_f32(x), 1);
            d = vmlaq_lane_f32(d, vld1q_f32(weights + 28), vget_high_f32(x), 1);
        }
        for (; i < width; ++i, weights += BLOCK) {
            a = vmlaq_n_f32(a, vld1q_f32(weights), input[i]);
            b = vmlaq_n_f32(b, vld1q_f32(weights + 4), input[i]);
        }
        vst1q_f32(output + j, vaddq_f32(a, c));
        vst1q_f32(output + j + 4, vaddq_f32(b, d));
#else
        float sum[BLOCK];
        memcpy(sum, bias + j, sizeof(sum));
        for (size_t i = 0; i < width; ++i, weights += BLOCK)
            for (size_t k = 0; k < BLOCK; ++k)
                sum[k] += weights[k] * input[i];
        memcpy(output + j, sum, sizeof(sum));
#endif
    }
    for (; j < height; ++j, weights += width)
        output[j] = dot(weights, input, width) + bias[j];
}

#ifdef __ARM_NEON
/* exp, 1 / d and sigmoid, 4 values at a time (the Cephes expf polynomial; Newton steps for 1 / d) */
static inline float32x4_t exp4(float32x4_t x)
{
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87)), vdupq_n_f32(88));
    float32x4_t f = vmulq_n_f32(x, 1.44269504088896341f);           /* x / ln 2, rounded below */
    float32x4_t half = vbslq_f32(vdupq_n_u32(0x80000000u), f, vdupq_n_f32(.5f));
    int32x4_t n = vcvtq_s32_f32(vaddq_f32(f, half));
    float32x4_t k = vcvtq_f32_s32(n);
    x = vfmsq_f32(x, k, vdupq_n_f32(.693359375f));
    x = vfmsq_f32(x, k, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, x);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, x);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, x);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, x);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, x);
    p = vaddq_f32(vfmaq_f32(x, p, vmulq_f32(x, x)), vdupq_n_f32(1));
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(n, 23)));
}

static inline float32x4_t inverse4(float32x4_t d)
{
    float32x4_t r = vrecpeq_f32(d);
    for (int i = 0; i < 3; ++i)
        r = vmulq_f32(r, vrecpsq_f32(d, r));
    return r;
}

static inline float32x4_t sigmoid4(float32x4_t x)
{
    return inverse4(vaddq_f32(vdupq_n_f32(1), exp4(vnegq_f32(x))));
}
#endif

/* ELU of values: z < 0 -> exp(z) - 1 */
static void elu(float *values, size_t n)
{
    size_t i = 0;
#ifdef __ARM_NEON
    for (; i + 4 <= n; i += 4) {
        float32x4_t z = vld1q_f32(values + i), e = vsubq_f32(exp4(z), vdupq_n_f32(1));
        vst1q_f32(values + i, vbslq_f32(vcgeq_f32(z, vdupq_n_f32(0)), z, e));
    }
#endif
    for (; i < n; ++i)
        if (values[i] < 0)
            values[i] = expm1f(values[i]);
}

static void elu_layer(const float *weights, const float *bias, const float *input, size_t width,
                      float *output, size_t height)
{
    layer(weights, bias, input, width, output, height);
    elu(output, height);
}

static inline float sigmoid(float x)
{
    return 1 / (1 + expf(-x));
}

/* r = s(Wir x + bir + Whr h + bhr), z = s(Wiz x + biz + Whz h + bhz), n = tanh(Win x + bin + r (Whn h + bhn)),
 * h' = (1 - z) n + z h */
void policy_gru_update(const float *wi, const float *wh, float *state, size_t h)
{
    size_t j = 0;
#ifdef __ARM_NEON
    for (; j + 4 <= h; j += 4) {
        float32x4_t r = sigmoid4(vaddq_f32(vld1q_f32(wi + j), vld1q_f32(wh + j)));
        float32x4_t z = sigmoid4(vaddq_f32(vld1q_f32(wi + h + j), vld1q_f32(wh + h + j)));
        float32x4_t t = vfmaq_f32(vld1q_f32(wi + 2 * h + j), r, vld1q_f32(wh + 2 * h + j));
        float32x4_t n = vsubq_f32(vmulq_n_f32(sigmoid4(vaddq_f32(t, t)), 2), vdupq_n_f32(1));    /* tanh(t) */
        vst1q_f32(state + j, vfmaq_f32(n, z, vsubq_f32(vld1q_f32(state + j), n)));
    }
#endif
    for (; j < h; ++j) {
        float r = sigmoid(wi[j] + wh[j]), z = sigmoid(wi[h + j] + wh[h + j]);
        float n = tanhf(wi[2 * h + j] + r * wh[2 * h + j]);
        state[j] = (1 - z) * n + z * state[j];
    }
}

/* torch.nn.GRU, one step, then the actor MLP on its new state */
static void gru_run(policy_cpu_t *d, const float *obs, double *actions)
{
    const size_t in = d->obs, h = d->hidden;
    float x[POLICY_CPU_MAX_OBS], a[MAX_HIDDEN], b[MAX_HIDDEN], out[MAX_HIDDEN];
    float wi[3 * MAX_HIDDEN], wh[3 * MAX_HIDDEN];    /* W x + b and W h + b of the gates r, z, n */
    for (size_t i = 0; i < in; ++i)
        x[i] = (obs[i] - d->g_mean[i]) / d->g_std[i];
    layer(d->g_wi, d->g_bi, x, in, wi, 3 * h);
    layer(d->g_wh, d->g_bh, d->state, h, wh, 3 * h);
    policy_gru_update(wi, wh, d->state, h);
    elu_layer(d->m_w[0], d->m_b[0], d->state, h, a, d->mlp[0]);
    elu_layer(d->m_w[1], d->m_b[1], a, d->mlp[0], b, d->mlp[1]);
    elu_layer(d->m_w[2], d->m_b[2], b, d->mlp[1], a, d->mlp[2]);
    layer(d->m_w[3], d->m_b[3], a, d->mlp[2], out, d->actions);
    for (size_t i = 0; i < d->actions; ++i)
        actions[i] = out[i];
}

static void activate(uint32_t activation, float *v, size_t n)
{
    switch ((net_activation_t)activation) {
    case NET_ELU: elu(v, n); break;
    case NET_RELU: for (size_t i = 0; i < n; ++i) v[i] = v[i] > 0 ? v[i] : 0; break;
    case NET_TANH: for (size_t i = 0; i < n; ++i) v[i] = tanhf(v[i]); break;
    case NET_SIGMOID: for (size_t i = 0; i < n; ++i) v[i] = sigmoid(v[i]); break;
    case NET_SILU: for (size_t i = 0; i < n; ++i) v[i] *= sigmoid(v[i]); break;
    case NET_LINEAR:
    case NET_ACTIVATIONS: break;
    }
}

/* torch.nn.LSTM, gates i, f, g, o: c' = f c + i tanh(g), h' = o tanh(c') */
static void lstm_update(const float *wi, const float *wh, float *state, size_t n)
{
    float *cell = state + n;
    for (size_t j = 0; j < n; ++j) {
        float i = sigmoid(wi[j] + wh[j]), f = sigmoid(wi[n + j] + wh[n + j]);
        float g = tanhf(wi[2 * n + j] + wh[2 * n + j]), o = sigmoid(wi[3 * n + j] + wh[3 * n + j]);
        cell[j] = f * cell[j] + i * g;
        state[j] = o * tanhf(cell[j]);
    }
}

static void net_run(policy_cpu_t *d, const float *obs, double *actions)
{
    float a[MAX_HIDDEN], b[MAX_HIDDEN], wi[4 * MAX_HIDDEN], wh[4 * MAX_HIDDEN], *spare = a;
    _Static_assert((int)POLICY_CPU_MAX_OBS <= (int)MAX_HIDDEN, "the inputs fit in a layer buffer");
    for (size_t i = 0; i < d->obs; ++i)
        b[i] = (obs[i] - d->g_mean[i]) / d->g_std[i];
    const float *x = b;
    for (uint32_t i = 0; i < d->layers; ++i) {
        const net_layer_t *l = d->net + i;
        if (l->type == NET_DENSE) {
            layer(l->w, l->b, x, l->in, spare, l->out);
            activate(l->activation, spare, l->out);
            x = spare;
            spare = spare == a ? b : a;
            continue;
        }
        const size_t rows = (l->type == NET_GRU ? 3 : 4) * (size_t)l->out;
        layer(l->w, l->b, x, l->in, wi, rows);
        layer(l->wh, l->bh, l->state, l->out, wh, rows);
        if (l->type == NET_GRU)
            policy_gru_update(wi, wh, l->state, l->out);
        else
            lstm_update(wi, wh, l->state, l->out);
        x = l->state;
    }
    for (size_t i = 0; i < d->actions; ++i)
        actions[i] = x[i];
}

static void mlp_run(const policy_cpu_t *d, const float *obs, double *actions)
{
    float h0[MAX_HIDDEN], h1[MAX_HIDDEN], y0[MAX_HIDDEN], features[2 * MAX_HIDDEN + POLICY_CPU_FRAME];
    float out[MAX_HIDDEN];
    elu_layer(d->d0_w, d->d0_b, obs, d->obs, h0, d->drive[0]);
    elu_layer(d->d1_w, d->d1_b, h0, d->drive[0], h1, d->drive[1]);
    elu_layer(d->d2_w, d->d2_b, h1, d->drive[1], features, d->drive[2]);
    elu_layer(d->y0_w, d->y0_b, obs, POLICY_CPU_FRAME, y0, d->yaw[0]);
    elu_layer(d->y1_w, d->y1_b, y0, d->yaw[0], features + d->drive[2], d->yaw[1]);
    memcpy(features + d->drive[2] + d->yaw[1], obs, POLICY_CPU_FRAME * sizeof(*obs));
    layer(d->out_w, d->out_b, features, d->features, out, d->actions);
    for (size_t i = 0; i < d->actions; ++i)
        actions[i] = out[i];
}

/* the RBR1DRV driver of an RBR1MIX model */
static void driver_run(policy_cpu_t *d, const float *obs, double *actions)
{
    const float *mean = d->driver + 3 * POLICY_SWITCH_ACTIONS, *scale = mean + POLICY_MIX_OBS;
    float x[POLICY_MIX_OBS];
    for (size_t i = 0; i < POLICY_MIX_OBS; ++i)
        x[i] = (obs[i] - mean[i]) * scale[i];
    if (d->gru)
        gru_run(d, x, actions);
    else
        mlp_run(d, x, actions);
    for (size_t i = 0; i < POLICY_SWITCH_ACTIONS; ++i)
        actions[i] += d->driver[i];
}

static void drive_run(policy_cpu_t *d, const float *obs, bool restart, double *actions)
{
    if (restart)
        policy_drive_reset(d->filter);
    bool blocked = d->filter->blocked;
    float input[POLICY_MIX_OBS];
    policy_drive_step(d->filter, obs, input);
    gru_run(d, input, actions);
    for (size_t i = 0; i < d->actions; ++i)
        actions[i] = policy_clamp(actions[i], -1, 1);
    if (d->filter->blocked != blocked)
        fputs(blocked ? "[DRIVE] driving allowed\n" : "[DRIVE] fallen or leaning too far: speed 0\n", stderr);
}

static void switch_run(policy_cpu_t *d, const float *obs, bool restart, double *actions)
{
    policy_switch_t *s = d->mix;
    if (restart)
        policy_switch_reset(s);
    bool locked = s->locked;
    float input[POLICY_MIX_OBS];
    int expert = policy_switch_choose(s, obs, input);
    policy_cpu_t *gru = expert == POLICY_EXPERT_RECOVERY ? d->recovery : d;
    if (gru->gru && (restart || s->changed))
        memset(gru->state, 0, gru->hidden * sizeof(*gru->state));
    if (gru->driver)
        driver_run(gru, input, actions);
    else
        gru_run(gru, input, actions);
    policy_switch_blend(s, actions);
    if (s->changed)
        fputs(expert == POLICY_EXPERT_RECOVERY ? "[SWITCH] -> RECOVERY\n" : "[SWITCH] -> TERRAIN, speed 0\n", stderr);
    else if (locked && !s->locked)
        fputs("[SWITCH] driving allowed again\n", stderr);
}

/* A pause (over 0.1 s without a step) starts over from the state after opening. */
static void mix_run(policy_cpu_t *d, const float *obs, double *actions)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double now = ts.tv_sec + ts.tv_nsec * 1e-9;
    bool restart = d->last_run == 0 || now - d->last_run > 0.1;
    d->last_run = now;
    if (d->mix) {
        switch_run(d, obs, restart, actions);
        return;
    }
    if (restart)
        memset(d->state, 0, d->hidden * sizeof(*d->state));
    drive_run(d, obs, restart, actions);
}

void policy_cpu_run(policy_cpu_t *d, const float *obs, double *actions)
{
    if (d->filter || d->mix) {
        mix_run(d, obs, actions);
        return;
    }
    if (d->gru)
        gru_run(d, obs, actions);
    else if (d->net)
        net_run(d, obs, actions);
    else
        mlp_run(d, obs, actions);
}

/* ---- recovery20 selector (FORECAST_SELECTOR.pt as RBSEL001, README of pose100_2499_va_recovery20) ---------- */

enum { SELECTOR_IN = 18, SELECTOR_HIDDEN = 64, SELECTOR_OUT = 6 };

struct policy_selector {
    float mean[SELECTOR_IN], scale[SELECTOR_IN], sign, progress_weight, threshold;
    float w0[SELECTOR_HIDDEN * SELECTOR_IN], b0[SELECTOR_HIDDEN];
    float w1[SELECTOR_HIDDEN * SELECTOR_HIDDEN], b1[SELECTOR_HIDDEN];
    float w2[SELECTOR_OUT * SELECTOR_HIDDEN], b2[SELECTOR_OUT];
    double min_gx;                /* -sin(selector_min_pitch_deg) */
};

policy_selector_t *policy_selector_open(const policy_config_t *cfg, char error[POLICY_ERROR_SIZE])
{
    policy_selector_t *s = calloc(1, sizeof(*s));
    FILE *file = fopen(cfg->selector_path, "rb");
    char header[8];
    bool ok = s && file && fread(header, 1, 8, file) == 8 && memcmp(header, "RBSEL001", 8) == 0 &&
              read_floats(file, s->mean, SELECTOR_IN) && read_floats(file, s->scale, SELECTOR_IN) &&
              read_floats(file, &s->sign, 1) && read_floats(file, &s->progress_weight, 1) &&
              read_floats(file, &s->threshold, 1) &&
              read_floats(file, s->w0, sizeof(s->w0) / sizeof(float)) && read_floats(file, s->b0, SELECTOR_HIDDEN) &&
              read_floats(file, s->w1, sizeof(s->w1) / sizeof(float)) && read_floats(file, s->b1, SELECTOR_HIDDEN) &&
              read_floats(file, s->w2, sizeof(s->w2) / sizeof(float)) && read_floats(file, s->b2, SELECTOR_OUT) &&
              fgetc(file) == EOF;
    for (size_t i = 0; ok && i < SELECTOR_IN; ++i)
        ok = s->scale[i] != 0;
    if (file)
        fclose(file);
    if (!ok) {
        free(s);
        snprintf(error, POLICY_ERROR_SIZE, "invalid or unreadable RBSEL001 selector %.420s", cfg->selector_path);
        return NULL;
    }
    s->min_gx = -sin(cfg->selector_min_pitch_deg * (M_PI / 180));
    return s;
}

void policy_selector_close(policy_selector_t *s)
{
    free(s);
}

static void silu_layer(const float *w, const float *b, const float *in, size_t width, float *out, size_t height)
{
    for (size_t j = 0; j < height; ++j) {
        float z = b[j];
        for (size_t i = 0; i < width; ++i)
            z += w[j * width + i] * in[i];
        out[j] = z / (1 + expf(-z));
    }
}

int policy_selector_choose(const policy_selector_t *s, const double *frame, const double *base, const double *alt,
                           double out[6], double *score)
{
    /* features: frame[3:9] (gravity x y, leg errors LH RH LK RK), then the raw actions of base and alternate,
     * each LH RH LK RK LW RW (the actors give LW RW LH RH LK RK) */
    static const int order[6] = {2, 3, 4, 5, 0, 1};
    float x[SELECTOR_IN], h0[SELECTOR_HIDDEN], h1[SELECTOR_HIDDEN];
    for (size_t i = 0; i < 6; ++i) {
        x[i] = (float)frame[3 + i];
        x[6 + i] = (float)base[order[i]];
        x[12 + i] = (float)alt[order[i]];
    }
    for (size_t i = 0; i < SELECTOR_IN; ++i)
        x[i] = (x[i] - s->mean[i]) / s->scale[i];
    silu_layer(s->w0, s->b0, x, SELECTOR_IN, h0, SELECTOR_HIDDEN);
    silu_layer(s->w1, s->b1, h0, SELECTOR_HIDDEN, h1, SELECTOR_HIDDEN);
    for (size_t j = 0; j < SELECTOR_OUT; ++j) {
        float z = s->b2[j];
        for (size_t i = 0; i < SELECTOR_HIDDEN; ++i)
            z += s->w2[j * SELECTOR_HIDDEN + i] * h1[i];
        out[j] = 1 / (1 + exp(-(double)z));
    }
    /* [p15, approach15, time15, p11, approach11, time11]: the alternate only on a deep rear pitch with a better
     * forecast */
    *score = (out[3] - out[0]) + s->progress_weight * 0.5 * ((out[4] - out[1]) + (out[5] - out[2]));
    return frame[3] * s->sign <= s->min_gx && *score > s->threshold;
}
