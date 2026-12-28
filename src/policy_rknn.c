/* One .rknn on the NPU, with or without states. See policy_rknn.h. */
#include "policy_rknn.h"
#include "rknn_lib.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_IO = 16 };

typedef struct {
    rknn_mem_t *mem;
    rknn_attr_t logical, native;
    double scale;
    int32_t zero;
} tensor_t;

typedef struct {
    tensor_t *in, *out;
    float *values;                          /* what the next tick gets */
} state_t;

struct policy_rknn {
    rknn_lib_t lib;
    rknn_context_t context;
    void *binary;
    char api[256], driver[256];
    uint32_t n_in, n_out, n_states;
    tensor_t in[MAX_IO], out[MAX_IO];
    tensor_t *input, *output;               /* the observation and the action */
    state_t states[MAX_IO];
};

static bool success(int result, const char *operation, char *error)
{
    if (result == 0)
        return true;
    snprintf(error, POLICY_ERROR_SIZE, "%s failed (%d)", operation, result);
    return false;
}

static bool query_tensor(policy_rknn_t *m, tensor_t *t, uint32_t index, bool input, char *error)
{
    t->logical.index = t->native.index = index;
    return success(m->lib.query(m->context, input ? QUERY_INPUT : QUERY_OUTPUT, &t->logical, sizeof(t->logical)),
                   "query logical tensor", error) &&
           success(m->lib.query(m->context, input ? QUERY_NATIVE_INPUT : QUERY_NATIVE_OUTPUT, &t->native,
                                sizeof(t->native)), "query native tensor", error);
}

static bool open_tensor(policy_rknn_t *m, tensor_t *t, bool input, char *error)
{
    rknn_attr_t *a = &t->native;
    const uint32_t expected = t->logical.n_elems;
    bool spatial = (a->format == TENSOR_NC1HWC2 && a->n_dims == 5 && (a->dims[2] != 1 || a->dims[3] != 1)) ||
                   (a->format == TENSOR_NHWC && a->n_dims == 4 && (a->dims[1] != 1 || a->dims[2] != 1));
    uint32_t bytes = a->size_with_stride ? a->size_with_stride : a->size;
    if (!expected || a->n_elems < expected || a->type != TENSOR_INT16 || spatial || a->n_dims > 16 ||
        t->logical.n_dims > 16 || bytes / sizeof(int16_t) < expected) {
        snprintf(error, POLICY_ERROR_SIZE,
                 "RKNN %s %.60s requires contiguous int16 values (runtime reports %u logical, %u native; type %d)",
                 input ? "input" : "output", t->logical.name, expected, a->n_elems, a->type);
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
        snprintf(error, POLICY_ERROR_SIZE, "invalid RKNN quantization of tensor %.60s", t->logical.name);
        return false;
    }
    t->mem = m->lib.create_mem(m->context, bytes);
    if (!t->mem || !t->mem->address || t->mem->size < bytes) {
        snprintf(error, POLICY_ERROR_SIZE, "rknn_create_mem failed for %s %.60s", input ? "input" : "output",
                 t->logical.name);
        return false;
    }
    /* outputs too: without this first sync the first result is damaged */
    memset(t->mem->address, 0, bytes);
    a->pass_through = 1;
    return success(m->lib.mem_sync(m->context, t->mem, SYNC_TO_NPU), "rknn_mem_sync", error) &&
           success(m->lib.set_io_mem(m->context, t->mem, a), "rknn_set_io_mem", error);
}

static tensor_t *by_name(tensor_t *list, uint32_t count, const char *name)
{
    for (uint32_t i = 0; i < count; ++i)
        if (strcmp(list[i].logical.name, name) == 0)
            return list + i;
    return NULL;
}

static bool in_use(const policy_rknn_t *m, const tensor_t *t)
{
    if (t == m->input || t == m->output)
        return true;
    for (uint32_t i = 0; i < m->n_states; ++i)
        if (t == m->states[i].in || t == m->states[i].out)
            return true;
    return false;
}

/* The only tensor of this size that has no use yet; NULL: none or several */
static tensor_t *by_size(const policy_rknn_t *m, tensor_t *list, uint32_t count, size_t size)
{
    tensor_t *found = NULL;
    for (uint32_t i = 0; i < count; ++i)
        if (list[i].logical.n_elems == size && !in_use(m, list + i)) {
            if (found)
                return NULL;
            found = list + i;
        }
    return found;
}

/* The observation input or the action output */
static tensor_t *find(const policy_rknn_t *m, tensor_t *list, uint32_t count, const char *wanted,
                      const char *const usual[3], size_t size, const char *what, char *error)
{
    tensor_t *t = NULL;
    if (wanted[0]) {
        t = by_name(list, count, wanted);
    } else if (count == 1) {
        t = list;
    } else {
        for (size_t i = 0; !t && i < 3; ++i) {
            t = by_name(list, count, usual[i]);
            if (t && t->logical.n_elems != size)
                t = NULL;
        }
        if (!t)
            t = by_size(m, list, count, size);
    }
    if (t && t->logical.n_elems == size)
        return t;
    size_t used = (size_t)snprintf(error, POLICY_ERROR_SIZE, "policy.json needs %s %.60s with %zu values, the .rknn has:",
                                   what, wanted, size);
    for (uint32_t i = 0; i < count && used < POLICY_ERROR_SIZE; ++i)
        used += (size_t)snprintf(error + used, POLICY_ERROR_SIZE - used, " %.40s[%u]", list[i].logical.name,
                                 list[i].logical.n_elems);
    return NULL;
}

static tensor_t *next_of(policy_rknn_t *m, const tensor_t *in)
{
    static const char *const forms[] = {"%s_next", "%s_out", "next_%s", "%sn"};
    for (size_t i = 0; i < sizeof(forms) / sizeof(*forms); ++i) {
        char name[300];
        snprintf(name, sizeof(name), forms[i], in->logical.name);
        tensor_t *t = by_name(m->out, m->n_out, name);
        if (t && t->logical.n_elems == in->logical.n_elems && !in_use(m, t))
            return t;
    }
    return by_size(m, m->out, m->n_out, in->logical.n_elems);
}

static bool add_state(policy_rknn_t *m, tensor_t *in, tensor_t *out, char *error)
{
    if (!in || !out || in_use(m, in) || in_use(m, out) || in->logical.n_elems != out->logical.n_elems) {
        snprintf(error, POLICY_ERROR_SIZE, "RKNN state input %.60s has no clear output for its next value: name the "
                 "pairs in policy.json, \"policy\": {\"states\": [[\"input\", \"output\"]]}",
                 in ? in->logical.name : "(not in the .rknn)");
        return false;
    }
    state_t *s = m->states + m->n_states;
    if (!(s->values = calloc(in->logical.n_elems, sizeof(*s->values)))) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot allocate the RKNN states");
        return false;
    }
    s->in = in;
    s->out = out;
    ++m->n_states;
    return true;
}

static bool match_tensors(policy_rknn_t *m, const policy_config_t *cfg, char *error)
{
    static const char *const inputs[3] = {"obs", "input", "observation"};
    static const char *const outputs[3] = {"action", "actions", "output"};
    /* the pairs by name first: a state may have as many values as the action */
    for (size_t i = 0; i < cfg->n_rknn_states; ++i)
        if (!add_state(m, by_name(m->in, m->n_in, cfg->rknn_states[i][0]),
                       by_name(m->out, m->n_out, cfg->rknn_states[i][1]), error))
            return false;
    m->input = find(m, m->in, m->n_in, cfg->rknn_input, inputs, cfg->n_obs, "an observation input", error);
    m->output = m->input ? find(m, m->out, m->n_out, cfg->rknn_output, outputs, cfg->n_actions, "an action output",
                                error) : NULL;
    if (!m->input || !m->output)
        return false;
    for (size_t i = 0; i < m->n_states; ++i)
        if (m->states[i].in == m->input || m->states[i].out == m->output) {
            snprintf(error, POLICY_ERROR_SIZE, "policy.states uses the observation input or the action output");
            return false;
        }
    for (uint32_t i = 0; i < m->n_in; ++i)
        if (!in_use(m, m->in + i) && !add_state(m, m->in + i, next_of(m, m->in + i), error))
            return false;
    return true;
}

static bool model_init(policy_rknn_t *m, const policy_config_t *cfg, char *error)
{
    if (!rknn_lib_load(&m->lib, cfg->model_path, &m->context, &m->binary, error))
        return false;
    uint32_t counts[2] = {0};
    char version[512] = {0};
    if (!success(m->lib.query(m->context, QUERY_VERSION, version, sizeof(version)), "query SDK version", error) ||
        !success(m->lib.query(m->context, QUERY_IO, counts, sizeof(counts)), "query RKNN I/O", error))
        return false;
    snprintf(m->api, sizeof(m->api), "%.255s", version);
    snprintf(m->driver, sizeof(m->driver), "%.255s", version + 256);
    if (!counts[0] || !counts[1] || counts[0] > MAX_IO || counts[1] > MAX_IO) {
        snprintf(error, POLICY_ERROR_SIZE, "the .rknn has %u inputs and %u outputs (1 to %d are supported)", counts[0],
                 counts[1], MAX_IO);
        return false;
    }
    m->n_in = counts[0];
    m->n_out = counts[1];
    for (uint32_t i = 0; i < m->n_in; ++i)
        if (!query_tensor(m, m->in + i, i, true, error))
            return false;
    for (uint32_t i = 0; i < m->n_out; ++i)
        if (!query_tensor(m, m->out + i, i, false, error))
            return false;
    if (!match_tensors(m, cfg, error))
        return false;
    for (uint32_t i = 0; i < m->n_in; ++i)
        if (!open_tensor(m, m->in + i, true, error))
            return false;
    for (uint32_t i = 0; i < m->n_out; ++i)
        if (!open_tensor(m, m->out + i, false, error))
            return false;
    policy_rknn_reset(m);
    return true;
}

policy_rknn_t *policy_rknn_open(const policy_config_t *cfg, const char *library, char error[POLICY_ERROR_SIZE])
{
    policy_rknn_t *model = calloc(1, sizeof(*model));
    if (!model) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot allocate RKNN model");
        return NULL;
    }
    if (rknn_lib_open(&model->lib, library, error) && model_init(model, cfg, error))
        return model;
    policy_rknn_close(model);
    return NULL;
}

void policy_rknn_close(policy_rknn_t *m)
{
    if (!m)
        return;
    if (m->context) {
        for (uint32_t i = 0; i < MAX_IO; ++i) {
            if (m->in[i].mem)
                m->lib.destroy_mem(m->context, m->in[i].mem);
            if (m->out[i].mem)
                m->lib.destroy_mem(m->context, m->out[i].mem);
        }
        m->lib.destroy(m->context);
    }
    for (uint32_t i = 0; i < m->n_states; ++i)
        free(m->states[i].values);
    rknn_lib_close(&m->lib);
    free(m->binary);
    free(m);
}

void policy_rknn_describe(const policy_rknn_t *m, char *text, size_t size)
{
    int used = snprintf(text, size,
                        "RKNN API %.60s driver %.60s; %u int16 (scale %.9g, zp %d) -> %u int16 (scale %.9g, zp %d)",
                        m->api, m->driver, m->input->logical.n_elems, m->input->scale, m->input->zero,
                        m->output->logical.n_elems, m->output->scale, m->output->zero);
    for (uint32_t i = 0; i < m->n_states && used >= 0 && (size_t)used < size; ++i)
        used += snprintf(text + used, size - (size_t)used, "; state %.30s <- %.30s [%u]", m->states[i].in->logical.name,
                         m->states[i].out->logical.name, m->states[i].in->logical.n_elems);
}

int16_t *policy_rknn_input(policy_rknn_t *model, double *scale, int32_t *zero)
{
    *scale = model->input->scale;
    *zero = model->input->zero;
    return model->input->mem->address;
}

const int16_t *policy_rknn_output(const policy_rknn_t *model, double *scale, int32_t *zero)
{
    *scale = model->output->scale;
    *zero = model->output->zero;
    return model->output->mem->address;
}

void policy_rknn_reset(policy_rknn_t *m)
{
    for (uint32_t i = 0; i < m->n_states; ++i)
        memset(m->states[i].values, 0, m->states[i].in->logical.n_elems * sizeof(float));
}

static int16_t state_units(float value, float scale, int32_t zero)
{
    float units = value / scale;
    units += (float)zero + (units < 0 ? -.5f : .5f);
    return units >= INT16_MAX ? INT16_MAX : units <= -INT16_MAX ? -INT16_MAX : (int16_t)units;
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
    for (uint32_t k = 0; k < m->n_states; ++k) {
        const state_t *s = m->states + k;
        int16_t *to = s->in->mem->address;
        const float scale = (float)s->in->scale;
        for (uint32_t i = 0; i < s->in->logical.n_elems; ++i)
            to[i] = state_units(s->values[i], scale, s->in->zero);
    }
    for (uint32_t i = 0; i < m->n_in; ++i)
        if (!success(m->lib.mem_sync(m->context, m->in[i].mem, SYNC_TO_NPU), "rknn_mem_sync input", error))
            return -1;
    double synced = phases ? rknn_clock() : 0;
    if (!success(m->lib.run(m->context, NULL), "rknn_run", error))
        return -1;
    double inferred = phases ? rknn_clock() : 0;
    if (!success(m->lib.mem_sync(m->context, m->output->mem, SYNC_FROM_NPU), "rknn_mem_sync output", error))
        return -1;
    for (uint32_t k = 0; k < m->n_states; ++k) {
        state_t *s = m->states + k;
        if (!success(m->lib.mem_sync(m->context, s->out->mem, SYNC_FROM_NPU), "rknn_mem_sync state", error))
            return -1;
        const int16_t *from = s->out->mem->address;
        const float scale = (float)s->out->scale;
        for (uint32_t i = 0; i < s->out->logical.n_elems; ++i)
            s->values[i] = (float)(from[i] - s->out->zero) * scale;
    }
    if (phases) {
        phases[0] = synced - start;
        phases[1] = inferred - synced;
        phases[2] = rknn_clock() - inferred;
    }
    return 0;
}
