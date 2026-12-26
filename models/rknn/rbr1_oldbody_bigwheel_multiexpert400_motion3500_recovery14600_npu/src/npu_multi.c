/* NPU: matrix products (int16). CPU: sigmoid, tanh, GRU memory (float32), the switching rule (switch_policy.c). See README.md */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rknn_api.h"
#include "npu_multi.h"
#include "switch_policy.h"
#define gru_step float_gru_step
#define gru_reset float_gru_reset
#include "gru_policy.c"          /* only its fast sigmoid is used */
#undef gru_step
#undef gru_reset
typedef struct { rknn_context c; int n_in, n_out; rknn_tensor_attr a[8]; rknn_tensor_mem *m[8]; float step[8], mean[SEL_IN], k[SEL_IN]; } net_t; /* tensors: inputs first, then outputs */
static net_t N[5];               /* 0, 1: gates of driving, get-up; 2: selector; 3, 4: their action layers */
static int failed; static switch_policy S; static selector_net dummy;
static int net_open(net_t *t, const char *dir, const char *name, const int *len, int n_in, int n_out)
{
    char path[512]; int r; snprintf(path, sizeof path, "%s/%s.rknn", dir, name); t->n_in = n_in; t->n_out = n_out;
    if ((r = rknn_init(&t->c, path, 0, 0, NULL))) { t->c = 0; return fprintf(stderr, "%s: rknn_init %d\n", path, r), -1; }
    for (int i = 0; i < n_in + n_out; i++) {
        rknn_tensor_attr *a = &t->a[i]; memset(a, 0, sizeof *a); a->index = i < n_in ? i : i - n_in;
        if ((r = rknn_query(t->c, i < n_in ? RKNN_QUERY_NATIVE_INPUT_ATTR : RKNN_QUERY_NATIVE_OUTPUT_ATTR, a, sizeof *a))) return fprintf(stderr, "%s: query %d\n", name, r), -1;
        t->step[i] = a->qnt_type == RKNN_TENSOR_QNT_DFP ? ldexpf(1.f, -a->fl) : a->scale;   /* the reported scale is exact (1/255, 1/32767): do not round it to a power of 2 */
        if (a->type != RKNN_TENSOR_INT16 || a->zp || a->n_elems != (unsigned)len[i] || !(t->step[i] > 0 && t->step[i] < 1)) return fprintf(stderr, "%s: unexpected tensor %d\n", name, i), -1;
        if (!(t->m[i] = rknn_create_mem(t->c, a->size_with_stride))) return -1;
        memset(t->m[i]->virt_addr, 0, a->size_with_stride); rknn_mem_sync(t->c, t->m[i], RKNN_MEMORY_SYNC_TO_DEVICE);   /* without this sync the first result is damaged */
        if ((r = rknn_set_io_mem(t->c, t->m[i], a))) return fprintf(stderr, "%s: set_io_mem %d\n", name, r), -1;
    }
    return 0;
}
static void net_run(net_t *t)
{
    int r = 0; for (int i = 0; i < t->n_in; i++) r |= rknn_mem_sync(t->c, t->m[i], RKNN_MEMORY_SYNC_TO_DEVICE);
    if (!r) r = rknn_run(t->c, NULL);
    for (int i = t->n_in; !r && i < t->n_in + t->n_out; i++) r = rknn_mem_sync(t->c, t->m[i], RKNN_MEMORY_SYNC_FROM_DEVICE);
    if (r) { failed = 1; fprintf(stderr, "npu run failed %d\n", r); }
}
static void put(net_t *t, const float *x, int n)
{
    int16_t *q = t->m[0]->virt_addr; float s = 1.f / t->step[0];
    for (int i = 0; i < n; i++) { float v = (x[i] - t->mean[i]) * t->k[i] * s; if (v != v) failed = 1; q[i] = v >= 32767.f ? 32767 : v <= -32767.f ? -32767 : (int16_t)lrintf(v); }
}
static void put_h(int16_t *q, const float *h) { for (int i = 0; i < 256; i++) { int v = (int)lrintf(h[i] * 32767.f); q[i] = v > 32767 ? 32767 : v < -32767 ? -32767 : v; } }
static void npu_gru_reset(gru_policy *g) { memset(g->h, 0, 256 * sizeof(float)); }
static void npu_gru_step(gru_policy *g, const float *in, float *a)
{
    net_t *t = &N[g->hidden], *l = &N[3 + g->hidden]; float *h = g->h; put(t, in, 109); put_h(t->m[1]->virt_addr, h); net_run(t);
    const int16_t *w[6]; for (int i = 0; i < 6; i++) w[i] = t->m[2 + i]->virt_addr;
    const float32x4_t one = vdupq_n_f32(1.f);
#define V(k) vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vld1_s16(w[k] + i))), t->step[2 + k])
    for (int i = 0; i < 256; i += 4) {
        float32x4_t r = vsigmoid(vaddq_f32(V(0), V(3))), z = vsigmoid(vaddq_f32(V(1), V(4))), u = vfmaq_f32(V(2), r, V(5)), n = vsubq_f32(vmulq_n_f32(vsigmoid(vaddq_f32(u, u)), 2.f), one);
        vst1q_f32(h + i, vfmaq_f32(n, z, vsubq_f32(vld1q_f32(h + i), n)));
    }
#undef V
    put_h(l->m[0]->virt_addr, h); net_run(l); const int16_t *q = l->m[1]->virt_addr; for (int i = 0; i < 6; i++) a[i] = q[i] * l->step[1];
}
static void npu_selector(const float *x, float *out)
{
    put(&N[2], x, SEL_IN); net_run(&N[2]); const int16_t *q = N[2].m[1]->virt_addr; for (int i = 0; i < 2; i++) out[i] = q[i] * N[2].step[1];
}
#define gru_step npu_gru_step
#define gru_reset npu_gru_reset
#include "switch_policy.c"
int npu_multi_open(const char *dir)
{
    static const int LG[8] = {109, 256, 256, 256, 256, 256, 256, 256}, LM[2] = {256, 6}, LS[2] = {129, 2}; static float mem[2][256] __attribute__((aligned(16))); char p[512], mg[8]; int bad = 0;
    npu_multi_close(); memset(&S, 0, sizeof S); snprintf(p, sizeof p, "%s/npu_policy.bin", dir); FILE *f = fopen(p, "rb"); if (!f) return fprintf(stderr, "no %s\n", p), -1;
    bad = fread(mg, 1, 8, f) != 8 || memcmp(mg, "RBR1NPU\1", 8) || fread(&S.p, 4, 17, f) != 17;
    for (int i = 0; i < 3 && !bad; i++) { unsigned n = i < 2 ? 109 : SEL_IN; bad = fread(N[i].mean, 4, n, f) != n || fread(N[i].k, 4, n, f) != n; }
    fclose(f); if (bad) return fprintf(stderr, "bad %s\n", p), -1;
    if (net_open(&N[0], dir, "motion_gates", LG, 2, 6) || net_open(&N[1], dir, "recovery_gates", LG, 2, 6) || net_open(&N[2], dir, "selector", LS, 1, 1) || net_open(&N[3], dir, "motion_mlp", LM, 1, 1) || net_open(&N[4], dir, "recovery_mlp", LM, 1, 1)) { npu_multi_close(); return -1; }
    S.sel = &dummy; for (int j = 0; j < 2; j++) { S.net[j].obs = 109; S.net[j].act = 6; S.net[j].hidden = j; S.net[j].h = mem[j]; }
    npu_multi_reset(); return 0;
}
void npu_multi_reset(void) { failed = 0; switch_reset(&S); }
int npu_multi_step(const float obs[109], float action[6]) { float a[8] = {0}; if (!N[4].c || failed) return -1; switch_step(&S, obs, a); if (failed) return -1; memcpy(action, a, 24); return S.mode; }
void npu_multi_close(void)
{
    for (int i = 0; i < 5; i++) { for (int j = 0; j < 8; j++) if (N[i].m[j]) { rknn_destroy_mem(N[i].c, N[i].m[j]); N[i].m[j] = 0; } if (N[i].c) { rknn_destroy(N[i].c); N[i].c = 0; } }
}
