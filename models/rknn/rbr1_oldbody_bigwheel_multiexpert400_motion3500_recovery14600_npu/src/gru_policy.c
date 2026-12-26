#include "gru_policy.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

static const char MAGIC[8] = {'R', 'B', 'R', '1', 'G', 'R', 'U', 1};

/* Weights are stored in panels of 8 rows, column after column (missing rows are zero), so a product reads
 * memory as one sequential stream: the weights do not fit in the 128 KB L2 of the RV1106. */
#ifndef PF
#define PF 256 /* prefetch distance [bytes] */
#endif
static size_t panel_size(size_t rows, size_t cols) { return ((rows + 7) & ~(size_t)7) * cols; }

static void pack(float *dst, const float *src, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < cols; c++) dst[(r & ~(size_t)7) * cols + c * 8 + (r & 7)] = src[r * cols + c];
}

/* y = W x + b; y and b hold a multiple of 8 values */
static void linear(const float *restrict w, const float *restrict b, const float *restrict x, float *restrict y,
                   unsigned rows, unsigned cols)
{
    for (unsigned r = 0; r < rows; r += 8, b += 8, y += 8) {
        unsigned c = 0;
#ifdef __ARM_NEON
        float32x4_t a0 = vld1q_f32(b), a1 = vld1q_f32(b + 4), c0 = vdupq_n_f32(0), c1 = c0;
        for (; c + 4 <= cols; c += 4, w += 32) {
            float32x4_t v = vld1q_f32(x + c);
            float32x2_t lo = vget_low_f32(v), hi = vget_high_f32(v);
            __builtin_prefetch((const char *)w + PF);
            a0 = vmlaq_lane_f32(a0, vld1q_f32(w), lo, 0);
            a1 = vmlaq_lane_f32(a1, vld1q_f32(w + 4), lo, 0);
            c0 = vmlaq_lane_f32(c0, vld1q_f32(w + 8), lo, 1);
            c1 = vmlaq_lane_f32(c1, vld1q_f32(w + 12), lo, 1);
            __builtin_prefetch((const char *)w + PF + 64);
            a0 = vmlaq_lane_f32(a0, vld1q_f32(w + 16), hi, 0);
            a1 = vmlaq_lane_f32(a1, vld1q_f32(w + 20), hi, 0);
            c0 = vmlaq_lane_f32(c0, vld1q_f32(w + 24), hi, 1);
            c1 = vmlaq_lane_f32(c1, vld1q_f32(w + 28), hi, 1);
        }
        for (; c < cols; c++, w += 8) {
            a0 = vmlaq_n_f32(a0, vld1q_f32(w), x[c]);
            a1 = vmlaq_n_f32(a1, vld1q_f32(w + 4), x[c]);
        }
        vst1q_f32(y, vaddq_f32(a0, c0));
        vst1q_f32(y + 4, vaddq_f32(a1, c1));
#else
        float s[8];
        memcpy(s, b, sizeof s);
        for (; c < cols; c++, w += 8)
            for (int k = 0; k < 8; k++) s[k] += w[k] * x[c];
        memcpy(y, s, sizeof s);
#endif
    }
}

#ifdef __ARM_NEON
static inline float32x4_t vexp(float32x4_t x)
{   /* cephes expf */
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    float32x4_t f = vmulq_n_f32(x, 1.44269504088896341f);
    float32x4_t half = vbslq_f32(vdupq_n_u32(0x80000000u), f, vdupq_n_f32(0.5f));
    int32x4_t n = vcvtq_s32_f32(vaddq_f32(f, half));
    float32x4_t k = vcvtq_f32_s32(n);
    x = vfmsq_f32(x, k, vdupq_n_f32(0.693359375f));
    x = vfmsq_f32(x, k, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, x);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, x);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, x);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, x);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, x);
    p = vfmaq_f32(x, p, vmulq_f32(x, x));
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(n, 23)));
}
static inline float32x4_t vrecip(float32x4_t d)
{
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return vmulq_f32(r, vrecpsq_f32(d, r));
}
static inline float32x4_t vsigmoid(float32x4_t x)
{
    return vrecip(vaddq_f32(vdupq_n_f32(1.0f), vexp(vnegq_f32(x))));
}
#endif

static void elu(float *v, unsigned n)
{
    unsigned i = 0;
#ifdef __ARM_NEON
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(v + i);
        uint32x4_t pos = vcgeq_f32(x, vdupq_n_f32(0));
        vst1q_f32(v + i, vbslq_f32(pos, x, vsubq_f32(vexp(x), vdupq_n_f32(1.0f))));
    }
#endif
    for (; i < n; i++) if (v[i] < 0) v[i] = expf(v[i]) - 1.0f;
}

void gru_step(gru_policy *p, const float *obs, float *action)
{
    const unsigned H = p->hidden;
    for (unsigned i = 0; i < p->obs; i++) p->x[i] = (obs[i] - p->mean[i]) * p->inv_std[i];
    linear(p->w_ih, p->b_ih, p->x, p->gi, 3 * H, p->obs);
    linear(p->w_hh, p->b_hh, p->h, p->gh, 3 * H, H);
    const float *ir = p->gi, *iz = ir + H, *in = iz + H, *hr = p->gh, *hz = hr + H, *hn = hz + H;
    float *h = p->h;
    unsigned i = 0;
#ifdef __ARM_NEON
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= H; i += 4) {
        float32x4_t r = vsigmoid(vaddq_f32(vld1q_f32(ir + i), vld1q_f32(hr + i)));
        float32x4_t z = vsigmoid(vaddq_f32(vld1q_f32(iz + i), vld1q_f32(hz + i)));
        float32x4_t a = vfmaq_f32(vld1q_f32(in + i), r, vld1q_f32(hn + i));
        /* tanh(a) = 2 sigmoid(2a) - 1 */
        float32x4_t n = vsubq_f32(vmulq_n_f32(vsigmoid(vaddq_f32(a, a)), 2.0f), one);
        float32x4_t o = vld1q_f32(h + i);
        vst1q_f32(h + i, vfmaq_f32(n, z, vsubq_f32(o, n)));
    }
#endif
    for (; i < H; i++) {
        float r = 1.0f / (1.0f + expf(-(ir[i] + hr[i]))), z = 1.0f / (1.0f + expf(-(iz[i] + hz[i])));
        float n = tanhf(in[i] + r * hn[i]);
        h[i] = n + z * (h[i] - n);
    }
    linear(p->w[0], p->b[0], h, p->y1, p->n1, H);          elu(p->y1, p->n1);
    linear(p->w[1], p->b[1], p->y1, p->y2, p->n2, p->n1);  elu(p->y2, p->n2);
    linear(p->w[2], p->b[2], p->y2, p->y3, p->n3, p->n2);  elu(p->y3, p->n3);
    linear(p->w[3], p->b[3], p->y3, p->y4, p->act, p->n3);
    memcpy(action, p->y4, p->act * sizeof(float));
}

void gru_reset(gru_policy *p) { memset(p->h, 0, p->hidden * sizeof(float)); }
void gru_free(gru_policy *p) { free(p->mem); memset(p, 0, sizeof *p); }

int gru_load_stream(gru_policy *p, FILE *f)
{
    memset(p, 0, sizeof *p);
    char magic[8];
    uint32_t d[6];
    float *tmp = NULL;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, MAGIC, 8) || fread(d, 4, 6, f) != 6) goto bad;
    for (int i = 0; i < 6; i++) if (!d[i] || d[i] > 4096) goto bad;
    p->obs = d[0]; p->hidden = d[1]; p->n1 = d[2]; p->n2 = d[3]; p->n3 = d[4]; p->act = d[5];
    const size_t H = d[1], G = 3 * H;
    const size_t size[14] = {d[0], d[0], G * d[0], G * H, G, G, d[2] * H, d[2], (size_t)d[3] * d[2], d[3],
                             (size_t)d[4] * d[3], d[4], (size_t)d[5] * d[4], d[5]};
    float **dst[14] = {&p->mean, &p->inv_std, &p->w_ih, &p->w_hh, &p->b_ih, &p->b_hh, &p->w[0], &p->b[0],
                       &p->w[1], &p->b[1], &p->w[2], &p->b[2], &p->w[3], &p->b[3]};
    const size_t scratch[8] = {H, d[0], G, G, d[2], d[3], d[4], d[5]};
    const size_t cols[14] = {0, 0, d[0], H, 0, 0, H, 0, d[2], 0, d[3], 0, d[4], 0}; /* 0 = vector */
    float **sdst[8] = {&p->h, &p->x, &p->gi, &p->gh, &p->y1, &p->y2, &p->y3, &p->y4};
    size_t total = 0, largest = 0;
#define PAD(n) (((n) + 15) & ~(size_t)15)
    for (int i = 0; i < 14; i++) {
        total += PAD(cols[i] ? panel_size(size[i] / cols[i], cols[i]) : size[i]);
        if (size[i] > largest) largest = size[i];
    }
    for (int i = 0; i < 8; i++) total += PAD(scratch[i]);
    if (posix_memalign(&p->mem, 64, total * sizeof(float))) { p->mem = NULL; goto bad; }
    if (!(tmp = malloc(largest * sizeof(float)))) goto bad;
    float *q = p->mem;
    memset(q, 0, total * sizeof(float));
    for (int i = 0; i < 8; i++) { *sdst[i] = q; q += PAD(scratch[i]); }
    for (int i = 0; i < 14; i++) {
        if (fread(tmp, 4, size[i], f) != size[i]) goto bad;
        for (size_t k = 0; k < size[i]; k++) if (!isfinite(tmp[k])) goto bad;
        *dst[i] = q;
        if (cols[i]) {
            pack(q, tmp, size[i] / cols[i], cols[i]);
            q += PAD(panel_size(size[i] / cols[i], cols[i]));
        } else {
            memcpy(q, tmp, size[i] * sizeof(float));
            q += PAD(size[i]);
        }
    }
    free(tmp);
    return 0;
bad:
    free(tmp);
    gru_free(p);
    return -2;
}
void gru_elu(float *v, unsigned n) { elu(v, n); }
