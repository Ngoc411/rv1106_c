#include "switch_policy.h"
#include <stdlib.h>
#include <string.h>
#define DT 0.01f
#define DEG 57.29577951f
#define PI 3.14159265358979
static float rootf(float x) { return x > 0 ? __builtin_sqrtf(x) : 0; }
static float absf(float x) { return x < 0 ? -x : x; }
static float clampf(float x, float a, float b) { return x < a ? a : x > b ? b : x; }
static float at2(float yf, float xf)            /* atan2 without libm */
{
    double y = yf < 0 ? -(double)yf : yf, x = xf < 0 ? -(double)xf : xf, a, z, s, o = 0;
    if (x == 0 && y == 0) return 0;
    int swap = y > x; z = swap ? x / y : y / x;
    if (z > 0.4142135623730951) { z = (z - 1) / (z + 1); o = PI / 4; }
    s = z * z;
    a = o + z * (1 + s * (-1. / 3 + s * (1. / 5 + s * (-1. / 7 + s * (1. / 9 + s * (-1. / 11 + s * (1. / 13 + s * (-1. / 15 + s * (1. / 17)))))))));
    if (swap) a = PI / 2 - a;
    if (xf < 0) a = PI - a;
    return (float)(yf < 0 ? -a : a);
}
static void sincosd(double x, float *s, float *c)
{
    while (x > PI) x -= 2 * PI;
    while (x < -PI) x += 2 * PI;
    double h = x / 2, q = h * h;                /* half angle: |h| <= pi/2 */
    double sn = h * (1 + q * (-1. / 6 + q * (1. / 120 + q * (-1. / 5040 + q * (1. / 362880 + q * (-1. / 39916800 + q / 6227020800.))))));
    double cs = 1 + q * (-1. / 2 + q * (1. / 24 + q * (-1. / 720 + q * (1. / 40320 + q * (-1. / 3628800 + q * (1. / 479001600 - q / 87178291200.))))));
    *s = (float)(2 * sn * cs); *c = (float)(cs * cs - sn * sn);
}
/* SensorObserver + CommandFrame of the training, for one 25-number frame */
static void track(switch_track *t, const float *f, float gz, float radius, float vx, float wz, float *o)
{
    float wheel = 0.5f * (f[13] + f[14]);
    if (t->ready) { t->angle += t->prev_wheel * DT; t->yaw += f[2] * DT; }
    float pos = radius * (t->angle + at2(f[3], -gz) - 0.5f * (f[5] + f[6]) + 0.5f * (f[7] + f[8]));
    if (!t->ready) t->origin = pos;
    t->prev_wheel = wheel; t->ready = 1;
    float x = pos - t->origin; int stop = absf(vx) < 1e-6f;
    if (t->cready) t->desired += t->prev_wz * DT;
    if (stop && (absf(t->prev_vx) >= 1e-6f || !t->cready)) t->stop = x;
    memcpy(o, f, 23 * sizeof(float));
    o[15] = stop ? x - t->stop : 0;
    sincosd((double)t->yaw - t->desired, &o[17], &o[18]);
    o[23] = vx; o[24] = wz; t->cready = 1; t->prev_vx = vx; t->prev_wz = wz;
}
static void push(switch_track *t, const float *o)
{
    if (!t->filled) { for (int k = 0; k < 4; k++) memcpy(t->hist + 25 * k, o, 25 * sizeof(float)); t->filled = 1; return; }
    for (int i = 99; i >= 25; i--) t->hist[i] = t->hist[i - 25];
    memcpy(t->hist, o, 25 * sizeof(float));
}
/* level and quiet for some ticks: the speed signal comes back; stays until lean > 18 deg or 1.5 rad/s. Returns what it was before */
static int gate(switch_policy *s, float up, float w, float deg, float ticks, float rate)
{
    float x = deg * deg * 0.000304617420f, open = 1 - x / 2 * (1 - x / 12 * (1 - x / 30)); int need = (int)ticks, before = s->enabled;
    s->streak = (up >= open && w < rate) ? (s->streak < need ? s->streak + 1 : need) : 0;
    s->enabled = (before && up >= 0.951056516f && w < 1.5f) || s->streak >= need; return before;
}
static int gate_bad(float deg, float ticks, float rate) { return !(deg >= 2 && deg <= 18 && ticks >= 1 && ticks <= 500 && rate > 0 && rate <= 1.5f); }
#include "drive_part.c"
/* the trained selector: 129 numbers -> [how much to move the rule's score, how fast the change fades] */
static void selector(switch_policy *s, const float *obs, float lean, float ahead, float bias, int lock, float user, float *out)
{
    selector_net *g = s->sel; float x[SEL_IN], a[SEL_1], b[SEL_2]; const float *h = s->t[1].hist; unsigned k = 109;
    memcpy(x, s->t[0].hist, 100 * sizeof(float)); memcpy(x + 100, obs + 100, 9 * sizeof(float));
    for (int i = 15; i < 19; i++) x[k++] = h[i];
    x[k++] = s->mode; x[k++] = clampf(s->since / 100.f, 0, 5); x[k++] = clampf(s->calm / 100.f, 0, 2); x[k++] = bias; x[k++] = s->hold; x[k++] = lock; x[k++] = user / 2; x[k++] = s->fade / 30; x[k++] = lean / 30; x[k++] = ahead / 30;
    for (int i = 0; i < 6; i++) x[k++] = s->last[i];
    (void)a; (void)b; (void)g; npu_selector(x, out);   /* the float layers of the CPU version were here */
}
void switch_reset(switch_policy *s)
{
    switch_params p = s->p; drive_params d = s->d; int one = s->one; selector_net *sel = s->sel; gru_policy a = s->net[0], b = s->net[1];
    memset(s, 0, sizeof *s); s->p = p; s->d = d; s->one = one; s->sel = sel; if (one) s->hold = 1; s->net[0] = a; s->net[1] = b;
    s->gz = -1; s->since = 500; s->fade_all = 1; gru_reset(&s->net[0]); if (!one) gru_reset(&s->net[1]);
}
void switch_step(switch_policy *s, const float *obs, float *action)
{
    if (s->one) { drive_step(s, obs, action); return; }
    const switch_params *p = &s->p; const float *f = obs; float o[25], in[109], a[8]; const unsigned n = s->net[0].act;
    /* sign of gravity z (not in the 109 inputs) followed with the gyro, so upside down is not taken for upright */
    float mag = rootf(1 - f[3] * f[3] - f[4] * f[4]), guess = s->gz + DT * (f[3] * f[1] - f[4] * f[0]);
    s->gz = guess > 0 ? mag : -mag;
    /* drive command: 0 after a fall, ramped otherwise */
    float want[2] = {s->hold ? 0 : f[23], s->hold ? 0 : f[24]}, slew[2] = {p->slew_vx, p->slew_wz};
    for (int i = 0; i < 2; i++) s->cmd[i] = s->hold ? 0 : slew[i] > 0 ? s->cmd[i] + clampf(want[i] - s->cmd[i], -slew[i] * DT, slew[i] * DT) : want[i];
    /* terrain input: odometry and heading start again at every tick of recovery */
    switch_track *t = &s->t[0], *r = &s->t[1];
    if (s->mode) { t->ready = t->cready = 0; t->angle = t->yaw = t->desired = t->stop = t->prev_vx = t->prev_wz = 0; }
    track(t, f, s->gz, p->wheel_radius, s->cmd[0], s->cmd[1], o); push(t, o);
    /* recovery input: odometry only once level and quiet */
    float up = -s->gz, w = rootf(f[0] * f[0] + f[1] * f[1]);
    int before = gate(s, up, w, p->gate_deg, p->gate_ticks, p->gate_rate);
    s->weight = s->enabled ? clampf(s->weight + DT / 0.25f, 0, 1) : 0;
    r->ready = r->ready && before && s->enabled; r->cready = r->cready && s->enabled;
    if (!s->enabled) r->angle = r->yaw = 0;
    track(r, f, s->gz, p->wheel_radius, 0, 0, o);
    float speed = o[16]; for (int i = 15; i < 18; i++) o[i] *= s->weight;   /* speed: before the fade-in */
    o[18] = 1 + s->weight * (o[18] - 1); push(r, o);
    if (!s->enabled) for (int k = 0; k < 4; k++) { float *h = r->hist + 25 * k; h[15] = h[16] = h[17] = 0; h[18] = 1; }
    /* which model */
    float lean = DEG * at2(f[3], rootf(1 - f[3] * f[3])), side = DEG * at2(f[4], rootf(1 - f[4] * f[4])), rate = DEG * f[1];
    float meas = up < 0 ? 180 : rootf(lean * lean + side * side), ahead = absf(lean + rate * p->ahead_s), v = s->enabled ? speed : 0;
    s->lean = lean; s->ahead = ahead; s->calm = s->enabled ? s->calm + 1 : 0;
    int was = s->mode; float pick[2] = {0, 0};
    if (s->sel) {                                    /* trained selector on top of the same rule */
        float m2 = rootf(lean * lean + side * side), far = lean * rate > 0 ? ahead / p->ahead_deg : 0, go = 2 * ((m2 / p->trip_deg > far ? m2 / p->trip_deg : far) - 1), back = s->enabled && absf(v) < p->back_speed ? (100 * p->calm_s - s->calm) / 50 : 1;
        float bias = clampf(was ? back : go, -1, 1), user = s->hold ? f[23] : s->cmd[0]; int lock = was && (absf(user) > p->max_stick || s->since < 30);
        selector(s, obs, lean, ahead, bias, lock, user, pick); s->mode = pick[0] + bias > 0 || lock || (was && !s->enabled);   /* never back to driving while leaning or swaying */
    } else if (!was) s->mode = meas > p->trip_deg || (lean * rate > 0 && ahead > p->ahead_deg);
    else if (s->since >= (int)(p->min_recovery_s * 100 + 0.5f) && absf(f[23]) <= p->max_stick)
        s->mode = !(s->enabled && s->calm >= (int)(p->calm_s * 100 + 0.5f) && absf(v) < p->back_speed);
    int change = s->mode != was; gru_policy *g = &s->net[s->mode];
    if (change) { gru_reset(g); s->changes++; }     /* the model that was off starts with an empty memory */
    if (s->mode) s->hold = 1;
    /* driving again: terrain steady, and the stick was let go once */
    if (absf(f[23]) < p->release_stick && absf(f[24]) < p->release_stick) s->let_go = 1;
    if (s->mode) s->let_go = 0;
    if (s->hold && !s->mode && !change && s->let_go && p->release_s >= 0 && s->since >= p->release_s * 100) s->hold = 0;
    s->since = change ? 0 : s->since + 1;
    memcpy(in, s->t[s->mode].hist, 100 * sizeof(float)); memcpy(in + 100, obs + 100, 9 * sizeof(float)); if (s->mode) in[108] = 0;
    gru_step(g, in, a);
    if (change) { s->fade_all = clampf(100 * ((s->mode ? p->fade_go_s : p->fade_back_s) + (s->sel ? 0.2f * pick[1] : 0)), 1, 60); s->fade = s->fade_all; }
    else s->fade = s->fade > 1 ? s->fade - 1 : 0;
    for (unsigned i = 0; i < n; i++) {
        float x = clampf(a[i], -1, 1);
        if (change) s->off[i] = s->last[i] - x;
        action[i] = s->last[i] = clampf(x + s->off[i] * (s->fade / s->fade_all), -1, 1);
    }
}
int switch_load(switch_policy *s, FILE *f)
{
    unsigned n; float *q = (float *)&s->p; memset(s, 0, sizeof *s);
    if (fread(&n, 4, 1, f) != 1) return -1;
    s->p.gate_deg = s->d.gate_deg = 10; s->p.gate_ticks = s->d.gate_ticks = 35; s->p.gate_rate = s->d.gate_rate = 0.55f;   /* old files */
    if (n == sizeof s->d / 4 || n == sizeof s->d / 4 - 4) {            /* one network: the 12 numbers of drive_params, then the network */
        q = (float *)&s->d; if (fread(q, 4, n, f) != n) return -1;
        for (unsigned i = 0; i < n; i++) if (!(q[i] > -1000 && q[i] < 1000)) return -2;
        if (n < sizeof s->d / 4) s->d.coast_step = s->d.vx_step;
        if (gate_bad(s->d.gate_deg, s->d.gate_ticks, s->d.gate_rate)) return -2;
        if (gru_load_stream(&s->net[0], f) || s->net[0].obs != 109 || s->net[0].act != 6) return -3;
        s->one = 1; s->p.wheel_radius = s->d.wheel_radius; switch_reset(s); return 0;
    }
    int full = sizeof s->p / 4, chosen = n == (unsigned)full + 1 || n == (unsigned)full - 2; float inputs = 0; n -= chosen;
    if ((n != (unsigned)full && n != (unsigned)full - 3) || fread(q, 4, n, f) != n) return -1;
    for (unsigned i = 0; i < n; i++) if (!(q[i] > -1000 && q[i] < 1000)) return -2;
    if (gate_bad(s->p.gate_deg, s->p.gate_ticks, s->p.gate_rate)) return -2;
    if (chosen && fread(&inputs, 4, 1, f) != 1) return -4;
    for (int i = 0; i < 2; i++) if (gru_load_stream(&s->net[i], f) || s->net[i].obs != 109 || s->net[i].act != 6) return -3;
    if (chosen) {
        s->sel = malloc(sizeof *s->sel);
        if (inputs != SEL_IN || !s->sel || fread(s->sel, sizeof *s->sel, 1, f) != 1) return -4;
    }
    switch_reset(s);
    return 0;
}
