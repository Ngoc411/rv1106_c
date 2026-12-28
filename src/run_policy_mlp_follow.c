/*
 * run_policy_mlp_follow: balance with the CPU policy (as run_with_camera_rl-cpu) and follow one person.
 *
 *   camera process (forked, nice 10):
 *       V4L2 /dev/video11 NV12 (default 576x324, the follow model's training image) + librkaiq 3A
 *       -> YOLOv8n person on the NPU (camera_yolo.c, --yolo-fps, default 10 as in training)
 *       -> ByteTrack (C port of the handoff's tracker without ReID) -> the followed track
 *       -> one report per detector frame through a pipe; optional MJPEG preview (--stream PORT) and
 *          recording of the same frames to an .mkv (--record)
 *   this process (the balance runner, SCHED_FIFO): run_policy_main's control loop calls follow_command()
 *       every cycle: IMU pitch/yaw history, wheel ground speeds and the camera reports -> one 18-value frame
 *       every 50 ms, 10 frames oldest first -> trackingRL follow MLP (CPU) -> [vx, wz] clamped to the limits,
 *       low-pass filtered (--follow-vx-alpha, --follow-wz-alpha; default off), slewed as in training
 *       (FOLLOW_NET_* in config/limits.h) -> the balance policy's command (replaces the gamepad's).
 *
 * The follow model and its observation are specified in trackingRL_2500_wheel_inputs_handoff/README.md;
 * the weights come from tools/export_follow_cpu.py (models/trackingRL_2500_follow/follow.f32).
 * Everything after the follow options goes to the CPU runner unchanged (see --help).
 */
#define _GNU_SOURCE
#include "camera_yolo.h"
#include "config/camera.h"
#include "config/follow.h"
#include "config/robot.h"
#include "config/runner.h"
#include "policy_cpu.h"
#include "run_policy.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

/* ---------------- the follow model's contract (handoff README, env.yaml) ---------------- */
#define FOLLOW_HISTORY 10               /* frames, oldest first */
#define FOLLOW_FRAME 18                 /* values per frame */
#define FOLLOW_INPUTS (FOLLOW_HISTORY * FOLLOW_FRAME)
#define CUT_TOLERANCE_PX 2.0            /* YOLO boxes are clamped to the frame: an edge this close is cut */

#define REPORT_MAGIC 0x524c4f46u        /* "FOLR" */
#define MAX_LAYERS 8
#define MAX_WIDTH 1024

typedef struct {
    const char *model, *yolo_model, *log_path, *record_dir;
    double yolo_fps, fov_y_deg, mount_pitch_deg, camera_height, stream_fps;
    double vx_alpha, wz_alpha;          /* output low-pass per 50 ms tick: y += alpha (x - y); 1 = off */
    int width, height, stream_port;
    speed_limits_t limits;              /* config/limits.h, --max-speed */
    bool dry, camera_test;
    bool moving_rows;                   /* floor rows follow the robot's pitch (as trained); else fixed */
} follow_options_t;

/* One camera report per detector frame. Fits in PIPE_BUF, so each write is atomic. */
typedef struct {
    uint32_t magic, frame;
    double capture;                     /* CLOCK_MONOTONIC s when the frame was captured */
    float box[4];                       /* followed target's detector box: left, top, right, bottom (0..1) */
    int32_t width, height;              /* camera frame in pixels */
    int32_t target, found;              /* track id followed (0 none); 1 = matched in this frame */
    int32_t tracks, detections;
    float fps, yolo_ms;
} report_t;

static double mono(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double clampd(double v, double lo, double hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

/* =========================================================================================== */
/* follow MLP (CPU)                                                                             */
/* =========================================================================================== */
typedef struct {
    uint32_t layers, sizes[MAX_LAYERS + 1];
    const float *w[MAX_LAYERS], *b[MAX_LAYERS];
    float *data;
} follow_mlp_t;

static int mlp_load(follow_mlp_t *m, const char *path)
{
    memset(m, 0, sizeof(*m));
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "follow model %s: %s\n", path, strerror(errno));
        return -1;
    }
    char magic[8];
    uint32_t head[5];
    bool ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, "FOLWF32\0", 8) == 0 && fread(head, 4, 5, f) == 5 &&
              head[0] == FOLLOW_INPUTS && head[1] == 2 && head[2] == FOLLOW_HISTORY && head[3] == FOLLOW_FRAME &&
              head[4] >= 1 && head[4] <= MAX_LAYERS;
    size_t count = 0;
    if (ok) {
        m->layers = head[4];
        ok = fread(m->sizes, 4, m->layers + 1, f) == m->layers + 1 && m->sizes[0] == head[0] &&
             m->sizes[m->layers] == head[1];
        for (uint32_t i = 0; ok && i <= m->layers; ++i)
            ok = m->sizes[i] >= 1 && m->sizes[i] <= MAX_WIDTH;
        for (uint32_t i = 0; ok && i < m->layers; ++i)
            count += (size_t)(m->sizes[i] + 1) * m->sizes[i + 1];
    }
    if (ok)
        ok = (m->data = malloc(count * sizeof(float))) && fread(m->data, sizeof(float), count, f) == count &&
             fgetc(f) == EOF;
    for (size_t i = 0; ok && i < count; ++i)
        ok = isfinite(m->data[i]);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "follow model %s: not a %d-input, 2-output FOLWF32 file from tools/export_follow_cpu.py\n",
                path, FOLLOW_INPUTS);
        free(m->data);
        m->data = NULL;
        return -1;
    }
    const float *p = m->data;
    for (uint32_t i = 0; i < m->layers; ++i) {
        m->w[i] = p;
        p += (size_t)m->sizes[i] * m->sizes[i + 1];
        m->b[i] = p;
        p += m->sizes[i + 1];
    }
    return 0;
}

static inline float dot(const float *w, const float *x, size_t n)
{
    size_t i = 0;
    float sum = 0;
#ifdef __ARM_NEON
    float32x4_t a = vdupq_n_f32(0), b = a;
    for (; i + 8 <= n; i += 8) {
        a = vmlaq_f32(a, vld1q_f32(w + i), vld1q_f32(x + i));
        b = vmlaq_f32(b, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    a = vaddq_f32(a, b);
    float32x2_t pair = vadd_f32(vget_low_f32(a), vget_high_f32(a));
    sum = vget_lane_f32(vpadd_f32(pair, pair), 0);
#endif
    for (; i < n; ++i)
        sum += w[i] * x[i];
    return sum;
}

/* the actor's mean: Linear, ELU between the layers, none after the last */
static void mlp_run(const follow_mlp_t *m, const float *input, float out[2])
{
    float buffers[2][MAX_WIDTH];
    const float *x = input;
    for (uint32_t l = 0; l < m->layers; ++l) {
        uint32_t n_in = m->sizes[l], n_out = m->sizes[l + 1];
        float *y = l + 1 == m->layers ? out : buffers[l % 2];
        for (uint32_t j = 0; j < n_out; ++j) {
            float z = dot(m->w[l] + (size_t)j * n_in, x, n_in) + m->b[l][j];
            y[j] = l + 1 == m->layers || z > 0 ? z : expm1f(z);
        }
        x = y;
    }
}

/* =========================================================================================== */
/* ByteTrack without ReID (the handoff's third_party/bytetrack, use_reid = false)               */
/* =========================================================================================== */
typedef struct {
    float x1, y1, x2, y2, score;        /* pixels */
} tbox_t;

/* The 8-state constant-velocity filter (cx, cy, aspect, h and their rates) with ByteTrack's diagonal
 * noises keeps the four (position, rate) pairs independent, so it is four 2-state filters. */
typedef struct {
    double mean[8], pp[4], pv[4], vv[4];
} kalman_t;

enum { TRACKED, LOST };

typedef struct {
    bool used, activated;
    int state;
    int64_t id;
    tbox_t box, det;                    /* filtered box; the last matched detection */
    double last_seen_ms;
    uint64_t last_step, start_step;
    kalman_t kf;
} track_t;

typedef struct {
    track_t t[MAX_TRACKS];
    uint64_t step;
    int64_t last_id;
    double last_ms, nominal_fps;
    bool have_last;
} tracker_t;

static const double STD_POS = 1.0 / 20, STD_VEL = 1.0 / 160;

static void to_xyah(const tbox_t *b, double z[4])
{
    double w = b->x2 - b->x1, h = b->y2 - b->y1;
    z[0] = b->x1 + w / 2;
    z[1] = b->y1 + h / 2;
    z[2] = w / h;
    z[3] = h;
}

static void kf_initiate(kalman_t *k, const double z[4])
{
    double h = z[3];
    const double sp[4] = {2 * STD_POS * h, 2 * STD_POS * h, 1e-2, 2 * STD_POS * h};
    const double sv[4] = {10 * STD_VEL * h, 10 * STD_VEL * h, 1e-5, 10 * STD_VEL * h};
    for (int i = 0; i < 4; ++i) {
        k->mean[i] = z[i];
        k->mean[4 + i] = 0;
        k->pp[i] = sp[i] * sp[i];
        k->pv[i] = 0;
        k->vv[i] = sv[i] * sv[i];
    }
}

static void kf_predict(kalman_t *k, double s)
{
    double h = k->mean[3];
    const double sp[4] = {STD_POS * h, STD_POS * h, 1e-2, STD_POS * h};
    const double sv[4] = {STD_VEL * h, STD_VEL * h, 1e-5, STD_VEL * h};
    for (int i = 0; i < 4; ++i) {
        k->mean[i] += s * k->mean[4 + i];
        k->pp[i] += 2 * s * k->pv[i] + s * s * k->vv[i] + s * sp[i] * sp[i];
        k->pv[i] += s * k->vv[i];
        k->vv[i] += s * sv[i] * sv[i];
    }
}

static void kf_update(kalman_t *k, const double z[4])
{
    double h = k->mean[3];
    const double r[4] = {STD_POS * h, STD_POS * h, 1e-1, STD_POS * h};
    for (int i = 0; i < 4; ++i) {
        double s = k->pp[i] + r[i] * r[i], pp = k->pp[i], pv = k->pv[i], y = z[i] - k->mean[i];
        k->mean[i] += pp / s * y;
        k->mean[4 + i] += pv / s * y;
        k->pp[i] = pp - pp * pp / s;
        k->pv[i] = pv - pp * pv / s;
        k->vv[i] -= pv * pv / s;
    }
}

static void refresh_box(track_t *t)
{
    double h = t->kf.mean[3], w = t->kf.mean[2] * h;
    double x1 = t->kf.mean[0] - w / 2, y1 = t->kf.mean[1] - h / 2, x2 = x1 + w, y2 = y1 + h;
    if (isfinite(x1) && isfinite(y1) && isfinite(x2) && isfinite(y2) && x2 > x1 && y2 > y1)
        t->box = (tbox_t){(float)x1, (float)y1, (float)x2, (float)y2, t->box.score};
}

static void track_update(track_t *t, const tbox_t *d, uint64_t step, double ms)
{
    double z[4];
    to_xyah(d, z);
    kf_update(&t->kf, z);
    t->box = t->det = *d;
    refresh_box(t);
    t->state = TRACKED;
    t->activated = true;
    t->last_step = step;
    t->last_seen_ms = ms;
}

/* ByteTrack's inclusive IoU in pixel coordinates */
static float iou(const tbox_t *a, const tbox_t *b)
{
    double w = (double)fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1) + 1;
    double h = (double)fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1) + 1;
    if (w <= 0 || h <= 0)
        return 0;
    double inter = w * h;
    double area_a = ((double)a->x2 - a->x1 + 1) * ((double)a->y2 - a->y1 + 1);
    double area_b = ((double)b->x2 - b->x1 + 1) * ((double)b->y2 - b->y1 + 1);
    return (float)(inter / (area_a + area_b - inter));
}

/* Optimal assignment as ByteTrack's LAPJV: the cost matrix padded with dummy rows and columns at
 * limit / 2, so leaving a pair unmatched costs the limit. Solved with the Hungarian method.
 * row_match[i] = matched column or -1; col_match[j] = matched row or -1. */
enum { MAX_ASSIGN = MAX_TRACKS + MAX_DETECTIONS };

static void assign(const float cost[][MAX_DETECTIONS], int rows, int cols, float limit, int *row_match,
                   int *col_match)
{
    static double a[MAX_ASSIGN + 1][MAX_ASSIGN + 1];
    double u[MAX_ASSIGN + 1], v[MAX_ASSIGN + 1], minv[MAX_ASSIGN + 1];
    int p[MAX_ASSIGN + 1], way[MAX_ASSIGN + 1];
    bool used[MAX_ASSIGN + 1];
    for (int i = 0; i < rows; ++i)
        row_match[i] = -1;
    for (int j = 0; j < cols; ++j)
        col_match[j] = -1;
    if (!rows || !cols)
        return;
    int n = rows + cols;
    double pad = ((double)limit + 1e-9) / 2;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double c;
            if (i < rows && j < cols)
                c = isfinite(cost[i][j]) && cost[i][j] <= limit ? cost[i][j] : 10.0;
            else
                c = i >= rows && j >= cols ? 0 : pad;
            a[i + 1][j + 1] = c;
        }
    for (int j = 0; j <= n; ++j)
        u[j] = v[j] = 0, p[j] = way[j] = 0;
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        for (int j = 0; j <= n; ++j)
            minv[j] = INFINITY, used[j] = false;
        do {
            used[j0] = true;
            int i0 = p[j0], j1 = 0;
            double delta = INFINITY;
            for (int j = 1; j <= n; ++j)
                if (!used[j]) {
                    double cur = a[i0][j] - u[i0] - v[j];
                    if (cur < minv[j])
                        minv[j] = cur, way[j] = j0;
                    if (minv[j] < delta)
                        delta = minv[j], j1 = j;
                }
            for (int j = 0; j <= n; ++j)
                if (used[j])
                    u[p[j]] += delta, v[j] -= delta;
                else
                    minv[j] -= delta;
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }
    for (int j = 1; j <= cols; ++j) {
        int i = p[j] - 1;
        if (i >= 0 && i < rows && isfinite(cost[i][j - 1]) && cost[i][j - 1] <= limit) {
            row_match[i] = j - 1;
            col_match[j - 1] = i;
        }
    }
}

static void iou_costs(tracker_t *T, const int *tracks, int n_tracks, const tbox_t *dets, int n_dets,
                      float cost[][MAX_DETECTIONS])
{
    for (int i = 0; i < n_tracks; ++i)
        for (int j = 0; j < n_dets; ++j)
            cost[i][j] = 1 - iou(&T->t[tracks[i]].box, dets + j);
}

/* One detector frame: boxes in pixels (already inside the frame). The stages follow BYTETracker::update. */
static void tracker_update(tracker_t *T, const tbox_t *boxes, int n, double ms)
{
    static float cost[MAX_TRACKS][MAX_DETECTIONS];
    tbox_t high[MAX_DETECTIONS], low[MAX_DETECTIONS], rest[MAX_DETECTIONS];
    int n_high = 0, n_low = 0, n_rest = 0;
    for (int i = 0; i < n && i < MAX_DETECTIONS; ++i) {
        if (!(boxes[i].score >= TRACK_LOW) || boxes[i].x2 <= boxes[i].x1 || boxes[i].y2 <= boxes[i].y1)
            continue;
        if (boxes[i].score >= TRACK_HIGH)
            high[n_high++] = boxes[i];
        else
            low[n_low++] = boxes[i];
    }
    ++T->step;
    double dt = T->have_last ? fmax(0, (ms - T->last_ms) / (1000.0 / T->nominal_fps)) : 0;
    T->last_ms = ms;
    T->have_last = true;

    for (int i = 0; i < MAX_TRACKS; ++i)                       /* purge expired tracked and lost tracks */
        if (T->t[i].used && ms - T->t[i].last_seen_ms > TRACK_LOST_MS)
            T->t[i].used = false;

    int pool[MAX_TRACKS], unconfirmed[MAX_TRACKS], n_pool = 0, n_unconfirmed = 0;
    for (int i = 0; i < MAX_TRACKS; ++i) {
        track_t *t = T->t + i;
        if (!t->used)
            continue;
        if (t->state == TRACKED && !t->activated)
            unconfirmed[n_unconfirmed++] = i;
        else
            pool[n_pool++] = i;
    }
    for (int k = 0; k < n_pool; ++k) {                         /* predict confirmed and lost tracks */
        track_t *t = T->t + pool[k];
        if (t->state != TRACKED)
            t->kf.mean[7] = 0;
        for (double left = dt; left > 0; left -= 1)
            kf_predict(&t->kf, fmin(1, left));
        refresh_box(t);
    }

    int row[MAX_ASSIGN], col[MAX_ASSIGN];
    iou_costs(T, pool, n_pool, high, n_high, cost);              /* 1: high scores, all pooled tracks */
    assign(cost, n_pool, n_high, TRACK_MATCH, row, col);
    int active[MAX_TRACKS], n_active = 0;
    for (int k = 0; k < n_pool; ++k) {
        track_t *t = T->t + pool[k];
        if (row[k] >= 0)
            track_update(t, high + row[k], T->step, ms);
        else if (t->state == TRACKED)
            active[n_active++] = pool[k];
    }
    for (int j = 0; j < n_high; ++j)
        if (col[j] < 0)
            rest[n_rest++] = high[j];

    iou_costs(T, active, n_active, low, n_low, cost);            /* 2: low scores rescue active tracks */
    assign(cost, n_active, n_low, TRACK_SECOND_MATCH, row, col);
    for (int k = 0; k < n_active; ++k) {
        if (row[k] >= 0)
            track_update(T->t + active[k], low + row[k], T->step, ms);
        else
            T->t[active[k]].state = LOST;
    }

    iou_costs(T, unconfirmed, n_unconfirmed, rest, n_rest, cost);  /* 3: tentative tracks */
    assign(cost, n_unconfirmed, n_rest, TRACK_UNCONFIRMED_MATCH, row, col);
    for (int k = 0; k < n_unconfirmed; ++k) {
        if (row[k] >= 0)
            track_update(T->t + unconfirmed[k], rest + row[k], T->step, ms);
        else
            T->t[unconfirmed[k]].used = false;
    }

    for (int j = 0; j < n_rest; ++j) {                         /* 4: new tracks */
        if (col[j] >= 0 || rest[j].score < TRACK_NEW)
            continue;
        for (int i = 0; i < MAX_TRACKS; ++i) {
            track_t *t = T->t + i;
            if (t->used)
                continue;
            double z[4];
            to_xyah(rest + j, z);
            *t = (track_t){.used = true, .activated = T->step == 1, .state = TRACKED, .id = ++T->last_id,
                           .box = rest[j], .det = rest[j], .last_seen_ms = ms, .last_step = T->step,
                           .start_step = T->step};
            kf_initiate(&t->kf, z);
            break;
        }
    }

    bool removed[MAX_TRACKS] = {false};                          /* 5: duplicates of tracked and lost tracks */
    for (int i = 0; i < MAX_TRACKS; ++i) {
        track_t *a = T->t + i;
        if (!a->used || a->state != TRACKED)
            continue;
        for (int k = 0; k < MAX_TRACKS; ++k) {
            track_t *b = T->t + k;
            if (!b->used || b->state != LOST || 1 - iou(&a->box, &b->box) >= .15f)
                continue;
            if (a->last_step - a->start_step > b->last_step - b->start_step)
                removed[k] = true;
            else
                removed[i] = true;
        }
    }
    for (int i = 0; i < MAX_TRACKS; ++i)
        if (removed[i])
            T->t[i].used = false;
}

/* =========================================================================================== */
/* camera process: V4L2 + rkaiq + YOLO + ByteTrack (+ MJPEG preview)                            */
/* =========================================================================================== */
static volatile sig_atomic_t camera_stop;

static void camera_signal(int sig)
{
    (void)sig;
    camera_stop = 1;
}

typedef struct {
    int fd, width, height, stride, count;
    void *map[CAMERA_BUFFERS];
    size_t length[CAMERA_BUFFERS];
    bool streaming;
} camera_t;

static int xioctl(int fd, unsigned long request, void *arg)
{
    int r;
    do
        r = ioctl(fd, request, arg);
    while (r < 0 && errno == EINTR);
    return r;
}

static void camera_close(camera_t *c)
{
    if (c->streaming) {
        int type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        xioctl(c->fd, VIDIOC_STREAMOFF, &type);
        c->streaming = false;
    }
    for (int i = 0; i < c->count; ++i)
        if (c->map[i] && c->map[i] != MAP_FAILED)
            munmap(c->map[i], c->length[i]);
    c->count = 0;
    if (c->fd >= 0)
        close(c->fd);
    c->fd = -1;
}

static int camera_open(camera_t *c, int width, int height)
{
    memset(c, 0, sizeof(*c));
    c->fd = open(VIDEO_DEVICE, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (c->fd < 0) {
        fprintf(stderr, "[camera] cannot open %s: %s\n", VIDEO_DEVICE, strerror(errno));
        return -1;
    }
    struct v4l2_format fmt = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE};
    fmt.fmt.pix_mp.width = (uint32_t)width;
    fmt.fmt.pix_mp.height = (uint32_t)height;
    fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_NV12;
    fmt.fmt.pix_mp.num_planes = 1;
    if (xioctl(c->fd, VIDIOC_S_FMT, &fmt) < 0) {
        fprintf(stderr, "[camera] cannot set %dx%d NV12: %s%s\n", width, height, strerror(errno),
                errno == EBUSY ? " (another program, e.g. camera_stream.py, has the camera)" : "");
        return -1;
    }
    c->width = (int)fmt.fmt.pix_mp.width;
    c->height = (int)fmt.fmt.pix_mp.height;
    c->stride = (int)fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
    if (fmt.fmt.pix_mp.pixelformat != V4L2_PIX_FMT_NV12 || fmt.fmt.pix_mp.num_planes != 1 || c->width % 2 ||
        c->height % 2 || c->stride < c->width) {
        fprintf(stderr, "[camera] the ISP gives %dx%d with %d plane(s), not NV12\n", c->width, c->height,
                fmt.fmt.pix_mp.num_planes);
        return -1;
    }
    if (c->width != width || c->height != height)
        printf("[camera] the ISP gives %dx%d instead of %dx%d; the follow geometry uses %dx%d\n", c->width,
               c->height, width, height, c->width, c->height);
    struct v4l2_requestbuffers req = {.count = CAMERA_BUFFERS, .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                                      .memory = V4L2_MEMORY_MMAP};
    if (xioctl(c->fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
        fprintf(stderr, "[camera] cannot get capture buffers: %s\n", strerror(errno));
        return -1;
    }
    c->count = (int)(req.count < CAMERA_BUFFERS ? req.count : CAMERA_BUFFERS);
    for (int i = 0; i < c->count; ++i) {
        struct v4l2_plane plane = {0};
        struct v4l2_buffer buf = {.index = (uint32_t)i, .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                                  .memory = V4L2_MEMORY_MMAP, .m.planes = &plane, .length = 1};
        if (xioctl(c->fd, VIDIOC_QUERYBUF, &buf) < 0) {
            fprintf(stderr, "[camera] cannot query buffer %d: %s\n", i, strerror(errno));
            return -1;
        }
        c->length[i] = plane.length;
        c->map[i] = mmap(NULL, plane.length, PROT_READ | PROT_WRITE, MAP_SHARED, c->fd, plane.m.mem_offset);
        if (c->map[i] == MAP_FAILED || plane.length < (size_t)c->stride * c->height * 3 / 2) {
            fprintf(stderr, "[camera] cannot map buffer %d\n", i);
            return -1;
        }
    }
    return 0;
}

static int camera_queue(camera_t *c, int index)
{
    struct v4l2_plane plane = {0};
    struct v4l2_buffer buf = {.index = (uint32_t)index, .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                              .memory = V4L2_MEMORY_MMAP, .m.planes = &plane, .length = 1};
    return xioctl(c->fd, VIDIOC_QBUF, &buf);
}

static int camera_start(camera_t *c)
{
    for (int i = 0; i < c->count; ++i)
        if (camera_queue(c, i) < 0) {
            fprintf(stderr, "[camera] cannot queue buffer %d: %s\n", i, strerror(errno));
            return -1;
        }
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (xioctl(c->fd, VIDIOC_STREAMON, &type) < 0) {
        fprintf(stderr, "[camera] cannot start streaming: %s\n", strerror(errno));
        return -1;
    }
    c->streaming = true;
    return 0;
}

/* The newest filled buffer (older ones are queued again), or -1 if none. capture: monotonic seconds. */
static int camera_newest(camera_t *c, double *capture)
{
    int newest = -1;
    for (;;) {
        struct v4l2_plane plane = {0};
        struct v4l2_buffer buf = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, .memory = V4L2_MEMORY_MMAP,
                                  .m.planes = &plane, .length = 1};
        if (xioctl(c->fd, VIDIOC_DQBUF, &buf) < 0) {
            if (errno != EAGAIN)
                fprintf(stderr, "[camera] cannot dequeue a buffer: %s\n", strerror(errno));
            break;
        }
        if (newest >= 0)
            camera_queue(c, newest);
        newest = (int)buf.index;
        double now = mono(), t = now;
        if ((buf.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC)
            t = (double)buf.timestamp.tv_sec + buf.timestamp.tv_usec * 1e-6;
        *capture = t <= now && now - t < 1 ? t : now;
    }
    return newest;
}

/* librkaiq 3A (exposure, white balance), the calls camera_stream.py makes */
typedef struct {
    void *lib, *ctx;
    const char *(*sensor)(const char *);
    void *(*init)(const char *, const char *, void *, void *);
    int (*prepare)(void *, uint32_t, uint32_t, int);
    int (*start)(void *);
    int (*stop)(void *, bool);
    void (*deinit)(void *);
    int (*scene)(const char *, const char *, const char *);
} aiq_t;

static void sensor_size(uint32_t *w, uint32_t *h)
{
    const char *paths[] = {"/proc/rkisp-vir0", "/proc/rkisp0"};
    *w = *h = 0;
    for (int i = 0; i < 2 && !*w; ++i) {
        FILE *f = fopen(paths[i], "r");
        char line[256];
        while (f && fgets(line, sizeof(line), f)) {
            char *size = strstr(line, "Size:");
            if (strncmp(line, "Input", 5) == 0 && size && sscanf(size + 5, "%ux%u", w, h) == 2)
                break;
            *w = *h = 0;
        }
        if (f)
            fclose(f);
    }
}

static void aiq_stop(aiq_t *a)
{
    if (a->ctx) {
        a->stop(a->ctx, false);
        a->deinit(a->ctx);
        a->ctx = NULL;
    }
}

static int aiq_start(aiq_t *a)
{
    memset(a, 0, sizeof(*a));
    a->lib = dlopen(AIQ_LIBRARY, RTLD_NOW | RTLD_LOCAL);
    if (!a->lib) {
        fprintf(stderr, "[camera] cannot load %s: %s\n", AIQ_LIBRARY, dlerror());
        return -1;
    }
#define AIQ(field, name) (a->field = (__typeof__(a->field))dlsym(a->lib, "rk_aiq_uapi2_sysctl_" name))
    if (!AIQ(sensor, "getBindedSnsEntNmByVd") || !AIQ(init, "init") || !AIQ(prepare, "prepare") ||
        !AIQ(start, "start") || !AIQ(stop, "stop") || !AIQ(deinit, "deinit")) {
        fprintf(stderr, "[camera] %s lacks the rk_aiq_uapi2_sysctl calls\n", AIQ_LIBRARY);
        return -1;
    }
    AIQ(scene, "preInit_scene");
#undef AIQ
    const char *sensor = a->sensor(VIDEO_DEVICE);
    if (!sensor) {
        fprintf(stderr, "[camera] rkaiq: no sensor bound to %s\n", VIDEO_DEVICE);
        return -1;
    }
    if (a->scene)
        a->scene(sensor, "normal", "day");
    a->ctx = a->init(sensor, IQ_DIR, NULL, NULL);
    if (!a->ctx) {
        fprintf(stderr, "[camera] rkaiq: init failed for sensor %s (iq files in %s)\n", sensor, IQ_DIR);
        return -1;
    }
    uint32_t w, h;
    sensor_size(&w, &h);
    if (a->prepare(a->ctx, w, h, 0) != 0 || a->start(a->ctx) != 0) {
        fprintf(stderr, "[camera] rkaiq: prepare/start failed\n");
        a->deinit(a->ctx);
        a->ctx = NULL;
        return -1;
    }
    printf("[camera] sensor %s (%ux%u), 3A running\n", sensor, w, h);
    return 0;
}

/* ---------------- MJPEG preview and recording: ffmpeg encodes I420 frames while someone watches or
 * a recording runs; a second ffmpeg copies the JPEGs into an .mkv (no re-encoding) ---------------- */
typedef struct {
    int port, width, height, listen_fd, to_ffmpeg, from_ffmpeg, to_recorder;
    double period, next;
    pid_t ffmpeg, recorder;
    pthread_t reader;
    bool have_reader, recording;
    char record_path[PATH_MAX];
    pthread_mutex_t lock;
    pthread_cond_t frame_cond, jpeg_cond;
    uint8_t *frame, *jpeg;
    size_t frame_size, jpeg_size, jpeg_cap;
    uint64_t seq;
    int clients;
    bool pending, busy, closed;
} stream_t;

static stream_t stream;

/* length of the first complete JPEG in buf, 0 if incomplete, -1 if not a JPEG (camera_stream.py's walk) */
static long jpeg_length(const uint8_t *buf, size_t n)
{
    if (n < 4)
        return 0;
    if (buf[0] != 0xFF || buf[1] != 0xD8)
        return -1;
    size_t i = 2;
    while (i + 4 <= n) {
        if (buf[i] != 0xFF)
            return -1;
        if (buf[i + 1] == 0xFF) {
            ++i;
            continue;
        }
        size_t length = ((size_t)buf[i + 2] << 8) | buf[i + 3];
        if (buf[i + 1] == 0xDA) {
            for (size_t k = i + 2 + length; k + 1 < n; ++k)
                if (buf[k] == 0xFF && buf[k + 1] == 0xD9)
                    return (long)(k + 2);
            return 0;
        }
        i += 2 + length;
    }
    return 0;
}

static void *stream_reader(void *arg)
{
    (void)arg;
    size_t cap = 1 << 20, n = 0;
    uint8_t *buf = malloc(cap);
    while (buf) {
        if (n == cap) {
            fputs("[camera] stream: JPEG larger than 1 MB\n", stderr);
            break;
        }
        ssize_t r = read(stream.from_ffmpeg, buf + n, cap - n);
        if (r <= 0)
            break;
        n += (size_t)r;
        long length;
        while ((length = jpeg_length(buf, n)) > 0) {
            pthread_mutex_lock(&stream.lock);
            if (stream.jpeg_cap < (size_t)length) {
                uint8_t *bigger = realloc(stream.jpeg, (size_t)length);
                if (bigger) {
                    stream.jpeg = bigger;
                    stream.jpeg_cap = (size_t)length;
                }
            }
            if (stream.jpeg_cap >= (size_t)length) {
                memcpy(stream.jpeg, buf, (size_t)length);
                stream.jpeg_size = (size_t)length;
                ++stream.seq;
            }
            stream.busy = false;
            pthread_cond_broadcast(&stream.jpeg_cond);
            pthread_mutex_unlock(&stream.lock);
            if (stream.to_recorder >= 0) {
                size_t done = 0;
                while (done < (size_t)length) {
                    ssize_t w = write(stream.to_recorder, buf + done, (size_t)length - done);
                    if (w < 0 && errno == EINTR)
                        continue;
                    if (w <= 0)
                        break;
                    done += (size_t)w;
                }
                if (done < (size_t)length) {
                    fprintf(stderr, "[camera] recording stopped (1000 MB limit or ffmpeg error): %s\n",
                            stream.record_path);
                    pthread_mutex_lock(&stream.lock);
                    stream.recording = false;
                    pthread_mutex_unlock(&stream.lock);
                    close(stream.to_recorder);
                    stream.to_recorder = -1;
                }
            }
            memmove(buf, buf + length, n - (size_t)length);
            n -= (size_t)length;
        }
        if (length < 0) {
            fputs("[camera] stream: ffmpeg output is not JPEG\n", stderr);
            break;
        }
    }
    free(buf);
    pthread_mutex_lock(&stream.lock);
    stream.closed = true;
    pthread_cond_broadcast(&stream.jpeg_cond);
    pthread_cond_broadcast(&stream.frame_cond);
    pthread_mutex_unlock(&stream.lock);
    return NULL;
}

static void *stream_writer(void *arg)
{
    (void)arg;
    pthread_mutex_lock(&stream.lock);
    for (;;) {
        while (!stream.pending && !stream.closed)
            pthread_cond_wait(&stream.frame_cond, &stream.lock);
        if (stream.closed)
            break;
        stream.pending = false;
        pthread_mutex_unlock(&stream.lock);
        size_t done = 0;
        while (done < stream.frame_size) {
            ssize_t w = write(stream.to_ffmpeg, stream.frame + done, stream.frame_size - done);
            if (w < 0 && errno == EINTR)
                continue;
            if (w <= 0)
                break;
            done += (size_t)w;
        }
        pthread_mutex_lock(&stream.lock);
        if (done < stream.frame_size) {
            fputs("[camera] stream: ffmpeg stopped\n", stderr);
            stream.closed = true;
            pthread_cond_broadcast(&stream.jpeg_cond);
            break;
        }
    }
    pthread_mutex_unlock(&stream.lock);
    return NULL;
}

static bool send_all(int fd, const void *data, size_t n)
{
    const char *p = data;
    while (n) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            return false;
        p += w;
        n -= (size_t)w;
    }
    return true;
}

static void *stream_client(void *arg)
{
    int fd = (int)(intptr_t)arg;
    char request[1024];
    size_t n = 0;
    struct pollfd p = {.fd = fd, .events = POLLIN};
    while (n < sizeof(request) - 1 && poll(&p, 1, 2000) > 0) {
        ssize_t r = recv(fd, request + n, sizeof(request) - 1 - n, 0);
        if (r <= 0)
            break;
        n += (size_t)r;
        request[n] = 0;
        if (strstr(request, "\r\n\r\n"))
            break;
    }
    request[n] = 0;
    if (strncmp(request, "GET /stream.mjpg", 16) == 0) {
        const char head[] = "HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n"
                            "Cache-Control: no-cache, no-store\r\n\r\n";
        uint8_t *jpeg = NULL;
        size_t cap = 0;
        pthread_mutex_lock(&stream.lock);
        ++stream.clients;
        uint64_t seq = stream.seq;
        bool ok = !stream.closed;
        pthread_mutex_unlock(&stream.lock);
        ok = ok && send_all(fd, head, sizeof(head) - 1);
        while (ok) {
            pthread_mutex_lock(&stream.lock);
            struct timespec until;
            clock_gettime(CLOCK_REALTIME, &until);
            until.tv_sec += 5;
            while (stream.seq == seq && !stream.closed &&
                   pthread_cond_timedwait(&stream.jpeg_cond, &stream.lock, &until) == 0)
                ;
            size_t size = stream.jpeg_size;
            bool fresh = stream.seq != seq && !stream.closed;
            if (fresh && size > cap) {
                uint8_t *bigger = realloc(jpeg, size);
                if (bigger) {
                    jpeg = bigger;
                    cap = size;
                }
            }
            fresh = fresh && size <= cap;
            if (fresh)
                memcpy(jpeg, stream.jpeg, size);
            seq = stream.seq;
            ok = !stream.closed;
            pthread_mutex_unlock(&stream.lock);
            if (!fresh)
                continue;
            char part[128];
            int len = snprintf(part, sizeof(part), "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
                               size);
            ok = send_all(fd, part, (size_t)len) && send_all(fd, jpeg, size) && send_all(fd, "\r\n", 2);
        }
        free(jpeg);
        pthread_mutex_lock(&stream.lock);
        --stream.clients;
        pthread_mutex_unlock(&stream.lock);
    } else if (strncmp(request, "GET / ", 6) == 0) {
        const char page[] = "HTTP/1.0 200 OK\r\nContent-Type: text/html\r\n\r\n"
                            "<!DOCTYPE html><html><head><title>follow camera</title></head>"
                            "<body style=\"margin:0;background:#111;color:#ccc;font:14px sans-serif\">"
                            "<img src=\"/stream.mjpg\" style=\"width:100%;max-width:1152px;display:block\">"
                            "<p style=\"margin:8px\">thick green box: followed person; thin red box: other tracks</p>"
                            "</body></html>";
        send_all(fd, page, sizeof(page) - 1);
    } else {
        const char missing[] = "HTTP/1.0 404 Not Found\r\nContent-Type: text/plain\r\n\r\nnot found\n";
        send_all(fd, missing, sizeof(missing) - 1);
    }
    close(fd);
    return NULL;
}

static void *stream_accept(void *arg)
{
    (void)arg;
    for (;;) {
        int fd = accept4(stream.listen_fd, NULL, NULL, SOCK_CLOEXEC);
        if (fd < 0) {
            if (errno == EINTR || errno == ECONNABORTED)
                continue;
            break;
        }
        pthread_t thread;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&attr, 64 * 1024);
        if (pthread_create(&thread, &attr, stream_client, (void *)(intptr_t)fd) != 0)
            close(fd);
        pthread_attr_destroy(&attr);
    }
    return NULL;
}

/* Before any thread (rkaiq's included): fork the ffmpegs, then the listener and the worker threads.
 * port 0: no preview; record_path NULL: no recording. */
static int stream_open(int port, double fps, int width, int height, const char *record_path)
{
    stream = (stream_t){.port = port, .width = width, .height = height, .listen_fd = -1, .to_ffmpeg = -1,
                        .from_ffmpeg = -1, .to_recorder = -1, .period = 1 / fps,
                        .frame_size = (size_t)width * height * 3 / 2};
    pthread_mutex_init(&stream.lock, NULL);
    pthread_cond_init(&stream.frame_cond, NULL);
    pthread_cond_init(&stream.jpeg_cond, NULL);
    stream.frame = malloc(stream.frame_size);
    int in[2], out[2];
    if (!stream.frame || pipe2(in, O_CLOEXEC) < 0 || pipe2(out, O_CLOEXEC) < 0) {
        perror("[camera] stream setup");
        return -1;
    }
    char size[32], quality[] = "7";
    snprintf(size, sizeof(size), "%dx%d", width, height);
    stream.ffmpeg = fork();
    if (stream.ffmpeg == 0) {
        setpgid(0, 0);                      /* Ctrl+C reaches this process only; it stops ffmpeg */
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (dup2(in[0], 0) < 0 || dup2(out[1], 1) < 0)
            _exit(127);
        char *args[] = {"ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", "-f", "rawvideo",
                        "-pix_fmt", "yuvj420p", "-s", size, "-i", "pipe:0", "-an", "-c:v", "mjpeg", "-q:v",
                        quality, "-huffman", "default", "-dct", "fastint", "-flush_packets", "1", "-f",
                        "image2pipe", "pipe:1", NULL};
        execvp(args[0], args);
        fprintf(stderr, "[camera] cannot run ffmpeg for the preview/recording: %s\n", strerror(errno));
        _exit(127);
    }
    close(in[0]);
    close(out[1]);
    stream.to_ffmpeg = in[1];
    stream.from_ffmpeg = out[0];
    if (stream.ffmpeg < 0) {
        perror("[camera] fork ffmpeg");
        return -1;
    }
    if (record_path) {
        int rec[2];
        snprintf(stream.record_path, sizeof(stream.record_path), "%s", record_path);
        if (pipe2(rec, O_CLOEXEC) < 0) {
            perror("[camera] recording pipe");
            return -1;
        }
        stream.recorder = fork();
        if (stream.recorder == 0) {
            setpgid(0, 0);
            prctl(PR_SET_PDEATHSIG, SIGTERM);   /* ffmpeg finishes the file on SIGTERM */
            if (dup2(rec[0], 0) < 0)
                _exit(127);
            char *args[] = {"ffmpeg", "-hide_banner", "-loglevel", "error", "-use_wallclock_as_timestamps", "1",
                            "-f", "mjpeg", "-i", "pipe:0", "-c", "copy", "-fs", RECORD_MAX_BYTES, "-f", "matroska",
                            stream.record_path, NULL};
            execvp(args[0], args);
            fprintf(stderr, "[camera] cannot run ffmpeg for the recording: %s\n", strerror(errno));
            _exit(127);
        }
        close(rec[0]);
        if (stream.recorder < 0) {
            perror("[camera] fork the recorder");
            close(rec[1]);
            return -1;
        }
        stream.to_recorder = rec[1];
        stream.recording = true;
    }
    if (port) {
        stream.listen_fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        int one = 1;
        struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port),
                                      .sin_addr.s_addr = htonl(INADDR_ANY)};
        if (stream.listen_fd < 0 || setsockopt(stream.listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) < 0 ||
            bind(stream.listen_fd, (struct sockaddr *)&address, sizeof(address)) < 0 ||
            listen(stream.listen_fd, 4) < 0) {
            fprintf(stderr, "[camera] stream: cannot listen on port %d: %s\n", port, strerror(errno));
            return -1;
        }
    }
    pthread_t thread;
    if (pthread_create(&stream.reader, NULL, stream_reader, NULL) != 0) {
        fputs("[camera] stream: cannot start threads\n", stderr);
        return -1;
    }
    stream.have_reader = true;
    if (pthread_create(&thread, NULL, stream_writer, NULL) != 0 ||
        (port && pthread_create(&thread, NULL, stream_accept, NULL) != 0)) {
        fputs("[camera] stream: cannot start threads\n", stderr);
        return -1;
    }
    if (port)
        printf("[camera] stream http://<board-ip>:%d/ (%.3g fps, encoded only while watched)\n", port, fps);
    if (record_path)
        printf("[camera] recording %.3g fps (camera image with boxes) to %s\n", fps, record_path);
    return 0;
}

static void stream_close(void)
{
    if (stream.ffmpeg <= 0)
        return;
    pthread_mutex_lock(&stream.lock);
    stream.closed = true;
    pthread_cond_broadcast(&stream.frame_cond);
    pthread_cond_broadcast(&stream.jpeg_cond);
    pthread_mutex_unlock(&stream.lock);
    if (stream.listen_fd >= 0)
        shutdown(stream.listen_fd, SHUT_RDWR);
    kill(stream.ffmpeg, SIGKILL);           /* a blocked read of its input ignores SIGTERM; nothing to save */
    waitpid(stream.ffmpeg, NULL, 0);
    if (stream.have_reader)                 /* the encoder's output ends: the last JPEG is in the recording */
        pthread_join(stream.reader, NULL);
    if (stream.recorder > 0) {
        if (stream.to_recorder >= 0)
            close(stream.to_recorder);      /* end of input: ffmpeg writes the file's index and exits */
        double deadline = mono() + 3;
        while (waitpid(stream.recorder, NULL, WNOHANG) == 0) {
            if (mono() > deadline) {
                kill(stream.recorder, SIGKILL);
                waitpid(stream.recorder, NULL, 0);
                break;
            }
            usleep(20000);
        }
        struct stat st;
        if (stat(stream.record_path, &st) == 0 && st.st_size > 0)
            printf("[camera] recording saved: %s (%.1f MB)\n", stream.record_path, st.st_size / 1e6);
        else
            fprintf(stderr, "[camera] recording %s: no frames were recorded\n", stream.record_path);
    }
}

/* a rectangle outline on one I420 plane */
static void plane_border(uint8_t *p, int stride, int pw, int ph, int x0, int y0, int x1, int y1, int t, uint8_t c)
{
    x0 = x0 < 0 ? 0 : x0, y0 = y0 < 0 ? 0 : y0;
    x1 = x1 > pw ? pw : x1, y1 = y1 > ph ? ph : y1;
    if (x1 - x0 <= 2 * t || y1 - y0 <= 2 * t)
        return;
    for (int y = y0; y < y1; ++y) {
        uint8_t *row = p + (size_t)y * stride;
        if (y - y0 < t || y1 - y <= t) {
            memset(row + x0, c, (size_t)(x1 - x0));
        } else {
            memset(row + x0, c, (size_t)t);
            memset(row + x1 - t, c, (size_t)t);
        }
    }
}

static void draw_box(uint8_t *i420, int w, int h, const tbox_t *b, int thickness, uint8_t Y, uint8_t U, uint8_t V)
{
    uint8_t *u = i420 + (size_t)w * h, *v = u + (size_t)w * h / 4;
    int x0 = (int)b->x1 & ~1, y0 = (int)b->y1 & ~1, x1 = (int)b->x2 & ~1, y1 = (int)b->y2 & ~1;
    plane_border(i420, w, w, h, x0, y0, x1, y1, thickness, Y);
    plane_border(u, w / 2, w / 2, h / 2, x0 / 2, y0 / 2, x1 / 2, y1 / 2, thickness / 2, U);
    plane_border(v, w / 2, w / 2, h / 2, x0 / 2, y0 / 2, x1 / 2, y1 / 2, thickness / 2, V);
}

/* one box per tracked person: the followed one thick green, the others thin red */
static void draw_tracks(uint8_t *i420, int w, int h, const tracker_t *T, int64_t target)
{
    for (int i = 0; i < MAX_TRACKS; ++i) {
        const track_t *t = T->t + i;
        if (!t->used || t->state != TRACKED || !t->activated)
            continue;
        if (t->id == target)
            draw_box(i420, w, h, &t->det, 4, 185, 45, 50);
        else
            draw_box(i420, w, h, &t->det, 2, 82, 90, 240);
    }
}

/* drop a detection that lies mostly inside a higher-scoring one (an upper-body or partial box of the
 * same person, which YOLO's IoU-NMS keeps because its IoU with the full box is small) */
#define DET_CONTAINED 0.70f
static int drop_contained(tbox_t *d, int n)
{
    bool drop[MAX_DETECTIONS] = {false};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n && !drop[i]; ++j) {
            if (j == i || drop[j] || d[j].score < d[i].score || (d[j].score == d[i].score && j > i))
                continue;
            float iw = fminf(d[i].x2, d[j].x2) - fmaxf(d[i].x1, d[j].x1);
            float ih = fminf(d[i].y2, d[j].y2) - fmaxf(d[i].y1, d[j].y1);
            float area = (d[i].x2 - d[i].x1) * (d[i].y2 - d[i].y1);
            if (iw > 0 && ih > 0 && area > 0 && iw * ih > DET_CONTAINED * area)
                drop[i] = true;
        }
    int kept = 0;
    for (int i = 0; i < n; ++i)
        if (!drop[i])
            d[kept++] = d[i];
    return kept;
}

static void stream_offer(const camera_t *c, const uint8_t *nv12, double now, const tracker_t *T, int64_t target)
{
    pthread_mutex_lock(&stream.lock);
    bool wanted = (stream.clients > 0 || stream.recording) && !stream.busy && !stream.closed && now >= stream.next;
    if (wanted) {
        stream.busy = true;
        stream.next = fmax(stream.next + stream.period, now - stream.period);
    }
    pthread_mutex_unlock(&stream.lock);
    if (!wanted)
        return;
    int w = c->width, h = c->height;
    uint8_t *y = stream.frame, *u = y + (size_t)w * h, *v = u + (size_t)w * h / 4;
    for (int r = 0; r < h; ++r)
        memcpy(y + (size_t)r * w, nv12 + (size_t)r * c->stride, (size_t)w);
    const uint8_t *uv = nv12 + (size_t)c->stride * h;
    for (int r = 0; r < h / 2; ++r) {
        const uint8_t *row = uv + (size_t)r * c->stride;
        for (int x = 0; x < w / 2; ++x) {
            u[(size_t)r * (w / 2) + x] = row[2 * x];
            v[(size_t)r * (w / 2) + x] = row[2 * x + 1];
        }
    }
    draw_tracks(stream.frame, w, h, T, target);
    pthread_mutex_lock(&stream.lock);
    stream.pending = true;
    pthread_cond_signal(&stream.frame_cond);
    pthread_mutex_unlock(&stream.lock);
}

static int camera_main(const follow_options_t *o, int out)
{
    struct sigaction action = {.sa_handler = camera_signal};
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, NULL);
    sigaction(SIGTERM, &action, NULL);
    signal(SIGPIPE, SIG_IGN);
    if (setpriority(PRIO_PROCESS, 0, CAMERA_NICE) != 0)
        perror("[camera] nice");

    camera_t cam = {.fd = -1};
    aiq_t aiq = {0};
    camera_yolo_t *yolo = NULL;
    int result = 1;
    char error[CAMERA_YOLO_ERROR_SIZE] = "";
    if (camera_open(&cam, o->width, o->height) != 0)
        goto done;
    if (o->stream_port || o->record_dir) {
        char path[PATH_MAX];
        if (o->record_dir) {
            time_t now = time(NULL);
            char name[64];
            strftime(name, sizeof(name), "follow_%Y%m%d_%H%M%S.mkv", localtime(&now));
            if ((mkdir(o->record_dir, 0755) != 0 && errno != EEXIST) ||
                snprintf(path, sizeof(path), "%s/%s", o->record_dir, name) >= (int)sizeof(path)) {
                fprintf(stderr, "[camera] recording folder %s: %s\n", o->record_dir, strerror(errno));
                goto done;
            }
        }
        if (stream_open(o->stream_port, o->stream_fps, cam.width, cam.height, o->record_dir ? path : NULL) != 0)
            goto done;
    }
    if (aiq_start(&aiq) != 0 || camera_start(&cam) != 0)
        goto done;
    yolo = camera_yolo_open(o->yolo_model, error);
    if (!yolo) {
        fprintf(stderr, "[camera] YOLO: %s\n", error);
        goto done;
    }
    printf("[camera] %dx%d NV12 from %s, YOLO on the NPU at up to %.3g fps, ByteTrack (no ReID)\n", cam.width,
           cam.height, VIDEO_DEVICE, o->yolo_fps);
    fflush(stdout);

    static tracker_t tracker;
    tracker = (tracker_t){.nominal_fps = o->yolo_fps};
    int64_t target = 0;
    uint32_t frame = 0;
    double period = 1 / o->yolo_fps, next = 0, fps_start = mono(), yolo_sum = 0;
    unsigned quiet = 0, fps_frames = 0;
    float fps = 0, yolo_ms = 0;
    camera_yolo_box_t boxes[MAX_DETECTIONS];
    tbox_t dets[MAX_DETECTIONS];
    result = 0;
    while (!camera_stop) {
        struct pollfd p = {.fd = cam.fd, .events = POLLIN};
        int ready = poll(&p, 1, 1000);
        if (ready < 0 && errno != EINTR) {
            perror("[camera] poll");
            result = 1;
            break;
        }
        if (ready <= 0) {
            if (ready == 0 && ++quiet == 3)
                fputs("[camera] WARNING: no frame from the camera for 3 s (dmesg | tail may say why)\n", stderr);
            continue;
        }
        quiet = 0;
        double capture = 0;
        int index = camera_newest(&cam, &capture);
        if (index < 0)
            continue;
        const uint8_t *nv12 = cam.map[index];
        double now = mono();
        if (now >= next) {
            next = fmax(next + period, now - period);
            double start = mono();
            int n = camera_yolo_detect_nv12(yolo, nv12, nv12 + (size_t)cam.stride * cam.height, cam.width,
                                            cam.height, cam.stride, TRACK_LOW, boxes, MAX_DETECTIONS, error);
            if (n < 0) {
                fprintf(stderr, "[camera] YOLO: %s\n", error);
                camera_queue(&cam, index);
                result = 1;
                break;
            }
            double ms = (mono() - start) * 1000;
            yolo_sum += ms;
            for (int i = 0; i < n; ++i)
                dets[i] = (tbox_t){boxes[i].left * cam.width, boxes[i].top * cam.height,
                                   boxes[i].right * cam.width, boxes[i].bottom * cam.height, boxes[i].confidence};
            n = drop_contained(dets, n);
            tracker_update(&tracker, dets, n, capture * 1000);

            /* the followed person: keep the track while ByteTrack keeps it (tracked or lost), else take
             * the confirmed track nearest the image centre */
            const track_t *followed = NULL;
            int tracks = 0;
            for (int i = 0; i < MAX_TRACKS; ++i) {
                const track_t *t = tracker.t + i;
                tracks += t->used && t->state == TRACKED && t->activated;
                if (target && t->used && t->id == target)
                    followed = t;
            }
            if (target && !followed) {
                printf("[camera] track %lld dropped\n", (long long)target);
                target = 0;
            }
            if (!target) {
                double best = INFINITY;
                for (int i = 0; i < MAX_TRACKS; ++i) {
                    const track_t *t = tracker.t + i;
                    double off = fabs((t->det.x1 + t->det.x2) / 2 - cam.width / 2.0);
                    if (t->used && t->state == TRACKED && t->activated && t->last_step == tracker.step &&
                        off < best) {
                        best = off;
                        followed = t;
                    }
                }
                if (followed) {
                    target = followed->id;
                    printf("[camera] following track %lld\n", (long long)target);
                }
            }
            report_t r = {.magic = REPORT_MAGIC, .frame = ++frame, .capture = capture, .width = cam.width,
                          .height = cam.height, .target = (int32_t)target, .tracks = tracks, .detections = n,
                          .fps = fps, .yolo_ms = yolo_ms};
            if (followed && followed->state == TRACKED && followed->last_step == tracker.step) {
                r.found = 1;
                r.box[0] = followed->det.x1 / cam.width;
                r.box[1] = followed->det.y1 / cam.height;
                r.box[2] = followed->det.x2 / cam.width;
                r.box[3] = followed->det.y2 / cam.height;
            }
            if (write(out, &r, sizeof(r)) < 0 && errno == EPIPE)
                break;
            ++fps_frames;
            if (now - fps_start >= 2) {
                fps = (float)(fps_frames / (now - fps_start));
                yolo_ms = (float)(yolo_sum / fps_frames);
                fps_frames = 0;
                yolo_sum = 0;
                fps_start = now;
            }
            fflush(stdout);
        }
        if (o->stream_port || o->record_dir)
            stream_offer(&cam, nv12, now, &tracker, target);
        camera_queue(&cam, index);
    }
done:
    stream_close();
    camera_yolo_close(yolo);
    camera_close(&cam);                 /* stream off before the 3A stops, as rkisp_demo does */
    aiq_stop(&aiq);
    if (result)
        fputs("[camera] stopped with an error: the robot balances with a zero follow command\n", stderr);
    else
        puts("[camera] stopped");
    fflush(stdout);
    return result;
}

/* =========================================================================================== */
/* follow command (runner side, called from the control loop)                                   */
/* =========================================================================================== */
#define IMU_HISTORY 512                 /* 5 s at 100 Hz */

typedef struct {
    follow_options_t opt;
    follow_mlp_t mlp;
    int fd;
    FILE *log;
    double fy_per_height, mount;        /* focal length / image height; camera mount pitch (rad) */
    struct {
        double t, pitch, yaw;
    } imu[IMU_HISTORY];
    size_t imu_count, imu_head;
    double yaw, last_t;
    bool have_t, warned_range, warned_timeout;
    /* camera */
    report_t last;
    bool have_report, ever_seen, visible;
    double report_t_local, seen_capture, seen_yaw, lost_since;
    float box_features[8];              /* ex, ey, width, height, cut left/right/top/bottom */
    /* policy */
    float history[FOLLOW_HISTORY][FOLLOW_FRAME];
    bool history_ready;
    double next_tick, next_status, start, vx, wz;
    double vx_filtered, wz_filtered;    /* low-pass state of the model's [vx, wz] */
    float out[2];
    size_t ticks;
} follow_t;

static void imu_at(const follow_t *f, double t, double *pitch, double *yaw)
{
    if (!f->imu_count) {
        *pitch = *yaw = 0;
        return;
    }
    size_t newest = (f->imu_head + IMU_HISTORY - 1) % IMU_HISTORY;
    size_t oldest = (f->imu_head + IMU_HISTORY - f->imu_count) % IMU_HISTORY;
    if (t >= f->imu[newest].t || f->imu_count == 1) {
        *pitch = f->imu[newest].pitch;
        *yaw = f->imu[newest].yaw;
        return;
    }
    if (t <= f->imu[oldest].t) {
        *pitch = f->imu[oldest].pitch;
        *yaw = f->imu[oldest].yaw;
        return;
    }
    for (size_t k = 1; k < f->imu_count; ++k) {
        size_t b = (newest + IMU_HISTORY - k + 1) % IMU_HISTORY, a = (newest + IMU_HISTORY - k) % IMU_HISTORY;
        if (f->imu[a].t <= t) {
            double span = f->imu[b].t - f->imu[a].t, s = span > 0 ? (t - f->imu[a].t) / span : 1;
            *pitch = f->imu[a].pitch + s * (f->imu[b].pitch - f->imu[a].pitch);
            *yaw = f->imu[a].yaw + s * (f->imu[b].yaw - f->imu[a].yaw);
            return;
        }
    }
    *pitch = f->imu[oldest].pitch;
    *yaw = f->imu[oldest].yaw;
}

/* image row of the floor point D m ahead of the camera, theta = camera pitch (+ = looking down) */
static double floor_row(const follow_t *f, double height, double theta, double d)
{
    double fy = f->fy_per_height * height, cy = height / 2, h = f->opt.camera_height;
    return cy + fy * (h * cos(theta) - d * sin(theta)) / fmax(0.03, d * cos(theta) + h * sin(theta));
}

static void handle_report(follow_t *f, const report_t *r, double now)
{
    f->last = *r;
    f->have_report = true;
    f->report_t_local = now;
    f->warned_timeout = false;
    double W = r->width, H = r->height;
    double left = r->box[0] * W, top = r->box[1] * H, right = r->box[2] * W, bottom = r->box[3] * H;
    if (r->found && W > 0 && H > 0 && right > left && bottom > top) {
        double pitch, yaw;
        imu_at(f, r->capture, &pitch, &yaw);
        double theta = (f->opt.moving_rows ? pitch : 0) + f->mount;   /* fixed rows: a level robot */
        double y_top = floor_row(f, H, theta, TARGET_DISTANCE + TARGET_DEPTH_HALF);
        double y_ref = floor_row(f, H, theta, TARGET_DISTANCE);
        double y_bottom = floor_row(f, H, theta, TARGET_DISTANCE - TARGET_DEPTH_HALF);
        double u_foot = (left + right) / 2, dy = bottom - y_ref;
        double scale = dy < 0 ? y_ref - y_top : y_bottom - y_ref;
        f->box_features[0] = (float)clampd((u_foot - W / 2) / (TARGET_IMAGE_HALF_WIDTH * W), -5, 5);
        f->box_features[1] = (float)clampd(dy / fmax(1, scale), -8, 8);
        f->box_features[2] = (float)((right - left) / W);
        f->box_features[3] = (float)((bottom - top) / H);
        f->box_features[4] = left <= CUT_TOLERANCE_PX;
        f->box_features[5] = right >= W - CUT_TOLERANCE_PX;
        f->box_features[6] = top <= CUT_TOLERANCE_PX;
        f->box_features[7] = bottom >= H - CUT_TOLERANCE_PX;
        f->visible = f->ever_seen = true;
        f->seen_capture = r->capture;
        f->seen_yaw = yaw;
    } else if (f->visible) {
        f->visible = false;
        f->lost_since = r->capture;
    }
}

static void policy_tick(follow_t *f, double now, const int16_t *fb, const double *gyro, double pitch)
{
    static const double gear[ESP_ACTION_COUNT] = GEAR_RATIOS;
    double w[ESP_ACTION_COUNT];
    for (int i = 0; i < ESP_ACTION_COUNT; ++i)
        w[i] = POLICY_JOINT_SIGN[i] * fb[4 + i] * (2 * M_PI / 60) / gear[i];   /* rad/s */
    /* wheel ground speeds: the wheel's rotation relative to the floor, as the odometry in policy_mlp.c */
    double v_left = MODEL_WHEEL_RADIUS_M * (w[4] + gyro[1] - w[0] + w[2]);
    double v_right = MODEL_WHEEL_RADIUS_M * (w[5] + gyro[1] - w[1] + w[3]);
    float frame[FOLLOW_FRAME] = {0};
    double lost = !f->visible && f->ever_seen ? fmax(0, now - f->lost_since) : 0;
    if (f->ever_seen) {
        memcpy(frame, f->box_features, 4 * sizeof(float));
        frame[4] = f->visible;
        frame[5] = (float)clampd(now - f->seen_capture, 0, 1);
        memcpy(frame + 6, f->box_features + 4, 4 * sizeof(float));
        frame[17] = (float)(clampd(f->yaw - f->seen_yaw, -M_PI, M_PI) / M_PI);
    }
    frame[10] = (float)v_left;
    frame[11] = (float)v_right;
    frame[12] = (float)pitch;
    frame[13] = (float)(gyro[1] / 5);
    frame[14] = (float)f->vx;
    frame[15] = (float)f->wz;
    frame[16] = (float)(lost / 3);

    const speed_limits_t *lim = &f->opt.limits;
    double target_vx = 0, target_wz = 0;
    f->out[0] = f->out[1] = 0;
    if (f->ever_seen) {           /* before the first box: no history, stop (handoff README section 3) */
        if (!f->history_ready) {
            for (int k = 0; k < FOLLOW_HISTORY; ++k)
                memcpy(f->history[k], frame, sizeof(frame));
            f->history_ready = true;
        } else {
            memmove(f->history[0], f->history[1], (FOLLOW_HISTORY - 1) * sizeof(f->history[0]));
            memcpy(f->history[FOLLOW_HISTORY - 1], frame, sizeof(frame));
        }
        mlp_run(&f->mlp, &f->history[0][0], f->out);
        if (f->visible || lost < FOLLOW_SEARCH_S) {
            target_vx = clampd(clampd(f->out[0], -1, 1) * FOLLOW_NET_VX_SCALE, -lim->vx, lim->vx);
            target_wz = clampd(clampd(f->out[1], -1, 1) * FOLLOW_NET_WZ_SCALE, -lim->wz, lim->wz);
        }
    }
    /* the output low-pass (alpha 1 = off), then the ramp (as trained); the applied command is what the
     * model sees as last_vx_cmd / last_wz_cmd */
    f->vx_filtered += f->opt.vx_alpha * (target_vx - f->vx_filtered);
    f->wz_filtered += f->opt.wz_alpha * (target_wz - f->wz_filtered);
    f->vx = command_ramp(f->vx, f->vx_filtered, lim->accel_vx, lim->decel_vx, FOLLOW_NET_PERIOD);
    f->wz = command_ramp(f->wz, f->wz_filtered, lim->accel_wz, lim->accel_wz, FOLLOW_NET_PERIOD);
    ++f->ticks;
    if (f->log) {
        fprintf(f->log, "%.4f,%d,%d,%.4f", now - f->start, f->last.target, f->visible,
                f->have_report ? now - f->report_t_local : -1);
        for (int i = 0; i < FOLLOW_FRAME; ++i)
            fprintf(f->log, ",%.6g", frame[i]);
        fprintf(f->log, ",%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n", f->out[0], f->out[1], f->vx_filtered, f->wz_filtered,
                f->vx, f->wz);
    }
}

static void follow_command(void *user, const policy_config_t *cfg, double now, const int16_t *fb,
                           const double *gyro, const double *gravity, double *cmd)
{
    follow_t *f = user;
    if (!f->warned_range) {
        f->warned_range = true;
        if (!cfg->commands)
            fputs("follow: WARNING: this balance model takes no velocity command; following does nothing\n", stderr);
        f->start = now;
    }
    /* IMU: pitch (+ = nose down) and yaw integrated about the gravity direction (+ = left) */
    double g = sqrt(gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]);
    double pitch = atan2(gravity[0], -gravity[2]);
    double yaw_rate = g > 0 ? -(gyro[0] * gravity[0] + gyro[1] * gravity[1] + gyro[2] * gravity[2]) / g : gyro[2];
    if (f->have_t)
        f->yaw += yaw_rate * clampd(now - f->last_t, 0, 0.1);
    f->have_t = true;
    f->last_t = now;
    f->imu[f->imu_head].t = now;
    f->imu[f->imu_head].pitch = pitch;
    f->imu[f->imu_head].yaw = f->yaw;
    f->imu_head = (f->imu_head + 1) % IMU_HISTORY;
    if (f->imu_count < IMU_HISTORY)
        ++f->imu_count;

    report_t r;
    for (int i = 0; i < 16 && read(f->fd, &r, sizeof(r)) == (ssize_t)sizeof(r); ++i)
        if (r.magic == REPORT_MAGIC)
            handle_report(f, &r, now);
    if (f->visible && now - f->report_t_local > DETECTOR_TIMEOUT_S) {
        f->visible = false;
        f->lost_since = f->report_t_local;
    }
    if (f->have_report && !f->warned_timeout && now - f->report_t_local > DETECTOR_TIMEOUT_S) {
        f->warned_timeout = true;
        fprintf(stderr, "follow: WARNING: no camera report for %.1f s\n", DETECTOR_TIMEOUT_S);
    }

    if (now >= f->next_tick) {
        f->next_tick = f->next_tick && now - f->next_tick < FOLLOW_NET_PERIOD ? f->next_tick + FOLLOW_NET_PERIOD
                                                                          : now + FOLLOW_NET_PERIOD;
        policy_tick(f, now, fb, gyro, pitch);
    }
    cmd[CMD_VX] = f->opt.dry ? 0 : f->vx;
    cmd[CMD_VY] = 0;
    cmd[CMD_WZ] = f->opt.dry ? 0 : f->wz;

    if (now >= f->next_status) {
        f->next_status = now + 1;
        if (!f->have_report)
            printf("follow: waiting for the camera%s\n", f->opt.dry ? " (dry run)" : "");
        else
            printf("follow: track %d %s | ex %+.2f ey %+.2f box %.2fx%.2f cut %d%d%d%d | lost %.1f s | "
                   "vL %+.2f vR %+.2f | out %+.2f %+.2f -> vx %+.3f wz %+.3f%s | camera %.1f fps, yolo %.0f ms, "
                   "%d tracks\n",
                   f->last.target, f->visible ? "seen" : f->ever_seen ? "LOST" : "none",
                   f->box_features[0], f->box_features[1], f->box_features[2], f->box_features[3],
                   (int)f->box_features[4], (int)f->box_features[5], (int)f->box_features[6],
                   (int)f->box_features[7], !f->visible && f->ever_seen ? now - f->lost_since : 0.0,
                   f->history_ready ? f->history[FOLLOW_HISTORY - 1][10] : 0.f,
                   f->history_ready ? f->history[FOLLOW_HISTORY - 1][11] : 0.f, f->out[0], f->out[1], f->vx,
                   f->wz, f->opt.dry ? " (dry run: sending 0)" : "", f->last.fps, f->last.yolo_ms, f->last.tracks);
        if (f->log)
            fflush(f->log);
    }
}

/* =========================================================================================== */
/* options and main                                                                             */
/* =========================================================================================== */
static void usage(const char *program)
{
    printf("Usage: %s [--model FOLDER] [follow options] [CPU runner options]\n"
           "  Balances with a CPU policy and follows the person the camera tracks: YOLO on the NPU,\n"
           "  ByteTrack and the trackingRL follow model on the CPU set its vx and wz commands.\n"
           "  The gamepad keeps its stop button; its sticks are ignored. Ctrl+C stops.\n"
           "\n"
           "  --model FOLDER          main control (balance) CPU policy folder, as run_with_camera_rl-cpu\n"
           "                          (default " MODEL_MLP_CPU "; --models lists them). It must take\n"
           "                          velocity commands (6699, 3999)\n"
           "  --max-speed M           top speed forward and backward in m/s (default %g; the follow network was\n"
           "                          trained for at most 1, so it can only lower it)\n"
           "  --follow-model PATH     follow.f32 or its folder (default " FOLLOW_NET_MODEL ")\n"
           "  --yolo-model FILE       576x352 raw6 person RKNN (default " YOLO_MODEL ")\n"
           "  --yolo-fps N            detector rate limit (default 10, as in training)\n"
           "  --camera-size WxH       capture size (default 576x324, the training image)\n"
           "  --camera-fov-y DEG      vertical field of view (default 44, training value)\n"
           "  --camera-pitch DEG      camera mount pitch, + = looking down (default -8, training value)\n"
           "  --camera-height M       camera height above the floor (default 0.248, training value)\n"
           "  --moving-rows           move the 1.75/2/2.25 m floor rows with the robot's pitch, as in training\n"
           "                          (default: fixed rows for a level robot)\n"
           "  --stream PORT           MJPEG preview with boxes at http://<board-ip>:PORT/ (default off)\n"
           "  --stream-fps N          preview and recording rate (default 5)\n"
           "  --record                record the camera image with the boxes to camera_recordings/\n"
           "                          follow_<date>_<time>.mkv (VLC plays it; stops at 1000 MB)\n"
           "  --record-dir DIR        record into DIR instead (implies --record)\n"
           "  --follow-vx-alpha A     low-pass the model's vx output every 50 ms: vx += A (out - vx);\n"
           "                          0.01..1, 1 = off (default 1); e.g. 0.3 = about 1.1 Hz cutoff\n"
           "  --follow-wz-alpha A     the same for wz, separately (default 1 = off)\n"
           "  --follow-dry            compute and print the follow command but send vx = wz = 0\n"
           "  --follow-log FILE       CSV of every 20 Hz follow step: observation frame, outputs, command\n"
           "  --camera-test           camera, YOLO, ByteTrack and the follow model only: no motors, no IMU\n"
           "                          (robot inputs 0); prints the command it would send. Ctrl+C stops\n"
           "\n"
           "CPU runner options follow.\n", program, FOLLOW_NET_MAX_VX);
}

static bool follow_value(const char *arg, const char *name, int argc, char **argv, int *i, const char **value)
{
    size_t n = strlen(name);
    if (strncmp(arg, name, n) != 0 || (arg[n] != 0 && arg[n] != '='))
        return false;
    *value = arg[n] == '=' ? arg + n + 1 : *i + 1 < argc ? argv[++*i] : NULL;
    return true;
}

static bool number(const char *name, const char *text, double lo, double hi, double *out)
{
    char *end;
    double v = text ? strtod(text, &end) : NAN;
    if (!text || end == text || *end || !(v >= lo && v <= hi)) {
        fprintf(stderr, "%s must be a number from %g to %g\n", name, lo, hi);
        return false;
    }
    *out = v;
    return true;
}

/* a relative path: as given if it exists, else from the folder above build/ (where models/ is) */
static void resolve(char out[PATH_MAX], const char *path)
{
    struct stat st;
    if (path[0] == '/' || stat(path, &st) == 0) {
        snprintf(out, PATH_MAX, "%s", path);
        return;
    }
    char here[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", here, PATH_MAX - 1);
    if (n <= 0) {
        snprintf(out, PATH_MAX, "%s", path);
        return;
    }
    here[n] = 0;
    char *slash = strrchr(here, '/');
    if (slash)
        *slash = 0;
    slash = strrchr(here, '/');
    if (slash && strncmp(slash + 1, "build", 5) == 0)
        *slash = 0;
    if (strlen(here) + strlen(path) + 2 > PATH_MAX) {
        snprintf(out, PATH_MAX, "%s", path);
        return;
    }
    strcpy(out, here);
    strcat(out, "/");
    strcat(out, path);
}

int main(int argc, char **argv)
{
    follow_options_t o = {.model = FOLLOW_NET_MODEL, .yolo_model = YOLO_MODEL, .yolo_fps = FOLLOW_NET_YOLO_FPS,
                          .limits = FOLLOW_NET_LIMITS, .fov_y_deg = FOLLOW_NET_FOV_Y_DEG,
                          .mount_pitch_deg = FOLLOW_NET_CAM_PITCH_DEG, .camera_height = FOLLOW_NET_CAM_HEIGHT,
                          .stream_fps = PREVIEW_FPS, .vx_alpha = FOLLOW_NET_ALPHA, .wz_alpha = FOLLOW_NET_ALPHA,
                          .width = FOLLOW_NET_IMAGE_WIDTH, .height = FOLLOW_NET_IMAGE_HEIGHT};
    char **runner = calloc((size_t)argc + 1, sizeof(*runner));
    if (!runner)
        return 1;
    int n_runner = 0;
    runner[n_runner++] = argv[0];
    bool camera = true, help = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i], *value;
        double v;
        if (follow_value(arg, "--follow-model", argc, argv, &i, &value)) {
            if (!(o.model = value))
                return fprintf(stderr, "--follow-model needs a value\n"), 2;
        } else if (follow_value(arg, "--yolo-model", argc, argv, &i, &value)) {
            if (!(o.yolo_model = value))
                return fprintf(stderr, "--yolo-model needs a value\n"), 2;
        } else if (follow_value(arg, "--follow-log", argc, argv, &i, &value)) {
            if (!(o.log_path = value))
                return fprintf(stderr, "--follow-log needs a value\n"), 2;
        } else if (follow_value(arg, "--max-speed", argc, argv, &i, &value)) {
            if (!number("--max-speed", value, 0.05, 10, &o.limits.vx))
                return 2;
        } else if (follow_value(arg, "--yolo-fps", argc, argv, &i, &value)) {
            if (!number("--yolo-fps", value, 1, 30, &o.yolo_fps))
                return 2;
        } else if (follow_value(arg, "--camera-fov-y", argc, argv, &i, &value)) {
            if (!number("--camera-fov-y", value, 10, 150, &o.fov_y_deg))
                return 2;
        } else if (follow_value(arg, "--camera-pitch", argc, argv, &i, &value)) {
            if (!number("--camera-pitch", value, -60, 60, &o.mount_pitch_deg))
                return 2;
        } else if (follow_value(arg, "--camera-height", argc, argv, &i, &value)) {
            if (!number("--camera-height", value, 0.05, 2, &o.camera_height))
                return 2;
        } else if (follow_value(arg, "--stream", argc, argv, &i, &value)) {
            if (!number("--stream", value, 1, 65535, &v))
                return 2;
            o.stream_port = (int)v;
        } else if (follow_value(arg, "--stream-fps", argc, argv, &i, &value)) {
            if (!number("--stream-fps", value, 0.5, 30, &o.stream_fps))
                return 2;
        } else if (follow_value(arg, "--camera-size", argc, argv, &i, &value)) {
            char *end = NULL;
            long w = value ? strtol(value, &end, 10) : 0, h = 0;
            if (end && (*end == 'x' || *end == 'X'))
                h = strtol(end + 1, &end, 10);
            if (!end || *end || w < 64 || w > 2304 || h < 64 || h > 1296 || w % 2 || h % 2)
                return fprintf(stderr, "--camera-size must be WIDTHxHEIGHT, even, up to 2304x1296\n"), 2;
            o.width = (int)w;
            o.height = (int)h;
        } else if (follow_value(arg, "--record-dir", argc, argv, &i, &value)) {
            if (!(o.record_dir = value))
                return fprintf(stderr, "--record-dir needs a value\n"), 2;
        } else if (strcmp(arg, "--record") == 0) {
            if (!o.record_dir)
                o.record_dir = "camera_recordings";
        } else if (follow_value(arg, "--follow-vx-alpha", argc, argv, &i, &value)) {
            if (!number("--follow-vx-alpha", value, 0.01, 1, &o.vx_alpha))
                return 2;
        } else if (follow_value(arg, "--follow-wz-alpha", argc, argv, &i, &value)) {
            if (!number("--follow-wz-alpha", value, 0.01, 1, &o.wz_alpha))
                return 2;
        } else if (strcmp(arg, "--moving-rows") == 0) {
            o.moving_rows = true;
        } else if (strcmp(arg, "--follow-dry") == 0) {
            o.dry = true;
        } else if (strcmp(arg, "--camera-test") == 0) {
            o.camera_test = true;
        } else {
            /* runner modes that do not drive the robot run without the camera and the follow model */
            const char *plain[] = {"--help", "-h", "--models", "--terms", "--check", "--model-test", "--loop-test",
                                   "--imu-test"};
            for (size_t k = 0; k < sizeof(plain) / sizeof(*plain); ++k)
                if (strcmp(arg, plain[k]) == 0)
                    camera = false;
            help |= strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0;
            runner[n_runner++] = argv[i];
        }
    }
    if (help)
        usage(argv[0]);
    run_policy_set_default_model(MODEL_MLP_CPU);
    run_policy_set_limits(&o.limits);
    if (!camera) {
        int code = run_policy_main(n_runner, runner);
        free(runner);
        return code;
    }

    static follow_t f;
    f.opt = o;
    f.fd = -1;
    f.fy_per_height = 1 / (2 * tan(o.fov_y_deg * M_PI / 360));
    f.mount = o.mount_pitch_deg * M_PI / 180;
    char model[PATH_MAX], yolo[PATH_MAX];
    resolve(model, o.model);
    struct stat st;
    if (stat(model, &st) == 0 && S_ISDIR(st.st_mode) && strlen(model) + 12 < PATH_MAX)
        strcat(model, "/follow.f32");
    resolve(yolo, o.yolo_model);
    f.opt.yolo_model = yolo;
    static char record_dir[PATH_MAX];
    if (o.record_dir) {
        resolve(record_dir, o.record_dir);
        f.opt.record_dir = record_dir;
    }
    if (mlp_load(&f.mlp, model) != 0)
        return 1;
    if (access(yolo, R_OK) != 0) {
        fprintf(stderr, "YOLO model %s: %s\n", yolo, strerror(errno));
        return 1;
    }
    if (o.log_path) {
        f.log = fopen(o.log_path, "w");
        if (!f.log) {
            fprintf(stderr, "--follow-log %s: %s\n", o.log_path, strerror(errno));
            return 1;
        }
        fputs("t,target,visible,report_age", f.log);
        const char *names[FOLLOW_FRAME] = {"ex", "ey", "bbox_width", "bbox_height", "visible_in", "bbox_age",
                                           "cut_left", "cut_right", "cut_top", "cut_bottom", "v_left", "v_right",
                                           "pitch", "pitch_rate", "last_vx_cmd", "last_wz_cmd", "lost_time",
                                           "yaw_since_seen"};
        for (int i = 0; i < FOLLOW_FRAME; ++i)
            fprintf(f.log, ",%s", names[i]);
        fputs(",out_vx,out_wz,filtered_vx,filtered_wz,cmd_vx,cmd_wz\n", f.log);
    }
    printf("follow model %s (%u", model, f.mlp.sizes[0]);
    for (uint32_t i = 1; i <= f.mlp.layers; ++i)
        printf(" -> %u", f.mlp.sizes[i]);
    putchar(')');
    for (int k = 0; k < 2; ++k) {
        double a = k ? o.wz_alpha : o.vx_alpha;
        if (a < 1)
            printf(", %s low-pass alpha %.3g (cutoff %.2f Hz)", k ? "wz" : "vx", a,
                   -log(1 - a) / (2 * M_PI * FOLLOW_NET_PERIOD));
    }
    printf(", camera %dx%d fov_y %.3g deg pitch %+.3g deg height %.3g m, %s floor rows%s\n", o.width, o.height,
           o.fov_y_deg, o.mount_pitch_deg, o.camera_height, o.moving_rows ? "moving (pitch)" : "fixed",
           o.dry ? ", DRY RUN (commands stay 0)" : "");

    int fds[2];
    if (pipe2(fds, O_CLOEXEC | O_NONBLOCK) != 0) {
        perror("camera pipe");
        return 1;
    }
    fflush(stdout);
    fflush(stderr);
    if (f.log)
        fflush(f.log);                      /* else the camera process writes the buffered header again */
    pid_t parent = getpid(), child = fork();
    if (child < 0) {
        perror("fork camera");
        return 1;
    }
    if (child == 0) {
        close(fds[0]);
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) < 0 || getppid() != parent)
            _exit(1);
        if (f.log)
            fclose(f.log);
        _exit(camera_main(&f.opt, fds[1]));
    }
    close(fds[1]);
    f.fd = fds[0];
    int code;
    if (o.camera_test) {
        struct sigaction action = {.sa_handler = camera_signal};
        sigemptyset(&action.sa_mask);
        sigaction(SIGINT, &action, NULL);
        sigaction(SIGTERM, &action, NULL);
        static const int16_t still[ESP_FEEDBACK_COUNT];
        const double gyro[3] = {0}, gravity[3] = {0, 0, -1};
        double cmd[CMD_COUNT] = {0};
        static const policy_config_t model_cfg = {.commands = true};
        while (!camera_stop && waitpid(child, NULL, WNOHANG) == 0) {
            follow_command(&f, &model_cfg, mono(), still, gyro, gravity, cmd);
            usleep(10000);
        }
        code = 0;
    } else {
        run_policy_set_command_hook(follow_command, &f);
        code = run_policy_main(n_runner, runner);
        run_policy_set_command_hook(NULL, NULL);
    }

    kill(child, SIGTERM);
    int status;
    double deadline = mono() + 5;
    while (waitpid(child, &status, WNOHANG) == 0) {
        if (mono() > deadline) {
            fputs("camera process did not stop within 5 s: killed\n", stderr);
            kill(child, SIGKILL);
            waitpid(child, &status, 0);
            break;
        }
        usleep(20000);
    }
    if (f.log)
        fclose(f.log);
    free(f.mlp.data);
    free(runner);
    return code;
}
