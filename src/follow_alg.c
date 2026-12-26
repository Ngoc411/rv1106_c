/*
 * Follow one person with two PID controllers while a CPU policy balances: the common part of
 * run_policy_gru_follow_alg (GRU balance models) and run_policy_mlp_follow_alg (MLP ones).
 * Settings: config/limits.h (speeds, ramps), config/follow.h (PIDs, dead zone, filters), config/camera.h, config/robot.h.
 *
 *   camera process (forked, nice 10): as run_policy_mlp_follow
 *       V4L2 /dev/video11 NV12 640x480 (the calibrated image) + librkaiq 3A -> YOLOv8n person on the NPU
 *       -> ByteTrack (no ReID) -> the followed track -> one report per detector frame through a pipe;
 *       optional MJPEG preview (--stream PORT) and recording (--record), with the keep-distance line in yellow
 *   this process (the balance runner, SCHED_FIFO): run_policy_cpu_main's control loop calls follow_command()
 *       every cycle (100 Hz): camera height and tilt from the joints and the IMU (kept 2.5 s, so each camera
 *       frame is judged with the pose at its capture), the camera reports, and every 20 ms (50 Hz) the PIDs
 *       -> the balance policy's vx and wz command (replaces the gamepad's).
 *
 * The algorithm, inputs: the followed person's box, the body tilt (projected gravity x, y) and the hip/knee counts.
 *   foot = middle of the box's bottom edge (x, y), the image 640x480 with y down
 *   camera height h = mean of both legs' joint 3 (camera) height (leg kinematics below, gravity x and y),
 *   camera pitch = CAM_MOUNT_DEG + asin(gravity x),
 *   gravity x is first freed of the false tilt the IMU shows while the robot speeds up, slows down or rocks
 *   (true_tilt)
 *   keep-distance line = the image row of the floor --keep-distance m ahead (camera model below)
 *   ex = image centre x - foot x (px, + = person left)            -> wz = PID(ex), |wz| <= limits.wz
 *   ey = keep-distance line y - foot y (px, + = person farther)   -> vx = PID(ey), |vx| <= limits.vx (--max-speed)
 *   feet within --dead-zone m of the line: vx = 0 exactly, so the balance model holds its position
 *   then the rate limits (the same forward and backward): limits.accel_vx speeding up, decel_vx slowing, accel_wz;
 *   the integrals stop growing while the command is held back (anti-windup)
 *   then optional output low-pass filters, vx and wz separately (--follow-vx-alpha, --follow-wz-alpha)
 *   feet cut off by the image bottom: ey = min(0, ey) and vx <= 0 (back up if the line is in view, never
 *   forward)
 *   no target, target lost in a frame, or the newest frame older than 0.3 s -> target vx = wz = 0, reached
 *   through the same limits (a single missed frame does not jerk the robot); the integrals reset, except
 *   for a target lost under 0.5 s (a missed frame or two), which keeps them
 *   an RBR1MIX model that has fallen stays locked until its command has been near 0 (a driver lets go of the stick):
 *   the follow command is 0 while it is locked, then following goes on by itself
 * Everything after the follow options goes to the CPU runner unchanged (see --help).
 */
#define _GNU_SOURCE
#include "follow_alg.h"

#include "camera_yolo.h"
#include "config/camera.h"
#include "config/follow.h"
#include "config/robot.h"
#include "mpu9265.h"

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

typedef struct {
    const char *yolo_model, *log_path, *record_dir;
    double yolo_fps, stream_fps, keep_distance;
    double wz_pid[3], vx_pid[3];        /* kp, ki, kd */
    double dead_zone;                   /* m */
    double vx_alpha, wz_alpha;          /* output low-pass per 20 ms step: y += alpha (x - y); 1 = off */
    int width, height, stream_port;
    speed_limits_t limits;              /* config/limits.h, --max-speed */
    bool dry, camera_test;
} follow_options_t;

/* the keep-distance row now (px, NAN until known): written by the control loop, drawn by the camera process */
static volatile float *keep_line;

#define REPORT_MAGIC 0x524c4f46u        /* "FOLR" */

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
                            "<p style=\"margin:8px\">thick green box: followed person; thin red box: other tracks; yellow line: keep distance</p>"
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
        printf("[camera] recording %.3g fps (camera image with the boxes and the keep-distance line) to %s\n", fps,
               record_path);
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

/* a 2 px horizontal line at row y */
static void draw_hline(uint8_t *i420, int w, int h, float yf, uint8_t Y, uint8_t U, uint8_t V)
{
    if (!(yf >= 0 && yf < h - 1))
        return;
    int y = (int)yf & ~1;
    uint8_t *u = i420 + (size_t)w * h, *v = u + (size_t)w * h / 4;
    memset(i420 + (size_t)y * w, Y, (size_t)w);
    memset(i420 + (size_t)(y + 1) * w, Y, (size_t)w);
    memset(u + (size_t)(y / 2) * (w / 2), U, (size_t)w / 2);
    memset(v + (size_t)(y / 2) * (w / 2), V, (size_t)w / 2);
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
    if (keep_line)
        draw_hline(stream.frame, w, h, *keep_line, 210, 16, 146);   /* the keep-distance line, yellow */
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
/* camera height and tilt: leg kinematics and the camera model                                  */
/* =========================================================================================== */
/* the robot's forward speed in m/s from the motor speeds and the pitch rate (rad/s) */
static double forward_speed(const int16_t *fb, double pitch_rate)
{
    static const double gear[] = GEAR_RATIOS;
    double w[6];
    for (int i = 0; i < 6; ++i)
        w[i] = POLICY_JOINT_SIGN[i] * fb[4 + i] * (2 * M_PI / 60) / gear[i];
    return WHEEL_RADIUS_M * (pitch_rate + (w[4] + w[5] - w[0] - w[1] + w[2] + w[3]) / 2);
}

/* Projected gravity x without the false tilt of the robot's own acceleration a: the accelerometer cannot tell
 * a from a lean of -atan(a / g), and the IMU filter follows it with the time constant MPU_GRAVITY_TAU_S. The
 * same low-pass of a is (v - lowpass(v)) / tau. Left in, it moves the keep-distance line by ~30 px at 0.5 m/s^2
 * in the direction that speeds the robot up further: a steady swing of +-20 cm every 3.7 s (test_164,
 * 2026-12-25, where this explains the gyro - gravity difference to 0.1 deg).
 * That is not exact while the body rocks (~0.9 Hz driving backward: 6 px left, which fed the rocking), so the tilt
 * follows the gyro and only slowly the corrected gravity; the gyro's constant error (1.45 deg/s in pitch on this
 * robot) is learned in a few seconds. About 1.3 px left (test_169, test_170). */
typedef struct {
    bool ready;
    double t, slow_v, tilt, bias;       /* bias: the gyro's constant error, rad/s */
} tilt_fix_t;

static double true_tilt(tilt_fix_t *s, double now, double v, double pitch_rate, double gx)
{
    double dt = now - s->t;
    bool restart = !s->ready || !(dt >= 0 && dt < 0.2);
    if (restart)
        s->slow_v = v;
    else
        s->slow_v += (v - s->slow_v) * dt / (MPU_GRAVITY_TAU_S + dt);
    s->ready = true;
    s->t = now;
    double lean = clampd(atan((v - s->slow_v) / MPU_GRAVITY_TAU_S / 9.81), -0.2, 0.2);
    double tilt = asin(clampd(gx, -1, 1)) + lean;
    if (!restart)
        s->tilt += (pitch_rate - s->bias) * dt;
    double off = tilt - s->tilt;
    if (restart || !(fabs(off) < TILT_SNAP)) {
        s->tilt = tilt;
    } else {
        s->tilt += 2 * TILT_W * off * dt;
        s->bias = clampd(s->bias - TILT_W * TILT_W * off * dt, -TILT_BIAS_MAX, TILT_BIAS_MAX);
    }
    return sin(s->tilt);
}

/* joint i's position in deg as the balance model's observation has it before the reference is taken off:
 * the raw ESP32 count through the policy's sign filter, POLICY_JOINT_SIGN (feedback: 0 left hip, 1 right hip,
 * 2 left knee, 3 right knee) */
static double joint_deg(const int16_t *fb, int i)
{
    return POLICY_JOINT_SIGN[i] * fb[i] / POLICY_COUNTS_PER_RAD * 180 / M_PI;
}

/* one leg's angles for joint3_height, in deg: hip theta2, knee theta1 */
static void leg_angles(const int16_t *fb, int hip, int knee, double *theta2, double *theta1)
{
    *theta2 = HIP_ZERO_DEG - joint_deg(fb, hip);
    *theta1 = joint_deg(fb, knee) + KNEE_ZERO_DEG;
}

/* joint 3 (the camera) height above the ground in mm for one leg: theta2 hip, theta1 knee (deg, from
 * leg_angles); gx, gy = projected gravity along body x and y (unit vector). With gy = 0 it equals the 2D
 * side-view formula. */
static double joint3_height(double theta2, double theta1, double gx, double gy)
{
    double a = theta2 * M_PI / 180, b = a + theta1 * M_PI / 180;
    double dx = LEG_LINK_MM * (cos(a) + cos(b)) + JOINT3_X_MM;    /* joint 3 vs the wheel axle, body frame */
    double dz = -LEG_LINK_MM * (sin(a) + sin(b)) + JOINT3_Z_MM;
    double up_z = sqrt(fmax(0, 1 - gx * gx - gy * gy));
    return -gx * dx + up_z * dz + WHEEL_RADIUS_M * 1000 * sqrt(fmax(0, 1 - gy * gy));
}

/* camera height in m: the mean of both legs' joint 3 heights (feedback: left hip, right hip, left knee,
 * right knee, ...) */
static double camera_height(const int16_t *fb, double gx, double gy)
{
    double t2, t1, h;
    leg_angles(fb, 0, 2, &t2, &t1);                /* left hip, left knee */
    h = joint3_height(t2, t1, gx, gy);
    leg_angles(fb, 1, 3, &t2, &t1);                /* right hip, right knee */
    h += joint3_height(t2, t1, gx, gy);
    return h / 2000;
}

/* camera pitch in rad (+ = looking down) from the projected gravity x */
static double camera_pitch(double g)
{
    return CAM_MOUNT_DEG * M_PI / 180 + asin(clampd(g, -1, 1));
}

/* image row (px from the top) of the floor point d m ahead, for camera height h (m) and pitch (rad) */
static double floor_row(double h, double pitch, double d)
{
    d += CAM_D_OFFSET;
    return CAM_CY + CAM_FY * (h * cos(pitch) - d * sin(pitch)) / fmax(0.03, d * cos(pitch) + h * sin(pitch));
}

/* =========================================================================================== */
/* follow PID controller (runner side, called from the control loop)                           */
/* =========================================================================================== */
typedef struct {
    double kp, ki, kd, limit;           /* limit: |output| of the I term */
    double integral;
} pid_ctl_t;

static void pid_reset(pid_ctl_t *c)
{
    c->integral = 0;
}

/* the output: kp e + ki integral(e dt) + kd de/dt */
static double pid_output(const pid_ctl_t *c, double e, double rate)
{
    return c->kp * e + c->ki * c->integral + c->kd * rate;
}

/* after the command is applied: integrate e dt unless the applied command is held short of the PID output on
 * the side the error pushes (a limit, the direction rule or a ramp: conditional-integration anti-windup);
 * KI x integral stays within the limit */
static void pid_integrate(pid_ctl_t *c, double e, double dt, double applied, double output)
{
    if (c->ki <= 0) {
        c->integral = 0;
        return;
    }
    bool held = (e > 0 && applied < output - 1e-9) || (e < 0 && applied > output + 1e-9);
    if (!held)
        c->integral = clampd(c->integral + e * dt, -c->limit / c->ki, c->limit / c->ki);
}

typedef struct {
    bool seen;
    double foot_x, foot_y;              /* px: middle of the box's bottom edge */
    double line_y;                      /* px: the keep-distance row at the frame's capture */
    double cam_h, cam_pitch;            /* m, rad: the camera at the frame's capture */
    double ex, ey;                      /* px: the PID errors */
    bool hold;                          /* the feet are within the dead zone: do not drive */
    bool cut;                           /* the box touches the image bottom: the feet are not in view */
    double dex, dey;                    /* px/s: their rates between consecutive frames (0 if none) */
} goal_t;

static const goal_t NO_GOAL = {.foot_x = NAN, .foot_y = NAN, .line_y = NAN, .cam_h = NAN, .cam_pitch = NAN};

#define POSE_HISTORY 256                /* 2.56 s at 100 Hz */

typedef struct {
    follow_options_t opt;
    int fd;
    FILE *log;
    report_t last;
    bool have_report, started, warned_timeout;
    double report_local, start, next_tick, next_status;
    /* camera height and pitch, every control cycle */
    struct {
        double t, h, pitch;
    } pose[POSE_HISTORY];
    size_t pose_count, pose_head;
    double now_h, now_pitch;
    tilt_fix_t tilt;
    bool holding;                       /* in the dead zone */
    /* controller */
    bool have_identity;
    int32_t identity;
    bool have_observation, observation_lost;
    double observation_time;
    bool have_update;
    double last_update;
    bool have_error;
    double error_t, error_x, error_y;
    pid_ctl_t pid_wz, pid_vx;
    double lost_since;                  /* when the target was last seen (for LOST_HOLD) */
    double v, w;                        /* the command after the rate limits */
    double v_out, w_out;                /* ... and after the output low-pass: what is sent */
    const char *mode, *reason;
    goal_t goal;
} follow_t;

/* camera height and pitch at time t (linear between control cycles; the ends are held) */
static void pose_at(const follow_t *f, double t, double *h, double *pitch)
{
    if (!f->pose_count) {
        *h = f->now_h, *pitch = f->now_pitch;
        return;
    }
    size_t newest = (f->pose_head + POSE_HISTORY - 1) % POSE_HISTORY;
    size_t oldest = (f->pose_head + POSE_HISTORY - f->pose_count) % POSE_HISTORY;
    if (t >= f->pose[newest].t || f->pose_count == 1) {
        *h = f->pose[newest].h, *pitch = f->pose[newest].pitch;
        return;
    }
    for (size_t k = 1; k < f->pose_count; ++k) {
        size_t b = (newest + POSE_HISTORY - k + 1) % POSE_HISTORY, a = (newest + POSE_HISTORY - k) % POSE_HISTORY;
        if (f->pose[a].t <= t) {
            double span = f->pose[b].t - f->pose[a].t, s = span > 0 ? (t - f->pose[a].t) / span : 1;
            *h = f->pose[a].h + s * (f->pose[b].h - f->pose[a].h);
            *pitch = f->pose[a].pitch + s * (f->pose[b].pitch - f->pose[a].pitch);
            return;
        }
    }
    *h = f->pose[oldest].h, *pitch = f->pose[oldest].pitch;
}

/* a new target: forget the old one's frames and PID state (the command itself ramps from where it is) */
static void controller_reset(follow_t *f)
{
    f->have_observation = false;
    f->have_error = false;
    f->holding = false;
    pid_reset(&f->pid_wz);
    pid_reset(&f->pid_vx);
}

/* a camera report: the errors of the frame, with the camera height and tilt of its capture */
static void handle_report(follow_t *f, const report_t *r, double now)
{
    f->last = *r;
    f->have_report = true;
    f->report_local = now;
    f->warned_timeout = false;
    if (!f->have_identity || f->identity != r->target) {
        f->have_identity = true;
        f->identity = r->target;
        controller_reset(f);
    }
    double W = r->width > 0 ? r->width : IMAGE_WIDTH, H = r->height > 0 ? r->height : IMAGE_HEIGHT;
    double box[4] = {r->box[0] * W, r->box[1] * H, r->box[2] * W, r->box[3] * H};
    bool lost = !(r->target && r->found && box[0] < box[2] && box[1] < box[3]);
    goal_t g = NO_GOAL;
    if (!lost) {
        g.seen = true;
        g.foot_x = (box[0] + box[2]) / 2;
        g.foot_y = box[3];
        pose_at(f, r->capture, &g.cam_h, &g.cam_pitch);
        g.line_y = floor_row(g.cam_h, g.cam_pitch, f->opt.keep_distance);
        g.ex = W / 2 - g.foot_x;
        g.ey = g.line_y - g.foot_y;
        /* feet cut off by the image bottom: they are at or below the edge, so the person is at least as near as
         * the edge says. Back up by that much if the line is in view; never drive forward on a cut box. */
        g.cut = box[3] >= H - 2;
        if (g.cut)
            g.ey = fmin(0, g.ey);
        double keep = f->opt.keep_distance, zone = f->opt.dead_zone * (f->holding ? 1 : DEAD_ZONE_STOP);
        f->holding = !g.cut && zone > 0 && g.foot_y < floor_row(g.cam_h, g.cam_pitch, keep - zone) &&
                     g.foot_y > floor_row(g.cam_h, g.cam_pitch, keep + zone);
        g.hold = f->holding;
        double span = r->capture - f->error_t;
        if (f->have_error && span > .01 && span < .5) {
            g.dex = (g.ex - f->error_x) / span;
            g.dey = (g.ey - f->error_y) / span;
        }
        f->have_error = true;
        f->error_t = r->capture;
        f->error_x = g.ex;
        f->error_y = g.ey;
    } else {
        f->have_error = false;
    }
    if (!f->have_observation || r->capture > f->observation_time) {
        f->have_observation = true;
        f->observation_time = r->capture;
        f->observation_lost = lost;
    }
    f->goal = g;
}

/* every 20 ms: the target command (the PIDs, or 0 when there is nothing to follow), then the rate limits.
 * locked: the balance model has fallen or is getting up and holds its own command at 0 */
static void update(follow_t *f, double now, bool locked)
{
    const goal_t *g = &f->goal;
    const speed_limits_t *lim = &f->opt.limits;
    double dt = f->have_update ? now - f->last_update : FOLLOW_PERIOD;
    if (!isfinite(now) || dt < 0 || dt > 1) {   /* a broken clock or a stalled loop: no ramp to trust */
        f->v = f->w = f->v_out = f->w_out = 0;
        f->have_update = isfinite(now);
        f->last_update = now;
        f->mode = "STOP";
        f->reason = "control time jumped";
        pid_reset(&f->pid_wz);
        pid_reset(&f->pid_vx);
        return;
    }
    f->have_update = true;
    f->last_update = now;
    if (locked) {                       /* 0 at once, no ramp: the model unlocks only on a command near 0 */
        f->v = f->w = f->v_out = f->w_out = 0;
        f->mode = "STOP";
        f->reason = "balance model locked (getting up)";
        pid_reset(&f->pid_wz);
        pid_reset(&f->pid_vx);
        return;
    }
    double age = now - f->observation_time;
    bool fresh = f->have_observation && age >= 0 && age <= MEASUREMENT_TIMEOUT;
    bool lost = fresh && f->observation_lost && f->identity;
    const char *stop = !f->have_observation ? "waiting for a target"
                       : !fresh ? "camera frame too old"
                       : f->observation_lost ? (f->identity ? "target lost" : "no target")
                       : NULL;
    if (!lost)
        f->lost_since = now;
    double v = 0, w = 0, v_pid = 0, w_pid = 0;
    if (stop) {
        f->mode = "STOP";
        f->reason = stop;
        if (!lost || now - f->lost_since > LOST_HOLD) {
            pid_reset(&f->pid_wz);
            pid_reset(&f->pid_vx);
        }
    } else {
        f->mode = "FOLLOW";
        f->reason = "tracking";
        w_pid = pid_output(&f->pid_wz, g->ex, g->dex);
        v_pid = pid_output(&f->pid_vx, g->ey, g->dey);
        w = clampd(w_pid, -lim->wz, lim->wz);
        v = clampd(v_pid, -lim->vx, lim->vx);
        if (g->cut && v > 0)            /* feet cut off: never forward, whatever the integral holds */
            v = 0;
        if (g->hold) {                  /* near enough: 0 */
            f->mode = "HOLD";
            f->reason = "within the dead zone";
            v = 0;
            pid_reset(&f->pid_vx);
        }
        if (f->v * v < 0)               /* changing direction: slow to 0 first */
            v = 0;
    }
    double accel = fabs(v) < fabs(f->v) ? lim->decel_vx : lim->accel_vx;
    f->v += clampd(v - f->v, -accel * dt, accel * dt);
    f->w += clampd(w - f->w, -lim->accel_wz * dt, lim->accel_wz * dt);
    if (!stop) {
        pid_integrate(&f->pid_wz, g->ex, dt, f->w, w_pid);
        if (!g->hold)
            pid_integrate(&f->pid_vx, g->ey, dt, f->v, v_pid);
    }
    f->v_out += f->opt.vx_alpha * (f->v - f->v_out);
    f->w_out += f->opt.wz_alpha * (f->w - f->w_out);
    if (f->v == 0 && fabs(f->v_out) < 0.01)     /* the model holds its position only at exactly 0 */
        f->v_out = 0;
}

static void follow_command(void *user, const policy_config_t *cfg, double now, const int16_t *fb,
                           const double *gyro, const double *gravity, double *cmd)
{
    follow_t *f = user;
    if (!f->started) {
        f->started = true;
        if (!cfg->commands)
            fputs("follow: WARNING: this balance model takes no velocity command; following does nothing\n", stderr);
        f->start = now;
    }

    /* camera height and tilt now, kept for the capture times of the frames */
    double gx = true_tilt(&f->tilt, now, forward_speed(fb, gyro[1]), gyro[1], gravity[0]);
    f->now_h = camera_height(fb, gx, gravity[1]);           /* the IMU's projected gravity is a unit vector */
    f->now_pitch = camera_pitch(gx);
    f->pose[f->pose_head].t = now;
    f->pose[f->pose_head].h = f->now_h;
    f->pose[f->pose_head].pitch = f->now_pitch;
    f->pose_head = (f->pose_head + 1) % POSE_HISTORY;
    if (f->pose_count < POSE_HISTORY)
        ++f->pose_count;
    if (keep_line)
        *keep_line = (float)floor_row(f->now_h, f->now_pitch, f->opt.keep_distance);

    report_t r;
    for (int i = 0; i < 16 && read(f->fd, &r, sizeof(r)) == (ssize_t)sizeof(r); ++i)
        if (r.magic == REPORT_MAGIC)
            handle_report(f, &r, now);
    if (f->have_report && !f->warned_timeout && now - f->report_local > 1) {
        f->warned_timeout = true;
        fputs("follow: WARNING: no camera report for 1 s\n", stderr);
    }

    if (now >= f->next_tick) {
        f->next_tick = f->next_tick && now - f->next_tick < FOLLOW_PERIOD ? f->next_tick + FOLLOW_PERIOD
                                                                          : now + FOLLOW_PERIOD;
        update(f, now, policy_cpu_locked());
        const goal_t *g = &f->goal;
        if (f->log)
            fprintf(f->log, "%.4f,%.4f,%d,%d,%d,%.1f,%.1f,%.2f,%.1f,%.2f,%.2f,%.3f,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                    "%.4f,%.4f\n",
                    now - f->start, f->have_observation ? now - f->observation_time : -1, f->identity, g->seen, g->cut,
                    g->foot_x, g->foot_y, g->line_y, g->ex, g->ey, g->cam_h * 1000, g->cam_pitch * 180 / M_PI,
                    f->mode, f->reason, f->pid_wz.ki * f->pid_wz.integral, f->pid_vx.ki * f->pid_vx.integral, f->v,
                    f->w, f->v_out, f->w_out, f->opt.dry ? 0 : f->v_out, f->opt.dry ? 0 : f->w_out);
    }
    cmd[CMD_VX] = f->opt.dry ? 0 : f->v_out;
    cmd[CMD_VY] = 0;
    cmd[CMD_WZ] = f->opt.dry ? 0 : f->w_out;

    if (now >= f->next_status) {
        f->next_status = now + 1;
        const goal_t *g = &f->goal;
        double line = floor_row(f->now_h, f->now_pitch, f->opt.keep_distance);
        if (!f->have_report)
            printf("follow: waiting for the camera | camera %.1f mm, pitch %+.2f deg -> %.2f m line y %.1f%s\n",
                   f->now_h * 1000, f->now_pitch * 180 / M_PI, f->opt.keep_distance, line,
                   f->opt.dry ? " (dry run)" : "");
        else if (!g->seen)
            printf("follow: track %d %s | camera %.1f mm, pitch %+.2f deg -> %.2f m line y %.1f | %s (%s) | "
                   "vx %+.3f wz %+.3f%s | camera %.1f fps, yolo %.0f ms, %d tracks\n", f->identity,
                   f->identity ? "LOST" : "none", f->now_h * 1000, f->now_pitch * 180 / M_PI,
                   f->opt.keep_distance, line, f->mode, f->reason, f->v_out, f->w_out,
                   f->opt.dry ? " (dry run: sending 0)" : "", f->last.fps, f->last.yolo_ms, f->last.tracks);
        else
            printf("follow: track %d seen | foot %.0f,%.0f | camera %.1f mm, pitch %+.2f deg -> %.2f m line y %.1f "
                   "| ex %+.0f ey %+.1f px%s | %s | vx %+.3f wz %+.3f%s | camera %.1f fps, yolo %.0f ms, %d tracks\n",
                   f->identity, g->foot_x, g->foot_y, g->cam_h * 1000, g->cam_pitch * 180 / M_PI,
                   f->opt.keep_distance, g->line_y, g->ex, g->ey, g->cut ? " (FEET CUT OFF)" : "", f->mode, f->v_out,
                   f->w_out,
                   f->opt.dry ? " (dry run: sending 0)" : "", f->last.fps, f->last.yolo_ms, f->last.tracks);
        if (f->log)
            fflush(f->log);
    }
}

/* =========================================================================================== */
/* options and main                                                                             */
/* =========================================================================================== */
static void usage(const char *program, const char *model)
{
    printf("Usage: %s [--model FOLDER] [follow options] [CPU runner options]\n"
           "  Balances with a CPU policy and follows the person the camera tracks with two PIDs (50 Hz):\n"
           "  wz from ex (the person's offset from the image centre), vx from ey (their feet against the line\n"
           "  where the floor at --keep-distance appears, from the camera height and tilt of the moment).\n"
           "  The gamepad keeps its stop button; its sticks are ignored. Ctrl+C stops.\n"
           "\n"
           "  --model FOLDER          main control (balance) policy folder; it must take velocity commands\n"
           "                          (default %s; --models lists them)\n"
           "  --max-speed M           top speed forward and backward in m/s, instead of FOLLOW_MAX_VX in\n"
           "                          config/limits.h (%g)\n"
           "  --keep-distance M       distance to keep from the person, 0.9..5 m (default %g; calibrated\n"
           "                          1.0..2.5 m)\n"
           "  --dead-zone M           do not drive while the person is within +- M of that distance, 0..0.5 m\n"
           "                          (default %g; 0 = off)\n", program, model, FOLLOW_MAX_VX, KEEP_DISTANCE, DEAD_ZONE);
    printf("  --wz-kp N, --wz-ki N, --wz-kd N\n"
           "                          turning PID on ex: rad/s per px, per px.s, per px/s, 0..1\n"
           "                          (default %g, %g, %g)\n"
           "  --vx-kp N, --vx-ki N, --vx-kd N\n"
           "                          distance PID on ey: m/s per px, per px.s, per px/s, 0..1\n"
           "                          (default %g, %g, %g). KD acts on the frame-to-frame change of the box,\n"
           "                          which jitters by a few px: keep it small\n", WZ_KP, WZ_KI, WZ_KD, VX_KP, VX_KI,
           VX_KD);
    printf("  --follow-vx-alpha A     low-pass the vx output every 20 ms: vx += A (vx_pid - vx); 0.01..1,\n"
           "                          1 = off (default %g); e.g. 0.3 = about 2.8 Hz cutoff\n"
           "  --follow-wz-alpha A     the same for wz, separately (default %g)\n", VX_ALPHA, WZ_ALPHA);
    printf("  --yolo-model FILE       576x352 raw6 person RKNN (default " YOLO_MODEL ")\n"
           "  --yolo-fps N            detector rate limit (default %d; the NPU does ~20 at 640x480)\n"
           "  --stream PORT           MJPEG preview with the boxes and the keep-distance line at\n"
           "                          http://<board-ip>:PORT/\n"
           "  --stream-fps N          preview and recording rate (default %d)\n"
           "  --record                record the camera image with the boxes and the line to camera_recordings/\n"
           "                          follow_<date>_<time>.mkv (VLC plays it; stops at 1000 MB)\n"
           "  --record-dir DIR        record into DIR instead (implies --record)\n"
           "  --follow-dry            compute and print the follow command but send vx = wz = 0\n"
           "  --follow-log FILE       CSV of every 50 Hz controller step\n"
           "  --camera-test           camera, YOLO, ByteTrack and the controller only: no motors, no IMU (the\n"
           "                          calibration pose is used); prints the command it would send. Ctrl+C stops\n"
           "\n"
           "CPU runner options follow.\n", FOLLOW_YOLO_FPS, PREVIEW_FPS);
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
    if (slash && strcmp(slash + 1, "build") == 0)
        *slash = 0;
    if (strlen(here) + strlen(path) + 2 > PATH_MAX) {
        snprintf(out, PATH_MAX, "%s", path);
        return;
    }
    strcpy(out, here);
    strcat(out, "/");
    strcat(out, path);
}

int follow_alg_main(int argc, char **argv, policy_cpu_kind_t kind, const char *model)
{
    follow_options_t o = {.yolo_model = YOLO_MODEL, .yolo_fps = FOLLOW_YOLO_FPS, .limits = FOLLOW_LIMITS,
                          .stream_fps = PREVIEW_FPS, .keep_distance = KEEP_DISTANCE, .dead_zone = DEAD_ZONE, .wz_pid = {WZ_KP, WZ_KI, WZ_KD},
                          .vx_pid = {VX_KP, VX_KI, VX_KD}, .vx_alpha = VX_ALPHA, .wz_alpha = WZ_ALPHA,
                          .width = IMAGE_WIDTH, .height = IMAGE_HEIGHT};
    const struct {
        const char *name;
        double *value;
    } gains[] = {{"--wz-kp", &o.wz_pid[0]}, {"--wz-ki", &o.wz_pid[1]}, {"--wz-kd", &o.wz_pid[2]},
                 {"--vx-kp", &o.vx_pid[0]}, {"--vx-ki", &o.vx_pid[1]}, {"--vx-kd", &o.vx_pid[2]}};
    char **runner = calloc((size_t)argc + 1, sizeof(*runner));
    if (!runner)
        return 1;
    int n_runner = 0;
    runner[n_runner++] = argv[0];
    bool camera = true, help = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i], *value;
        double v;
        size_t k = 0;
        while (k < sizeof(gains) / sizeof(*gains) && !follow_value(arg, gains[k].name, argc, argv, &i, &value))
            ++k;
        if (k < sizeof(gains) / sizeof(*gains)) {
            if (!number(gains[k].name, value, 0, 1, gains[k].value))
                return 2;
        } else if (follow_value(arg, "--follow-vx-alpha", argc, argv, &i, &value)) {
            if (!number("--follow-vx-alpha", value, 0.01, 1, &o.vx_alpha))
                return 2;
        } else if (follow_value(arg, "--follow-wz-alpha", argc, argv, &i, &value)) {
            if (!number("--follow-wz-alpha", value, 0.01, 1, &o.wz_alpha))
                return 2;
        } else if (follow_value(arg, "--max-speed", argc, argv, &i, &value)) {
            if (!number("--max-speed", value, 0.05, 10, &o.limits.vx))
                return 2;
        } else if (follow_value(arg, "--keep-distance", argc, argv, &i, &value)) {
            if (!number("--keep-distance", value, 0.9, 5, &o.keep_distance))
                return 2;
        } else if (follow_value(arg, "--dead-zone", argc, argv, &i, &value)) {
            if (!number("--dead-zone", value, 0, 0.5, &o.dead_zone))
                return 2;
        } else if (follow_value(arg, "--yolo-model", argc, argv, &i, &value)) {
            if (!(o.yolo_model = value))
                return fprintf(stderr, "--yolo-model needs a value\n"), 2;
        } else if (follow_value(arg, "--follow-log", argc, argv, &i, &value)) {
            if (!(o.log_path = value))
                return fprintf(stderr, "--follow-log needs a value\n"), 2;
        } else if (follow_value(arg, "--yolo-fps", argc, argv, &i, &value)) {
            if (!number("--yolo-fps", value, 1, 30, &o.yolo_fps))
                return 2;
        } else if (follow_value(arg, "--stream", argc, argv, &i, &value)) {
            if (!number("--stream", value, 1, 65535, &v))
                return 2;
            o.stream_port = (int)v;
        } else if (follow_value(arg, "--stream-fps", argc, argv, &i, &value)) {
            if (!number("--stream-fps", value, 0.5, 30, &o.stream_fps))
                return 2;
        } else if (follow_value(arg, "--record-dir", argc, argv, &i, &value)) {
            if (!(o.record_dir = value))
                return fprintf(stderr, "--record-dir needs a value\n"), 2;
        } else if (strcmp(arg, "--record") == 0) {
            if (!o.record_dir)
                o.record_dir = "camera_recordings";
        } else if (strcmp(arg, "--follow-dry") == 0) {
            o.dry = true;
        } else if (strcmp(arg, "--camera-test") == 0) {
            o.camera_test = true;
        } else {
            /* runner modes that do not drive the robot run without the camera */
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
        usage(argv[0], model);
    policy_cpu_require(kind);
    run_policy_set_default_model(model);
    run_policy_set_limits(&o.limits);
    if (!camera) {
        int code = run_policy_cpu_main(n_runner, runner);
        free(runner);
        return code;
    }

    static follow_t f;
    f.opt = o;
    f.fd = -1;
    f.pid_wz = (pid_ctl_t){o.wz_pid[0], o.wz_pid[1], o.wz_pid[2], o.limits.wz, 0};
    f.pid_vx = (pid_ctl_t){o.vx_pid[0], o.vx_pid[1], o.vx_pid[2], o.limits.vx, 0};
    f.mode = "STOP";
    f.reason = "waiting for a target";
    f.goal = NO_GOAL;
    char yolo[PATH_MAX];
    resolve(yolo, o.yolo_model);
    f.opt.yolo_model = yolo;
    static char record_dir[PATH_MAX];
    if (o.record_dir) {
        resolve(record_dir, o.record_dir);
        f.opt.record_dir = record_dir;
    }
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
        fputs("t,frame_age,target,seen,cut,foot_x,foot_y,line_y,ex,ey,cam_height_mm,cam_pitch_deg,mode,reason,"
              "wz_i,vx_i,v,w,vx_out,wz_out,cmd_vx,cmd_wz\n", f.log);
    }
    /* the calibration pose, for the startup line and --camera-test */
    static const int16_t calib_pose[ESP_FEEDBACK_COUNT] = CALIB_JOINTS;
    const double calib_gravity[3] = CALIB_GRAVITY;
    double h0 = camera_height(calib_pose, calib_gravity[0], calib_gravity[1]), p0 = camera_pitch(calib_gravity[0]);
    printf("follow PID at %.0f Hz: keep %.2f m (at the calibration pose: camera %.1f mm, pitch %+.2f deg -> line "
           "y %.1f of %d); wz = PID(ex) kp/ki/kd %g/%g/%g, vx = PID(ey) %g/%g/%g (per px); vx +-%g m/s, "
           "wz +-%g rad/s; ramps vx %g m/s^2 speeding up, %g slowing, wz %g rad/s^2%s\n", 1 / FOLLOW_PERIOD, o.keep_distance, h0 * 1000, p0 * 180 / M_PI,
           floor_row(h0, p0, o.keep_distance), IMAGE_HEIGHT, o.wz_pid[0], o.wz_pid[1], o.wz_pid[2],
           o.vx_pid[0], o.vx_pid[1], o.vx_pid[2],
           o.limits.vx, o.limits.wz, o.limits.accel_vx, o.limits.decel_vx, o.limits.accel_wz, o.dry ? ", DRY RUN (commands stay 0)" : "");
    for (int k = 0; k < 2; ++k) {
        double a = k ? o.wz_alpha : o.vx_alpha;
        if (a < 1)
            printf("follow: %s output low-pass alpha %.3g (cutoff %.2f Hz)\n", k ? "wz" : "vx", a,
                   -log(1 - a) / (2 * M_PI * FOLLOW_PERIOD));
        else
            printf("follow: %s output low-pass off\n", k ? "wz" : "vx");
    }

    /* the keep-distance line, shared with the camera process for drawing */
    void *shared = mmap(NULL, sizeof(float), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared != MAP_FAILED) {
        keep_line = shared;
        *keep_line = NAN;
    }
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
        const double gyro[3] = {0};
        double cmd[CMD_COUNT] = {0};
        static const policy_config_t model_cfg = {.commands = true};
        while (!camera_stop && waitpid(child, NULL, WNOHANG) == 0) {
            follow_command(&f, &model_cfg, mono(), calib_pose, gyro, calib_gravity, cmd);
            usleep(10000);
        }
        code = 0;
    } else {
        run_policy_set_command_hook(follow_command, &f);
        code = run_policy_cpu_main(n_runner, runner);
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
    free(runner);
    return code;
}
