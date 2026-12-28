/*
 * camera_stream: stream the camera to a browser (no model, no algorithm, no motors), optionally with YOLO.
 *
 *   V4L2 /dev/video11 (rkisp_mainpath) NV12, default 640x480, + librkaiq 3A (auto exposure, white balance)
 *   [--yolo] -> YOLOv8n person on the NPU on every newest frame (no rate limit: as fast as it can)
 *            -> ByteTrack (no ReID) -> one followed person (nearest the image centre, kept while tracked),
 *               green box; after --calib-after s (default 5) its box's bottom line is printed every second,
 *               with --distance (the real distance, printed only) for calibrating image row vs distance
 *   -> MJPEG at http://<board-ip>:PORT/ (ffmpeg encodes only while someone watches)
 *   -> optional recording of the same frames to camera_recordings/camera_<date>_<time>.mkv (--record)
 * One thread runs camera, YOLO and tracking; the stream has its own threads (as run_policy_mlp_follow).
 */
#define _GNU_SOURCE
#include "camera_yolo.h"
#include "config/camera.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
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

#define YOLO_NOMINAL_FPS 20.0           /* ByteTrack frame unit (its motion model uses the real frame times) */

static double mono(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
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
/* camera (V4L2 + rkaiq) and MJPEG stream / recording                                          */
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
        printf("[camera] the ISP gives %dx%d instead of %dx%d\n", c->width, c->height, width,
               height);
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
                            "<!DOCTYPE html><html><head><title>camera</title></head>"
                            "<body style=\"margin:0;background:#111;color:#ccc;font:14px sans-serif\">"
                            "<img src=\"/stream.mjpg\" style=\"width:100%;max-width:1152px;display:block\">"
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
        printf("[camera] recording %.3g fps to %s\n", fps, record_path);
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

/* the frame as I420 to the encoder (with the tracks drawn when YOLO runs), when someone watches or records and
 * the rate allows; never waits */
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
    if (T)
        draw_tracks(stream.frame, w, h, T, target);
    pthread_mutex_lock(&stream.lock);
    stream.pending = true;
    pthread_cond_signal(&stream.frame_cond);
    pthread_mutex_unlock(&stream.lock);
}

/* =========================================================================================== */
/* distance calibration: the followed person's box bottom, printed once it has been followed long enough      */
/* =========================================================================================== */
typedef struct {
    int64_t target;
    double since;                       /* s: when this track became the followed one */
    double next_print;
    /* frames with the target seen since the last print */
    int n, at_edge;                     /* at_edge: frames with the bottom at the image bottom (feet cut off) */
    double sum_bottom, min_bottom, max_bottom, sum_cx, sum_height, sum_width;
} calib_t;

static void calib_frame(calib_t *k, int64_t target, const track_t *t, bool seen, double now, double settle,
                        double distance, int width, int height)
{
    if (target != k->target) {
        *k = (calib_t){.target = target, .since = now, .next_print = now + 1};
        if (target)
            printf("[calib] following track %lld: bottom line printed after %.3g s\n", (long long)target, settle);
        return;
    }
    if (!target)
        return;
    if (seen) {
        double bottom = t->det.y2;
        if (!k->n || bottom < k->min_bottom)
            k->min_bottom = bottom;
        if (!k->n || bottom > k->max_bottom)
            k->max_bottom = bottom;
        k->sum_bottom += bottom;
        k->sum_cx += (t->det.x1 + t->det.x2) / 2;
        k->sum_height += t->det.y2 - t->det.y1;
        k->sum_width += t->det.x2 - t->det.x1;
        k->at_edge += bottom >= height - 2;
        ++k->n;
    }
    if (now < k->next_print)
        return;
    k->next_print = now + 1;
    double followed = now - k->since;
    char label[32] = "";
    if (distance > 0)
        snprintf(label, sizeof(label), "distance %.2f m | ", distance);
    if (followed < settle) {
        printf("[calib] %strack %lld followed %.1f s (printing after %.3g s)\n", label, (long long)target, followed,
               settle);
    } else if (!k->n) {
        printf("[calib] %strack %lld followed %.1f s | NOT SEEN in the last second\n", label, (long long)target,
               followed);
    } else {
        double bottom = k->sum_bottom / k->n;
        printf("[calib] %strack %lld followed %.1f s | bottom line y %.1f px (%.3f of %d) | last 1 s: min %.1f "
               "max %.1f, %d frames | centre x %.1f | box %.0fx%.0f px | image %dx%d\n",
               label, (long long)target, followed, bottom, bottom / height, height, k->min_bottom, k->max_bottom,
               k->n, k->sum_cx / k->n, k->sum_width / k->n, k->sum_height / k->n, width, height);
        if (k->at_edge)
            printf("[calib]   WARNING: the box touches the image bottom in %d of %d frames: the feet are cut off, "
                   "this is not where they are (step back)\n", k->at_edge, k->n);
    }
    fflush(stdout);
    k->n = k->at_edge = 0;
    k->sum_bottom = k->sum_cx = k->sum_height = k->sum_width = 0;
}

/* =========================================================================================== */
/* options and main                                                                             */
/* =========================================================================================== */
static void usage(const char *program)
{
    printf("Usage: %s [options]\n"
           "  Streams the camera to a browser. No model, no algorithm, no motors. Ctrl+C stops.\n"
           "  With --yolo it also finds people (YOLO on the NPU, as fast as it can), follows one (ByteTrack,\n"
           "  the one nearest the image centre, green box; others red) and, once that person has been followed\n"
           "  for --calib-after seconds, prints the bottom line of their box every second: stand at a known\n"
           "  distance (--distance, printed only) and read where your feet are in the image.\n"
           "\n"
           "  --stream PORT           port of http://<board-ip>:PORT/ (default 8091)\n"
           "  --stream-fps N          stream and recording rate, 0.5..30 (default 15)\n"
           "  --camera-size WxH       capture size, even, up to 2304x1296 (default 640x480)\n"
           "  --record                also record to camera_recordings/camera_<date>_<time>.mkv\n"
           "                          (VLC plays it; stops at 1000 MB)\n"
           "  --record-dir DIR        record into DIR instead (implies --record)\n"
           "  --no-stream             record only, no web server (needs --record)\n"
           "  --yolo                  run YOLO + ByteTrack and print the followed person's bottom line\n"
           "  --yolo-model FILE       576x352 raw6 person RKNN (default models/yolov8n_person_576x352_raw6_rv1106_int8.rknn)\n"
           "  --distance M            the person's real distance in metres: printed with the bottom line only,\n"
           "                          nothing is computed from it (implies --yolo)\n"
           "  --calib-after S         follow this long before printing (default 5)\n", program);
}

static bool option_value(const char *arg, const char *name, int argc, char **argv, int *i, const char **value)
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
    int port = 8091, width = 640, height = 480;
    double fps = 15, distance = 0, settle = 5, v;
    bool use_yolo = false;
    const char *record_dir = NULL, *yolo_model = YOLO_MODEL, *value;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (option_value(arg, "--stream-fps", argc, argv, &i, &value)) {
            if (!number("--stream-fps", value, 0.5, 30, &fps))
                return 2;
        } else if (option_value(arg, "--stream", argc, argv, &i, &value)) {
            if (!number("--stream", value, 1, 65535, &v))
                return 2;
            port = (int)v;
        } else if (option_value(arg, "--camera-size", argc, argv, &i, &value)) {
            char *end = NULL;
            long w = value ? strtol(value, &end, 10) : 0, h = 0;
            if (end && (*end == 'x' || *end == 'X'))
                h = strtol(end + 1, &end, 10);
            if (!end || *end || w < 64 || w > 2304 || h < 64 || h > 1296 || w % 2 || h % 2)
                return fprintf(stderr, "--camera-size must be WIDTHxHEIGHT, even, up to 2304x1296\n"), 2;
            width = (int)w;
            height = (int)h;
        } else if (option_value(arg, "--record-dir", argc, argv, &i, &value)) {
            if (!(record_dir = value))
                return fprintf(stderr, "--record-dir needs a value\n"), 2;
        } else if (strcmp(arg, "--record") == 0) {
            if (!record_dir)
                record_dir = "camera_recordings";
        } else if (strcmp(arg, "--no-stream") == 0) {
            port = 0;
        } else if (strcmp(arg, "--yolo") == 0) {
            use_yolo = true;
        } else if (option_value(arg, "--yolo-model", argc, argv, &i, &value)) {
            if (!(yolo_model = value))
                return fprintf(stderr, "--yolo-model needs a value\n"), 2;
        } else if (option_value(arg, "--distance", argc, argv, &i, &value)) {
            if (!number("--distance", value, 0.01, 100, &distance))
                return 2;
            use_yolo = true;
        } else if (option_value(arg, "--calib-after", argc, argv, &i, &value)) {
            if (!number("--calib-after", value, 0, 600, &settle))
                return 2;
        } else {
            fprintf(stderr, "unknown option %s (--help lists them)\n", arg);
            return 2;
        }
    }
    if (!port && !record_dir)
        return fprintf(stderr, "--no-stream needs --record\n"), 2;
    char yolo_path[PATH_MAX];
    resolve(yolo_path, yolo_model);
    if (use_yolo && access(yolo_path, R_OK) != 0) {
        fprintf(stderr, "YOLO model %s: %s\n", yolo_path, strerror(errno));
        return 1;
    }

    struct sigaction action = {.sa_handler = camera_signal};
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, NULL);
    sigaction(SIGTERM, &action, NULL);
    signal(SIGPIPE, SIG_IGN);

    camera_t cam = {.fd = -1};
    aiq_t aiq = {0};
    camera_yolo_t *yolo = NULL;
    char error[CAMERA_YOLO_ERROR_SIZE] = "";
    int result = 1;
    if (camera_open(&cam, width, height) != 0)
        goto done;
    char path[PATH_MAX];
    if (record_dir) {
        time_t now = time(NULL);
        char name[64];
        strftime(name, sizeof(name), "camera_%Y%m%d_%H%M%S.mkv", localtime(&now));
        if ((mkdir(record_dir, 0755) != 0 && errno != EEXIST) ||
            snprintf(path, sizeof(path), "%s/%s", record_dir, name) >= (int)sizeof(path)) {
            fprintf(stderr, "[camera] recording folder %s: %s\n", record_dir, strerror(errno));
            goto done;
        }
    }
    if (stream_open(port, fps, cam.width, cam.height, record_dir ? path : NULL) != 0)
        goto done;
    if (aiq_start(&aiq) != 0 || camera_start(&cam) != 0)
        goto done;
    if (use_yolo && !(yolo = camera_yolo_open(yolo_path, error))) {
        fprintf(stderr, "[camera] YOLO: %s\n", error);
        goto done;
    }
    printf("[camera] %dx%d NV12 from %s, stream/record at up to %.3g fps%s; Ctrl+C stops\n", cam.width, cam.height,
           VIDEO_DEVICE, fps, yolo ? ", YOLO on every newest frame (as fast as it can) + ByteTrack" : "");
    if (yolo && distance > 0)
        printf("[calib] distance %.2f m (printed only)\n", distance);
    fflush(stdout);

    static tracker_t tracker;
    tracker = (tracker_t){.nominal_fps = YOLO_NOMINAL_FPS};
    calib_t calib = {0};
    int64_t target = 0;
    camera_yolo_box_t boxes[MAX_DETECTIONS];
    tbox_t dets[MAX_DETECTIONS];
    result = 0;
    unsigned quiet = 0, frames = 0, detections = 0;
    double fps_start = mono(), yolo_sum = 0;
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
        if (yolo) {
            double start = mono();
            int n = camera_yolo_detect_nv12(yolo, nv12, nv12 + (size_t)cam.stride * cam.height, cam.width,
                                            cam.height, cam.stride, TRACK_LOW, boxes, MAX_DETECTIONS, error);
            if (n < 0) {
                fprintf(stderr, "[camera] YOLO: %s\n", error);
                camera_queue(&cam, index);
                result = 1;
                break;
            }
            yolo_sum += mono() - start;
            ++detections;
            for (int i = 0; i < n; ++i)
                dets[i] = (tbox_t){boxes[i].left * cam.width, boxes[i].top * cam.height,
                                   boxes[i].right * cam.width, boxes[i].bottom * cam.height, boxes[i].confidence};
            n = drop_contained(dets, n);
            tracker_update(&tracker, dets, n, capture * 1000);

            /* the followed person: keep the track while ByteTrack keeps it, else the confirmed track nearest the
             * image centre */
            const track_t *followed = NULL;
            for (int i = 0; i < MAX_TRACKS; ++i)
                if (target && tracker.t[i].used && tracker.t[i].id == target)
                    followed = tracker.t + i;
            if (target && !followed) {
                printf("[calib] track %lld dropped\n", (long long)target);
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
                if (followed)
                    target = followed->id;
            }
            bool seen = followed && followed->state == TRACKED && followed->last_step == tracker.step;
            calib_frame(&calib, target, followed, seen, mono(), settle, distance, cam.width, cam.height);
        }
        double now = mono();
        stream_offer(&cam, nv12, now, yolo ? &tracker : NULL, target);
        camera_queue(&cam, index);
        ++frames;
        if (now - fps_start >= 10) {
            pthread_mutex_lock(&stream.lock);
            int clients = stream.clients;
            pthread_mutex_unlock(&stream.lock);
            printf("[camera] %.1f fps processed", frames / (now - fps_start));
            if (yolo)
                printf(", YOLO %.0f ms", detections ? yolo_sum / detections * 1000 : 0.0);
            printf(", %d viewer%s%s\n", clients, clients == 1 ? "" : "s", stream.recording ? ", recording" : "");
            fflush(stdout);
            frames = detections = 0;
            yolo_sum = 0;
            fps_start = now;
        }
    }
done:
    stream_close();
    camera_yolo_close(yolo);
    camera_close(&cam);                 /* stream off before the 3A stops, as rkisp_demo does */
    aiq_stop(&aiq);
    puts(result ? "[camera] stopped with an error" : "[camera] stopped");
    return result;
}
