/* YOLOv8n person raw6 detector for the RV1106 camera's I420 (camera_yolo.py) or NV12 frames. */
#include "camera_yolo.h"

#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIDTH 576
#define HEIGHT 352
#define STRIDES 3
#define HEADS (2 * STRIDES)
#define MAX_CELLS (WIDTH * HEIGHT / 64 + WIDTH * HEIGHT / 256 + WIDTH * HEIGHT / 1024)
#define CONFIDENCE .40f
#define NMS_THRESHOLD .45f
#define ERROR_SIZE CAMERA_YOLO_ERROR_SIZE

/* RKNN 1.6 ABI, also used by policy_rknn.c. This model uses the raw six-head layout. */
typedef uintptr_t context_t;
enum {
    QUERY_IO = 0, QUERY_INPUT = 1, QUERY_OUTPUT = 2,
    TYPE_INT8 = 2, TYPE_UINT8 = 3, FORMAT_NHWC = 1, FORMAT_UNDEFINED = 3,
    QNT_AFFINE = 2, SYNC_TO_NPU = 1, SYNC_FROM_NPU = 2, PRIORITY_LOW = 2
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
} attr_t;

typedef struct {
    void *address;
    uint64_t physical_address;
    int32_t fd, offset;
    uint32_t size, flags;
    void *private_data;
} memory_t;

_Static_assert(sizeof(attr_t) == 376 && offsetof(attr_t, scale) == 356, "RKNN tensor ABI");

typedef camera_yolo_box_t box_t;

typedef struct {
    memory_t *mem;
    size_t stride;
} head_t;

typedef struct {
    box_t box;
    size_t index;
} candidate_t;

typedef struct camera_yolo {
    void *library, *model;
    context_t ctx;
    bool initialized;
    memory_t *input;
    size_t input_stride;
    head_t output[HEADS];
    float scores[STRIDES][256], weights[STRIDES][256];
    int columns[WIDTH], rows[HEIGHT], frame_width, frame_height;
    candidate_t candidates[MAX_CELLS];
    int (*init)(context_t *, void *, uint32_t, uint32_t, void *);
    int (*query)(context_t, int, void *, uint32_t);
    memory_t *(*create_mem)(context_t, uint32_t);
    int (*set_io_mem)(context_t, memory_t *, attr_t *);
    int (*mem_sync)(context_t, memory_t *, int);
    int (*run)(context_t, void *);
    int (*destroy_mem)(context_t, memory_t *);
    int (*destroy)(context_t);
} detector_t;

static bool check(int result, const char *operation, char *error)
{
    if (result == 0)
        return true;
    snprintf(error, ERROR_SIZE, "%s failed (%d)", operation, result);
    return false;
}

void camera_yolo_close(detector_t *d)
{
    if (!d)
        return;
    if (d->initialized) {
        for (size_t i = 0; i < HEADS; ++i)
            if (d->output[i].mem)
                d->destroy_mem(d->ctx, d->output[i].mem);
        if (d->input)
            d->destroy_mem(d->ctx, d->input);
        d->destroy(d->ctx);
    }
    free(d->model);
    if (d->library)
        dlclose(d->library);
    free(d);
}

static bool load_runtime(detector_t *d, char *error)
{
    d->library = dlopen("/oem/usr/lib/librknnmrt.so", RTLD_NOW | RTLD_LOCAL);
    if (!d->library)
        d->library = dlopen("librknnmrt.so", RTLD_NOW | RTLD_LOCAL);
    if (!d->library) {
        snprintf(error, ERROR_SIZE, "load librknnmrt.so: %s", dlerror());
        return false;
    }
#define LOAD(name) do { \
        d->name = (__typeof__(d->name))dlsym(d->library, "rknn_" #name); \
        if (!d->name) { \
            snprintf(error, ERROR_SIZE, "missing rknn_" #name); \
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

static bool bind_tensor(detector_t *d, memory_t **mem, attr_t *attr, char *error)
{
    *mem = d->create_mem(d->ctx, attr->size_with_stride);
    if (!*mem || !(*mem)->address || (*mem)->size < attr->size_with_stride) {
        snprintf(error, ERROR_SIZE, "allocate RKNN tensor %u", attr->index);
        return false;
    }
    return check(d->set_io_mem(d->ctx, *mem, attr), "rknn_set_io_mem", error);
}

static bool setup_tensors(detector_t *d, char *error)
{
    uint32_t counts[2] = {0};
    attr_t input = {0};
    if (!check(d->query(d->ctx, QUERY_IO, counts, sizeof(counts)), "query YOLO tensor count", error) ||
        !check(d->query(d->ctx, QUERY_INPUT, &input, sizeof(input)), "query YOLO input", error))
        return false;
    size_t stride = input.w_stride ? input.w_stride : WIDTH;
    if (counts[0] != 1 || counts[1] != HEADS || input.format != FORMAT_NHWC || input.n_dims != 4 ||
        input.dims[0] != 1 || input.dims[1] != HEIGHT || input.dims[2] != WIDTH || input.dims[3] != 3 ||
        stride < WIDTH || stride > 65536 || input.size_with_stride < stride * HEIGHT * 3) {
        snprintf(error, ERROR_SIZE, "expected one 576x352 RGB input and six raw YOLO outputs");
        return false;
    }
    /* Match the model's original RGA/CPU detector: RGB UINT8, runtime input conversion. */
    input.type = TYPE_UINT8;
    input.pass_through = 0;
    if (!bind_tensor(d, &d->input, &input, error))
        return false;
    d->input_stride = stride;
    memset(d->input->address, 127, input.size_with_stride);

    for (unsigned i = 0; i < HEADS; ++i) {
        attr_t a = {.index = i};
        if (!check(d->query(d->ctx, QUERY_OUTPUT, &a, sizeof(a)), "query YOLO output", error))
            return false;
        unsigned step = 8u << (i / 2), cells = (WIDTH / step) * (HEIGHT / step);
        unsigned channels = i % 2 ? 64u : 1u;
        stride = a.w_stride ? a.w_stride : channels;
        if (a.n_dims != 3 || a.format != FORMAT_UNDEFINED || a.dims[0] != 1 || a.dims[1] != cells ||
            a.dims[2] != channels || a.n_elems != cells * channels || a.type != TYPE_INT8 ||
            a.quantization != QNT_AFFINE || !isfinite(a.scale) || a.scale <= 0 || a.zero < -128 || a.zero > 127 ||
            stride < channels || stride > 65536 || a.size_with_stride < cells * stride ||
            (a.h_stride && a.h_stride != cells)) {
            snprintf(error, ERROR_SIZE, "unexpected layout for YOLO head %u", i);
            return false;
        }
        head_t *head = &d->output[i];
        if (!bind_tensor(d, &head->mem, &a, error))
            return false;
        head->stride = stride;
        for (int q = 0; q < 256; ++q) {
            if (i % 2)
                d->weights[i / 2][q] = expf(-q * a.scale);
            else
                d->scores[i / 2][q] = 1.f / (1.f + expf(-(q - 128 - a.zero) * a.scale));
        }
    }
    return true;
}

detector_t *camera_yolo_open(const char *path, char *error)
{
    detector_t *d = calloc(1, sizeof(*d));
    if (!d) {
        snprintf(error, ERROR_SIZE, "allocate detector");
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    long length = file && fseek(file, 0, SEEK_END) == 0 ? ftell(file) : -1;
    if (length > 0 && length <= 64 * 1024 * 1024 && fseek(file, 0, SEEK_SET) == 0)
        d->model = malloc((size_t)length);
    bool loaded = d->model && fread(d->model, 1, (size_t)length, file) == (size_t)length;
    if (file)
        fclose(file);
    if (!loaded) {
        snprintf(error, ERROR_SIZE, "cannot read YOLO model %.225s", path);
    } else if (load_runtime(d, error) &&
               check(d->init(&d->ctx, d->model, (uint32_t)length, PRIORITY_LOW, NULL), "rknn_init YOLO", error)) {
        d->initialized = true;
        if (setup_tensors(d, error))
            return d;
    }
    camera_yolo_close(d);
    return NULL;
}

static uint8_t clip_channel(int n)
{
    return n < 0 ? 0 : n > 255 ? 255 : (uint8_t)n;
}

static void prepare(detector_t *d, const uint8_t *frame, int width, int height)
{
    if (width != d->frame_width || height != d->frame_height) {
        d->frame_width = width;
        d->frame_height = height;
        /* The source detector stretches the frame to the model's input size. */
        for (int x = 0; x < WIDTH; ++x)
            d->columns[x] = x * width / WIDTH;
        for (int y = 0; y < HEIGHT; ++y)
            d->rows[y] = y * height / HEIGHT;
    }
    const uint8_t *u = frame + (size_t)width * height;
    const uint8_t *v = u + (size_t)width * height / 4;
    uint8_t *rgb = d->input->address;
    for (int y = 0; y < HEIGHT; ++y) {
        const uint8_t *luma = frame + (size_t)d->rows[y] * width;
        size_t chroma_row = (size_t)(d->rows[y] / 2) * (width / 2);
        uint8_t *row = rgb + (size_t)y * d->input_stride * 3;
        for (int x = 0; x < WIDTH; ++x) {
            int sx = d->columns[x];
            size_t i = chroma_row + sx / 2;
            int blue = u[i] - 128, red = v[i] - 128, gray = 298 * (luma[sx] - 16);
            row[3 * x] = clip_channel((gray + 409 * red + 128) >> 8);
            row[3 * x + 1] = clip_channel((gray - 100 * blue - 208 * red + 128) >> 8);
            row[3 * x + 2] = clip_channel((gray + 516 * blue + 128) >> 8);
        }
    }
}

static float distance(const int8_t *bins, const float *weights)
{
    int max = bins[0];
    for (int i = 1; i < 16; ++i)
        if (bins[i] > max)
            max = bins[i];
    float sum = 0, weighted = 0;
    for (int i = 0; i < 16; ++i) {
        float w = weights[max - bins[i]];
        sum += w;
        weighted += i * w;
    }
    return weighted / sum;
}

static int descending(const void *a, const void *b)
{
    const candidate_t *x = a, *y = b;
    float p = x->box.confidence, q = y->box.confidence;
    return p != q ? (q > p) - (q < p) : (x->index > y->index) - (x->index < y->index);
}

static float iou(const box_t *a, const box_t *b)
{
    float intersection = fmaxf(0, fminf(a->right, b->right) - fmaxf(a->left, b->left)) *
                         fmaxf(0, fminf(a->bottom, b->bottom) - fmaxf(a->top, b->top));
    float total = (a->right - a->left) * (a->bottom - a->top) +
                  (b->right - b->left) * (b->bottom - b->top) - intersection;
    return intersection / total;
}

static void prepare_nv12(detector_t *d, const uint8_t *y_plane, const uint8_t *uv_plane, int width, int height,
                         int stride)
{
    if (width != d->frame_width || height != d->frame_height) {
        d->frame_width = width;
        d->frame_height = height;
        for (int x = 0; x < WIDTH; ++x)
            d->columns[x] = x * width / WIDTH;
        for (int y = 0; y < HEIGHT; ++y)
            d->rows[y] = y * height / HEIGHT;
    }
    uint8_t *rgb = d->input->address;
    for (int y = 0; y < HEIGHT; ++y) {
        const uint8_t *luma = y_plane + (size_t)d->rows[y] * stride;
        const uint8_t *chroma = uv_plane + (size_t)(d->rows[y] / 2) * stride;
        uint8_t *row = rgb + (size_t)y * d->input_stride * 3;
        for (int x = 0; x < WIDTH; ++x) {
            int sx = d->columns[x];
            const uint8_t *c = chroma + (sx & ~1);
            int blue = c[0] - 128, red = c[1] - 128, gray = 298 * (luma[sx] - 16);
            row[3 * x] = clip_channel((gray + 409 * red + 128) >> 8);
            row[3 * x + 1] = clip_channel((gray - 100 * blue - 208 * red + 128) >> 8);
            row[3 * x + 2] = clip_channel((gray + 516 * blue + 128) >> 8);
        }
    }
}

static size_t decode(detector_t *d, float threshold, box_t *out, size_t capacity)
{
    size_t n = 0;
    for (int i = 0; i < STRIDES; ++i) {
        int step = 8 << i, gw = WIDTH / step, gh = HEIGHT / step;
        const head_t *cls = &d->output[2 * i], *box = &d->output[2 * i + 1];
        const int8_t *logits = cls->mem->address, *bins = box->mem->address;
        for (int cell = 0; cell < gw * gh; ++cell) {
            float score = d->scores[i][logits[(size_t)cell * cls->stride] + 128];
            if (score < threshold)
                continue;
            const int8_t *b = bins + (size_t)cell * box->stride;
            float x = cell % gw + .5f, y = cell / gw + .5f;
            const float *w = d->weights[i];
            d->candidates[n] = (candidate_t){.box = {(x - distance(b, w)) * step, (y - distance(b + 16, w)) * step,
                                                      (x + distance(b + 32, w)) * step, (y + distance(b + 48, w)) * step,
                                                      score}, .index = n};
            ++n;
        }
    }
    qsort(d->candidates, n, sizeof(*d->candidates), descending);
    size_t kept = 0;
    for (size_t i = 0; i < n && kept < capacity; ++i) {
        box_t b = d->candidates[i].box;
        size_t j = 0;
        while (j < kept && iou(&b, &out[j]) <= NMS_THRESHOLD)
            ++j;
        if (j == kept)
            out[kept++] = b;
    }
    for (size_t i = 0; i < kept; ++i) {
        out[i].left = fmaxf(0, fminf(1, out[i].left / WIDTH));
        out[i].right = fmaxf(0, fminf(1, out[i].right / WIDTH));
        out[i].top = fmaxf(0, fminf(1, out[i].top / HEIGHT));
        out[i].bottom = fmaxf(0, fminf(1, out[i].bottom / HEIGHT));
    }
    return kept;
}

static int infer(detector_t *d, float threshold, box_t *boxes, size_t capacity, char *error)
{
    if (!check(d->mem_sync(d->ctx, d->input, SYNC_TO_NPU), "sync YOLO input", error) ||
        !check(d->run(d->ctx, NULL), "rknn_run YOLO", error))
        return -1;
    for (size_t i = 0; i < HEADS; ++i)
        if (!check(d->mem_sync(d->ctx, d->output[i].mem, SYNC_FROM_NPU), "sync YOLO output", error))
            return -1;
    return (int)decode(d, threshold, boxes, capacity);
}

int camera_yolo_detect(detector_t *d, const uint8_t *frame, size_t length, int width, int height,
                       box_t *boxes, size_t capacity, char *error)
{
    if (!d || !frame || !boxes || width < 2 || height < 2 || width > 2304 || height > 1296 ||
        width % 2 || height % 2 || length != (size_t)width * height * 3 / 2) {
        snprintf(error, ERROR_SIZE, "invalid I420 camera frame");
        return -1;
    }
    prepare(d, frame, width, height);
    return infer(d, CONFIDENCE, boxes, capacity, error);
}

int camera_yolo_detect_nv12(detector_t *d, const uint8_t *y, const uint8_t *uv, int width, int height,
                            int stride, float threshold, box_t *boxes, size_t capacity, char *error)
{
    if (!d || !y || !uv || !boxes || width < 2 || height < 2 || width > 2304 || height > 1296 ||
        width % 2 || height % 2 || stride < width || !(threshold > 0 && threshold < 1)) {
        snprintf(error, ERROR_SIZE, "invalid NV12 camera frame");
        return -1;
    }
    prepare_nv12(d, y, uv, width, height, stride);
    return infer(d, threshold, boxes, capacity, error);
}

static void border(uint8_t *p, int stride, int x0, int y0, int x1, int y1, int thickness, uint8_t c)
{
    int span = x1 - x0;
    if (span <= 2 * thickness || y1 - y0 <= 2 * thickness)
        return;
    for (int y = y0; y < y1; ++y) {
        uint8_t *row = p + (size_t)y * stride + x0;
        if (y - y0 < thickness || y1 - y <= thickness) {
            memset(row, c, (size_t)span);
        } else {
            memset(row, c, (size_t)thickness);
            memset(row + span - thickness, c, (size_t)thickness);
        }
    }
}

void camera_yolo_draw(uint8_t *frame, int width, int height, const box_t *boxes, size_t count)
{
    uint8_t *u = frame + (size_t)width * height;
    uint8_t *v = u + (size_t)width * height / 4;
    for (size_t i = 0; i < count; ++i) {
        const box_t *b = boxes + i;
        int x0 = (int)(b->left * width) & ~1, x1 = (int)(b->right * width) & ~1;
        int y0 = (int)(b->top * height) & ~1, y1 = (int)(b->bottom * height) & ~1;
        border(frame, width, x0, y0, x1, y1, 2, 185);
        border(u, width / 2, x0 / 2, y0 / 2, x1 / 2, y1 / 2, 1, 45);
        border(v, width / 2, x0 / 2, y0 / 2, x1 / 2, y1 / 2, 1, 50);
    }
}
