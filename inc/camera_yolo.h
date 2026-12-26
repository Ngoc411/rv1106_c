/* YOLOv8n person raw6 detector (576x352 INT8 RKNN, RV1106 NPU), see src/camera_yolo.c. */
#ifndef CAMERA_YOLO_H
#define CAMERA_YOLO_H

#include <stddef.h>
#include <stdint.h>

#define CAMERA_YOLO_ERROR_SIZE 256

/* Box edges as fractions of the frame width/height, clamped to [0, 1]. */
typedef struct {
    float left, top, right, bottom, confidence;
} camera_yolo_box_t;

typedef struct camera_yolo camera_yolo_t;

camera_yolo_t *camera_yolo_open(const char *path, char *error);
void camera_yolo_close(camera_yolo_t *d);
/* I420 frame, score threshold 0.40 (the camera_yolo.py preview). Returns the box count or -1. */
int camera_yolo_detect(camera_yolo_t *d, const uint8_t *frame, size_t length, int width, int height,
                       camera_yolo_box_t *boxes, size_t capacity, char *error);
/* NV12 frame (Y rows of `stride` bytes, then interleaved UV rows), boxes scoring at least `threshold`. */
int camera_yolo_detect_nv12(camera_yolo_t *d, const uint8_t *y, const uint8_t *uv, int width, int height,
                            int stride, float threshold, camera_yolo_box_t *boxes, size_t capacity, char *error);
void camera_yolo_draw(uint8_t *frame, int width, int height, const camera_yolo_box_t *boxes, size_t count);

#endif
