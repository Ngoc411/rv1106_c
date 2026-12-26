/* Camera, person detector and tracker settings of the follow programs and camera_stream. */
#ifndef CONFIG_CAMERA_H
#define CONFIG_CAMERA_H

#define VIDEO_DEVICE "/dev/video11"     /* rkisp_mainpath */
#define IQ_DIR "/etc/iqfiles"
#define AIQ_LIBRARY "/oem/usr/lib/librkaiq.so"
#define CAMERA_BUFFERS 4
#define CAMERA_NICE 10                  /* the camera process runs below the balance loop */
#define RECORD_MAX_BYTES "1000000000"   /* ffmpeg -fs: a recording stops at 1000 MB */
#define PREVIEW_FPS 5                   /* --stream-fps */
#define YOLO_MODEL "models/yolov8n_person_576x352_raw6_rv1106_int8.rknn"

/* ---------------- PID following: the calibrated image and camera ----------------
 * Camera model (pinhole) fitted 2026-12-25 to the measured bottom lines at 640x480, 2 body tilts:
 *   gravity x +0.068 (lean  3.9 deg, camera 218.6 mm): 1.0 / 1.5 / 2.0 / 2.5 m -> y 419.1 / 381.3 / 358.0 / 348.3
 *   gravity x +0.225 (lean 13.0 deg, camera 200.1 mm):                          -> y 301.3 / 265.7 / 248.1 / 230.5
 * (joints about -7600/7600/1590/-1605; camera heights by the leg kinematics: fit again when the leg numbers or the
 * wheel in robot.h change). RMS error 2.0 px, at most 3.9.
 * The floor row of the measured distance D:
 *     y = CAM_CY + CAM_FY tan(atan(h / d) - th),  d = D + CAM_D_OFFSET
 * h = camera height (m), th = camera pitch = CAM_MOUNT_DEG + asin(gravity x) (+ = looking down).
 * CAM_D_OFFSET makes the row spread over distance and the row shift with tilt agree: the measured distances
 * behave as if taken from about 14 cm in front of the camera. */
#define IMAGE_WIDTH 640
#define IMAGE_HEIGHT 480
#define CAM_FY 668.63                   /* px */
#define CAM_CY 240.0                    /* px */
#define CAM_MOUNT_DEG (-8.1893)         /* camera pitch relative to the body */
#define CAM_D_OFFSET 0.1414             /* m, added to the measured distance */
/* the pose of the first fit, for the startup line and --camera-test: joint counts and projected gravity */
#define CALIB_JOINTS {-7609, 7602, 1580, -1597}
#define CALIB_GRAVITY {0.068, 0.015, -0.998}

/* ---------------- run_policy_mlp_follow: the image its network was trained on ---------------- */
#define FOLLOW_NET_IMAGE_WIDTH 576
#define FOLLOW_NET_IMAGE_HEIGHT 324
#define FOLLOW_NET_FOV_Y_DEG 44         /* --camera-fov-y */
#define FOLLOW_NET_CAM_PITCH_DEG (-8)   /* --camera-pitch */
#define FOLLOW_NET_CAM_HEIGHT 0.248     /* m, --camera-height */

/* ---------------- ByteTrack (handoff config/pipeline.json) ---------------- */
#define TRACK_LOW 0.20f                 /* lowest detection score used (second association) */
#define TRACK_HIGH 0.40f                /* first association and confirmation */
#define TRACK_NEW 0.45f                 /* a new track needs this score */
#define TRACK_MATCH 0.80f               /* IoU cost limits: 1 - IoU */
#define TRACK_SECOND_MATCH 0.50f
#define TRACK_UNCONFIRMED_MATCH 0.70f
#define TRACK_LOST_MS 8000.0
#define MAX_TRACKS 48
#define MAX_DETECTIONS 48

#endif
