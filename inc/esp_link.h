/*
 * Link from the RV1106 to the ESP32 over UART2 (see uart.h), per "ESP - RV"
 * (HCR1 command table). C port of ESP_link.py.
 *
 * Frame (both directions):
 *     AA 55 | ID | L | DATA (L bytes) | CS,   CS = ~(ID + L + all DATA bytes) & 0xFF
 *     int16 little-endian, total length L + 5
 *
 *     ID    name          RV -> ESP32                     ESP32 -> RV
 *     0x01  ping          L=0                             L=1: STATUS_FLAGS (uint8)
 *     0x02  torque        L=1: 0 off, 1 on (uint8)        -
 *     0x03  get_feedback  L=0                             L=20: 10 int16, see ESP_FEEDBACK_NAMES
 *     0x04  send_action   L=12: 6 int16, see ESP_ACTION_NAMES -
 *     0x05  fold_down     L=2: int16 angle (whole deg of the output shaft; right hip +angle, left -angle)
 *     0x06  get_gains     L=0                             L=24: 12 uint16, kp kd per joint (ESP_GAIN_NAMES)
 *     0x07  set_gains     L=5: joint (uint8 0..5), kp, kd (uint16)   -
 *     0x0A  ping_id       L=2: bus (1 UART1 right, 2 UART2 left), id (0..253)   L=4: bus, id, result, status
 *                         (one motor id, read only; result 0 no reply, 1 ok, 2 bad reply, 3 bus error;
 *                         needs firmware with PING_ID)
 *     0x0B  lock_eeprom   L=0                             L=1: bit i = joint i (ESP_ACTION_NAMES order) locked
 *     0x0C  unlock_eeprom L=0                             L=1: bit i = joint i unlocked
 *                         (write 1 / 0 to each motor's EEPROM lock register 0x2F, then read it back; locked,
 *                         a motor refuses writes to 0x00..0x17: id, baud, reply level...; 0x2F is RAM, so a
 *                         motor power-up unlocks it. The runners lock at every start, after torque on)
 *
 *     STATUS_FLAGS bit = 1: 0 ESP32 ok, 1 torque on, 2-7 motor ok (ESP_MOTOR_NAMES order, by UART:
 *     UART1 = right, UART2 = left). get_feedback / send_action are ordered by joint, left first.
 *     int16 values are raw (scaled integers); their units are set by the ESP32 firmware.
 *
 * Timing (ESP32 firmware with bus_poll): the ESP32 keeps reading the six motors by itself,
 * both motor buses in parallel, and answers get_feedback at once from its latest readings
 * (each at most ~3 ms old). A get_feedback round trip is then only the UART time
 * (5 + 25 bytes at 921600 baud = 0.33 ms) plus Linux latency, under 1 ms.
 * send_action returns at once; the ESP32 sends it to the motors in the background.
 *
 * As a library:
 *     esp_link_t esp;
 *     esp_init(&esp, UART_DEFAULT_DEVICE, UART_DEFAULT_BAUDRATE, false);
 *     if (esp_open(&esp) != ESP_OK) { puts(esp_last_error(&esp)); return 1; }
 *
 *     uint8_t flags;
 *     int16_t fb[ESP_FEEDBACK_COUNT];
 *     int16_t action[ESP_ACTION_COUNT] = {0};
 *     if (esp_ping(&esp, &flags, ESP_TIMEOUT_DEFAULT) == ESP_OK) ...
 *     esp_torque(&esp, true);
 *     if (esp_get_feedback(&esp, fb, ESP_TIMEOUT_DEFAULT) == ESP_OK)
 *         printf("%.3f ms\n", esp_last_delay_ms(&esp));
 *     esp_send_action(&esp, action);
 *     esp_close(&esp);
 *
 * Return codes: every command returns ESP_OK (0) or a negative esp_result_t;
 * esp_last_error() then gives the message. ESP_ERR_NO_REPLY is the Python
 * version's None, ESP_ERR_ARG its ValueError / RuntimeError.
 *
 * Timeouts are in milliseconds; ESP_TIMEOUT_DEFAULT picks the command's default
 * (ESP_*_TIMEOUT_MS below).
 *
 * The CLI is in esp_link_main.c.
 */
#ifndef ESP_LINK_H
#define ESP_LINK_H

#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>

#include "uart.h"

/* ============================== config ============================== */

#define ESP_PING_TIMEOUT_MS      500   /* how long ping waits for the reply */
#define ESP_PING_ID_TIMEOUT_MS   100   /* how long ping_id waits; the ESP32 itself waits 20 ms for the motor */
#define ESP_EEPROM_LOCK_TIMEOUT_MS 1000 /* lock_eeprom / unlock_eeprom (the ESP32 needs ~130-250 ms) */
#define ESP_GAINS_TIMEOUT_MS     1000  /* how long get_gains waits for the reply */
#define ESP_FEEDBACK_TIMEOUT_MS  8     /* how long get_feedback waits for the reply: the bus_poll
                                          firmware answers in ~1 ms; below the 10 ms policy period,
                                          so a lost reply never makes a cycle overrun. Older firmware
                                          needs 20. */

/* Compile-time switches; override with -D, e.g. make CPPFLAGS+=-DESP_CHECK_FRAMES=1 */
#ifndef ESP_LOW_LATENCY
#define ESP_LOW_LATENCY 1   /* ask the Linux serial driver to pass received bytes on at once
                               (ASYNC_LOW_LATENCY); best effort, ignored where not supported */
#endif
#ifndef ESP_CHECK_FRAMES
#define ESP_CHECK_FRAMES 0  /* 1: only accept replies with the right header / ID / length /
                               checksum. 0: no checks, use the bytes after AA 55 | ID | L */
#endif
#ifndef ESP_SWAP_HIP_KNEE
#define ESP_SWAP_HIP_KNEE 0 /* 1: swap the hip and knee slots on the RV side, so the RV's hip
                               values go to the firmware's knee motor (id 2) and back (feedback,
                               gains, ping status names too). Not affected: fold_down and the
                               firmware's HOME still move the firmware's hips (id 3). With 1,
                               check GEAR_RATIO / JOINT_SIGN / leg poses in the runners. */
#endif

/* Motor ids on each leg bus. For reference only (not used): the ESP32 firmware
 * (config.hpp kHipId 3, kKneeId 2, kWheelId 1) decides which motor gets each
 * frame slot. Changing these does nothing; use ESP_SWAP_HIP_KNEE. */
#define ESP_HIP_ID   3
#define ESP_KNEE_ID  2
#define ESP_WHEEL_ID 1

/* commands; must match the ESP32 firmware */
#define ESP_CMD_PING          0x01  /* -> L=0          <- L=1 STATUS_FLAGS */
#define ESP_CMD_TORQUE        0x02  /* -> L=1 uint8    no reply */
#define ESP_CMD_GET_FEEDBACK  0x03  /* -> L=0          <- L=20, 10 int16 */
#define ESP_CMD_SEND_ACTION   0x04  /* -> L=12, 6 int16  no reply */
#define ESP_CMD_FOLD_DOWN     0x05  /* -> L=2, int16 angle (whole deg)   no reply */
#define ESP_CMD_GET_GAINS     0x06  /* -> L=0          <- L=24, 12 uint16 (kp, kd) x 6 */
#define ESP_CMD_SET_GAINS     0x07  /* -> L=5, uint8 joint + uint16 kp + uint16 kd   no reply */
#define ESP_CMD_PING_ID       0x0A  /* -> L=2, uint8 bus + uint8 id   <- L=4 bus, id, result, status */
#define ESP_CMD_LOCK_EEPROM   0x0B  /* -> L=0          <- L=1, bit i = joint i locked (frame joint order) */
#define ESP_CMD_UNLOCK_EEPROM 0x0C  /* -> L=0          <- L=1, bit i = joint i unlocked */

/* ping_id: motor buses (ESP32 UART number) and the ids a motor can have; 0xFE is the
 * broadcast id (every motor would answer at once) and 0xFF is the frame header */
#define ESP_BUS_RIGHT     1         /* UART1 (right leg) */
#define ESP_BUS_LEFT      2         /* UART2 (left leg) */
#define ESP_MAX_MOTOR_ID  0xFD
extern const char *const ESP_PING_ID_RESULTS[4];   /* "no reply", "ok", "bad reply", "bus error" */
const char *esp_bus_name(int bus);                 /* "UART1 (right leg)", ... or NULL */

#define ESP_MOTOR_COUNT    6
#define ESP_FEEDBACK_COUNT 10
#define ESP_ACTION_COUNT   6
#define ESP_GAIN_COUNT     ESP_ACTION_COUNT

/* motor order of STATUS_FLAGS bits 2..7: by motor UART (UART1 = right leg, UART2 = left leg) */
extern const char *const ESP_MOTOR_NAMES[ESP_MOTOR_COUNT];

/* get_feedback reply, 10 int16, by joint (left first): 4 absolute joint angles (wheels have
 * none), then 6 velocities. Units: pos counts (16384 = 1 turn = 2π rad), vel RPM. */
extern const char *const ESP_FEEDBACK_NAMES[ESP_FEEDBACK_COUNT];

/* send_action, 6 int16, by joint (left first): 4 joint angle targets (hip, knee),
 * then 2 wheel speed targets. Units: angles in counts, wheel speeds in RPM.
 * get_gains / set_gains use the same joint order. */
extern const char *const ESP_ACTION_NAMES[ESP_ACTION_COUNT];
#define ESP_GAIN_NAMES ESP_ACTION_NAMES

#define ESP_FOLD_DOWN_ANGLE_DEG 175     /* default fold_down angle: 175 deg = 3.054 rad (INIT_HIP) */
#define ESP_FOLD_DOWN_VEL_DEG_S 20.0    /* maximum hip speed for feedback-controlled fold_down_vel */
#define ESP_FOLD_DOWN_VEL_HZ    100.0   /* feedback/action update rate */
#define ESP_FOLD_DOWN_TOL_DEG   1.0     /* stop when both hips are this close to the target */

#define ESP_COUNTS_PER_TURN 16384.0

/* ============================= protocol ============================= */

#define ESP_HEADER0 0xAA
#define ESP_HEADER1 0x55
#define ESP_MAX_PAYLOAD 255
#define ESP_MAX_FRAME   (ESP_MAX_PAYLOAD + 5)

/* ~(sum of body) & 0xFF */
uint8_t esp_checksum(const uint8_t *body, size_t len);

/* Write AA 55 | cmd | len | payload | CS into out (len + 5 bytes, len <= 255).
 * Returns the frame length. */
size_t esp_build_frame(uint8_t *out, uint8_t cmd, const uint8_t *payload, size_t len);

/* Look for AA 55 | cmd | size | payload | CS in buf[0..len). Returns true and sets
 * *payload_at (offset of the payload) and *used (bytes up to the frame's end) when
 * found; otherwise false and *used = bytes that can be dropped. Bad or foreign
 * frames are skipped. */
bool esp_find_frame(const uint8_t *buf, size_t len, uint8_t cmd, size_t size,
                    size_t *payload_at, size_t *used);

/* STATUS_FLAGS, decoded */
typedef struct {
    bool esp_ok;
    bool torque;
    bool motors_ok[ESP_MOTOR_COUNT];    /* ESP_MOTOR_NAMES order */
} esp_status_t;

esp_status_t esp_decode_status(uint8_t flags);

/* 0..5 or a name from ESP_GAIN_NAMES (left_hip ... right_wheel) -> index, or -1. */
int esp_joint_index(const char *text);

/* ============================= ESP link ============================= */

typedef enum {
    ESP_OK            =  0,
    ESP_ERR_NO_REPLY  = -1,     /* no (matching) reply within the timeout */
    ESP_ERR_ARG       = -2,     /* bad argument, or move_speed could not go on */
    ESP_ERR_IO        = -3,     /* UART error; errno is set */
    ESP_ERR_INTERRUPTED = -4,   /* move_speed stopped by esp_request_stop() */
} esp_result_t;

#define ESP_TIMEOUT_DEFAULT (-1)

/* NaN in esp_move_speed's values[0..3]: hold that leg joint at its measured position */
#define ESP_HOLD NAN

typedef struct {
    uart_t uart;
    bool verbose;               /* print every frame sent and received */
    bool low_latency;           /* true once ASYNC_LOW_LATENCY is set (open, ESP_LOW_LATENCY) */
    bool check_frames;          /* validate received frames, defaults to ESP_CHECK_FRAMES */
    /* last request (ping / get_feedback / ...): s from the request being sent to its whole
     * reply being in (-1: no reply), and s it waited in all (= the timeout when no reply;
     * -1: no request yet) */
    double last_delay_s;
    double last_wait_s;
    volatile sig_atomic_t stop; /* set by esp_request_stop(); move_speed checks it */
    char error[160];            /* message of the last failure */
} esp_link_t;

void esp_init(esp_link_t *esp, const char *device, int baudrate, bool verbose);

/* ---- open / close ---- */

int  esp_open(esp_link_t *esp);
void esp_close(esp_link_t *esp);

/* Message of the last failure. */
const char *esp_last_error(const esp_link_t *esp);

/* last_delay_s in ms, or -1 if the last request got no reply. */
double esp_last_delay_ms(const esp_link_t *esp);

/* Ask a running esp_move_speed / esp_fold_down_vel to stop (it returns
 * ESP_ERR_INTERRUPTED). Async-signal-safe: call it from a SIGINT handler. */
void esp_request_stop(esp_link_t *esp);

/* ---- low level ---- */

/* Queue a frame for sending and return at once (no drain: the kernel sends it
 * while we already wait for the reply). *sent_at (may be NULL): when it was
 * sent, CLOCK_MONOTONIC s. */
int esp_write(esp_link_t *esp, const uint8_t *frame, size_t len, double *sent_at);

/* Send a request frame and wait for the reply to cmd (reply_size data bytes) into
 * payload. Sets last_delay_s / last_wait_s. */
int esp_request(esp_link_t *esp, const uint8_t *frame, size_t len, uint8_t cmd,
                uint8_t *payload, size_t reply_size, int timeout_ms);

/* ---- commands ---- */

/* 0x01: *flags = STATUS_FLAGS (see esp_decode_status). */
int esp_ping(esp_link_t *esp, uint8_t *flags, int timeout_ms);

/* 0x0A: ping one motor id (0..ESP_MAX_MOTOR_ID) on one motor bus (1 = UART1 right,
 * 2 = UART2 left), any id, not only the six joints. Read only.
 * *result: 0 no reply, 1 ok, 2 bad reply, 3 bus error (ESP_PING_ID_RESULTS);
 * *status: the motor's error flags (0 = none, result 1 only).
 * ESP_ERR_NO_REPLY if the ESP32 does not answer (firmware without PING_ID, or no link). */
int esp_ping_id(esp_link_t *esp, int bus, int motor_id, uint8_t *result, uint8_t *status,
                int timeout_ms);

/* 0x0B (locked true) / 0x0C (false): the ESP32 writes 1 / 0 to every motor's EEPROM lock
 * register 0x2F and reads it back. done[6] in ESP_ACTION_NAMES order: true = that motor
 * reads back as asked. ESP_ERR_NO_REPLY if the ESP32 does not answer (firmware without
 * the command). */
int esp_set_eeprom_lock(esp_link_t *esp, bool locked, bool done[ESP_ACTION_COUNT], int timeout_ms);
int esp_lock_eeprom(esp_link_t *esp, bool done[ESP_ACTION_COUNT], int timeout_ms);
int esp_unlock_eeprom(esp_link_t *esp, bool done[ESP_ACTION_COUNT], int timeout_ms);

/* 0x02: torque on / off for all motors. No reply; check with esp_ping(). */
int esp_torque(esp_link_t *esp, bool on);

/* 0x03: fb = the 10 raw int16 in ESP_FEEDBACK_NAMES order
 * (pos = [0:4] left/right hip, left/right knee; vel = [4:10] left/right hip, knee, wheel). */
int esp_get_feedback(esp_link_t *esp, int16_t fb[ESP_FEEDBACK_COUNT], int timeout_ms);

/* 0x04: 6 int16 in ESP_ACTION_NAMES order (left/right hip, left/right knee,
 * left/right wheel). Blind send, no reply. */
int esp_send_action(esp_link_t *esp, const int16_t values[ESP_ACTION_COUNT]);

/* 0x05: int16 angle in whole degrees of the output shaft: the right hip goes to
 * +angle, the left to -angle, from the torque-on pose.
 * e.g. 175 -> AA 55 05 02 AF 00 49. Blind send, no reply. */
int esp_fold_down(esp_link_t *esp, long angle_deg);

/* Fold hips toward +/-angle using repeated position actions and feedback.
 * The commanded hip trajectory advances at no more than speed_deg_s.
 * Knees hold their initial measured positions; wheels are commanded to zero. */
int esp_fold_down_vel(esp_link_t *esp, double angle_deg, double speed_deg_s, double hz,
                      double tolerance_deg);

/* Send send_action-style targets while limiting leg position slew speed.
 * values: [LH, RH, LK, RK, LW, RW]; ESP_HOLD (NaN) for a leg means hold its initial
 * measured position. Wheel commands are passed through in RPM as usual.
 * Returns when every leg target is within tolerance_deg. */
int esp_move_speed(esp_link_t *esp, const double values[ESP_ACTION_COUNT], double speed_deg_s,
                   double hz, double tolerance_deg);

/* 0x06: gains for the 6 joints in ESP_GAIN_NAMES order (raw uint16, 0.001 units). */
typedef struct {
    uint16_t kp;
    uint16_t kd;
} esp_gains_t;

int esp_get_gains(esp_link_t *esp, esp_gains_t gains[ESP_GAIN_COUNT], int timeout_ms);

/* 0x07: set kp, kd (raw uint16, 0.001 units) of one joint (0..5, see esp_joint_index).
 * Blind send, no reply; check with esp_get_gains(). */
int esp_set_gains(esp_link_t *esp, int joint, long kp, long kd);

#endif /* ESP_LINK_H */
