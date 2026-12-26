/*
 * The 2.4 GHz "Twin USB Joystick" receiver (USB 20bc:5500) as the live command source of the
 * policy runner: read straight from /dev/hidraw, the sticks become vx / wz. C port of gamepad.py.
 *
 *     left stick  up/down    -> vx   (up = forward = +vx)
 *     left stick  left/right -> vy   (left = +vy; DRIVE_MAX_VY = 0: no policy is trained on vy)
 *     right stick left/right -> wz   (left = +wz, counter-clockwise, the gyro_z frame)
 *     right stick up/down    -> not used yet
 *     D-pad up/down (Y)      -> height: held at Y = +1 the height target keeps rising, held at Y = -1 it keeps
 *                               falling, HEIGHT_RATE_MM_S, between HEIGHT_MIN_MM and HEIGHT_MAX_MM (models with a
 *                               height_input term only). Y as Linux ABS_HAT0Y: up = -1, down = +1;
 *                               GAMEPAD_SIGN_HEIGHT flips it.
 *     GAMEPAD_STOP_BUTTON (316) -> pressed and released: the model stops, torque stays on (legs hold, wheels 0)
 *
 * In the runner:
 *     gamepad_receiver_t rx;
 *     gamepad_receiver_init(&rx, &cfg.limits, NULL);
 *     gamepad_receiver_start(&rx);     // a background thread now updates the command
 *                                      //   GAMEPAD_LOOP_HZ times per second
 *     double cmd[CMD_COUNT];
 *     gamepad_receiver_command(&rx, cmd);      // vx vy wz pitch roll (CMD_NAMES order), each cycle
 *     gamepad_receiver_alive(&rx);             // false: no report for GAMEPAD_TIMEOUT_S
 *     gamepad_receiver_stop_requested(&rx);    // true once STOP_BUTTON was pressed and released
 *     gamepad_receiver_close(&rx);             // thread ends, command back to 0
 * Full stick and ramp: the limits given to init (config/limits.h, or --max-speed).
 *
 * Alone, to check the receiver and the sticks (no robot, no runner):
 *     gamepad            the command, printed each time it changes; a line for each STOP_BUTTON click
 *     gamepad raw      also every raw report that changes (buttons and their Linux codes, d-pad, axes)
 *
 * Safety: sticks released -> the command ramps to 0. No report for GAMEPAD_TIMEOUT_S -> ramps to 0.
 * Receiver unplugged -> 0 at once, and the thread retries every GAMEPAD_RETRY_S. The sticks are not a
 * stop: STOP_BUTTON or Ctrl+C in the runner is. The button needs the receiver's radio link; Ctrl+C
 * always works.
 *
 * Raw report from the receiver (9 bytes, sent continuously):
 *     byte 0-1  buttons, one bit each (bit 0 of byte 0 = button 1). The receiver is a HID gamepad with
 *               15 buttons, so Linux (evtest, /dev/input/event*) calls button n code 303 + n:
 *               button 1 = 304 (BTN_GAMEPAD) ... button 13 = 316 (BTN_MODE) = bit 4 of byte 1 ...
 *               button 15 = 318
 *     byte 2    D-pad: 0=up 1=up-right 2=right ... 7=up-left, 15=released
 *     byte 3    left stick X   (0 = left,  128 = center, 255 = right)
 *     byte 4    left stick Y   (0 = up,    128 = center, 255 = down)
 *     byte 5    right stick X
 *     byte 6    right stick Y
 *     byte 7-8  unused
 */
#ifndef GAMEPAD_H
#define GAMEPAD_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "command.h"

/* ---------------- settings (speeds and ramps: config/limits.h) ---------------- */
#define GAMEPAD_VID 0x20BC          /* receiver USB ID (from dmesg) */
#define GAMEPAD_PID 0x5500

#define GAMEPAD_DEADZONE 0.10       /* ignore stick values smaller than this (0..1) */

#define GAMEPAD_LOOP_HZ   50        /* how often the command is computed and stored */
#define GAMEPAD_TIMEOUT_S 0.5       /* s without any report -> receiver lost -> command ramps to zero */
#define GAMEPAD_RETRY_S   1.0       /* s between attempts to open the receiver while it is missing */
#define GAMEPAD_MAX_READS 256       /* reports read per interface per tick at most (the kernel keeps 64) */

/* Flip a sign here if an axis moves the robot the wrong way */
#define GAMEPAD_SIGN_VX (+1)
#define GAMEPAD_SIGN_VY (+1)
#define GAMEPAD_SIGN_WZ (+1)

/* Height (height_input models): D-pad Y (ABS_HAT0Y convention, up = -1, down = +1) x GAMEPAD_SIGN_HEIGHT
 * = +1 raises the target, -1 lowers it, while held. +1: D-pad DOWN raises (Y = +1 -> up); -1: D-pad UP raises. */
#define GAMEPAD_SIGN_HEIGHT (+1)

/* Linux code (as evtest prints it) of the button that stops the runner when pressed and
 * released: 316 = BTN_MODE = button 13; 304..318; 0 = no stop button */
#define GAMEPAD_STOP_BUTTON 316
/* ------------------------------------------ */

#define GAMEPAD_BTN_GAMEPAD 304     /* Linux code of button 1 (button n = code 303 + n) */
#define GAMEPAD_N_BUTTONS   15
#define GAMEPAD_MAX_NODES   8       /* hidraw nodes of the receiver kept open at most */
#define GAMEPAD_REPORT_MAX  64

/* ---- decoding a raw report (len 0 = no report yet) ---- */

/* stick byte 0..255 (128 = center) -> -1.0..+1.0, with deadzone */
double gamepad_stick(uint8_t raw);

/* pressed buttons: bit i = button i + 1 (1..16) */
unsigned gamepad_buttons(const uint8_t *report, size_t len);

/* D-pad 0..7 (0 = up, clockwise), or -1 when released / no report */
int gamepad_dpad(const uint8_t *report, size_t len);

/* lx ly rx ry in -1..+1. Y is +1 when pushed DOWN (raw direction). All 0 without a report. */
void gamepad_axes(const uint8_t *report, size_t len, double axes[4]);

/* D-pad Y as Linux ABS_HAT0Y: -1 up (also up-left, up-right), +1 down (also down-left, down-right), else 0 */
int gamepad_dpad_y(const uint8_t *report, size_t len);

/* ---- the receiver itself (single thread) ---- */

/* Keeps the latest state of player 1 on the receiver. */
typedef struct {
    int fd;                             /* player 1, -1 when closed */
    int keep[GAMEPAD_MAX_NODES];        /* other interfaces: must stay open or the receiver stalls */
    int n_keep;
    uint8_t report[GAMEPAD_REPORT_MAX]; /* newest report */
    size_t report_len;                  /* 0: none yet */
    double last_time;                   /* CLOCK_MONOTONIC s of the newest report */
    bool stop_down;                     /* STOP_BUTTON held in the last report */
    unsigned stop_clicks;               /* STOP_BUTTON presses since last taken, counted when released */
    char device[64];                    /* the hidraw node read */
    char error[160];                    /* message of the last failure */
} gamepad_t;

void gamepad_init(gamepad_t *pad);

/* The receiver's hidraw nodes sorted by USB interface: [player 1, player 2, extra keys].
 * The numbers in /dev/hidrawN can change, so look them up by USB ID. Returns the count. */
int gamepad_find_receiver(char devs[][64], int max);

/* Open player 1 and keep the other interfaces open. 0, or -1 with pad->error set. */
int gamepad_open(gamepad_t *pad);
void gamepad_close(gamepad_t *pad);

/* Read every report waiting (at most GAMEPAD_MAX_READS); keep the newest. Returns -1 if
 * unplugged; an empty read (end of file) also counts as unplugged. STOP_BUTTON is followed in
 * every report, not only the newest, so a tap shorter than one tick still counts. */
int gamepad_poll(gamepad_t *pad, double timeout_s);

/* a report came within GAMEPAD_TIMEOUT_S */
bool gamepad_alive(const gamepad_t *pad);

/* ---- background receiver: the gamepad -> the live command ---- */

typedef void (*gamepad_say_fn)(const char *message);

typedef struct {
    gamepad_t pad;
    speed_limits_t limits;                      /* full stick and ramp */
    double vx, vy, wz;                          /* ramped command (thread only) */
    double store[CMD_COUNT];                    /* vx vy wz pitch roll; pitch and roll stay 0 */
    int height;                                 /* -1 lower, 0, +1 raise: the D-pad, 0 when lost */
    bool stop_requested;                        /* STOP_BUTTON pressed and released */
    gamepad_say_fn say;
    pthread_mutex_t lock;                       /* guards pad, store, stop_requested */
    pthread_t thread;
    bool running;
    int wake[2];                                /* pipe: close() writes to it to end the thread */
} gamepad_receiver_t;

/* limits: the speed at full stick and the ramp. say: prints the thread's messages (NULL: stdout).
 * 0, or -1 with errno set. */
int gamepad_receiver_init(gamepad_receiver_t *rx, const speed_limits_t *limits, gamepad_say_fn say);

/* Start the thread. Each tick (GAMEPAD_LOOP_HZ): wait, read every report that came, sticks ->
 * targets -> ramp -> store. 0, or -1 with errno set. */
int gamepad_receiver_start(gamepad_receiver_t *rx);

/* Copy the current command, CMD_NAMES order. */
void gamepad_receiver_command(gamepad_receiver_t *rx, double out[CMD_COUNT]);

/* Height direction from the D-pad while held: +1 raise, -1 lower, 0 (also when the receiver is lost).
 * The runner moves its height target by this x HEIGHT_RATE_MM_S each second. */
int gamepad_receiver_height(gamepad_receiver_t *rx);

/* The receiver is open and sent a report within GAMEPAD_TIMEOUT_S. */
bool gamepad_receiver_alive(gamepad_receiver_t *rx);

/* STOP_BUTTON was pressed and released (stays true: one click stops the run). */
bool gamepad_receiver_stop_requested(gamepad_receiver_t *rx);
void gamepad_receiver_clear_stop(gamepad_receiver_t *rx);

/* Copy the newest raw report into buf; returns its length (0: none yet). */
size_t gamepad_receiver_report(gamepad_receiver_t *rx, uint8_t *buf, size_t max);

/* One line: device, limits, ramp, rate, timeout, stop button. */
void gamepad_receiver_describe(gamepad_receiver_t *rx, char *buf, size_t size);

/* End the thread, close the receiver, command back to 0. */
void gamepad_receiver_close(gamepad_receiver_t *rx);

/* the stop button, for the printouts */
const char *gamepad_stop_text(void);

#endif /* GAMEPAD_H */
