/*
 * Link from the RV1106 to the ESP32 over UART2. C port of ESP_link.py.
 * See esp_link.h for the protocol and the API.
 */
#define _GNU_SOURCE
#include "esp_link.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>

#include <linux/serial.h>

#ifndef ASYNC_LOW_LATENCY
#define ASYNC_LOW_LATENCY (1U << 13)
#endif

/* ============================== tables ============================== */

const char *const ESP_PING_ID_RESULTS[4] = {"no reply", "ok", "bad reply", "bus error"};

const char *const ESP_FEEDBACK_NAMES[ESP_FEEDBACK_COUNT] = {
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_hip_velocity", "right_hip_velocity",
    "left_knee_velocity", "right_knee_velocity",
    "left_wheel_velocity", "right_wheel_velocity",
};

const char *const ESP_ACTION_NAMES[ESP_ACTION_COUNT] = {
    "left_hip", "right_hip", "left_knee", "right_knee", "left_wheel", "right_wheel",
};

/* ESP_SWAP_HIP_KNEE remap: frame slot k <-> RV joint MAP[k]. A swap is its own inverse, so
 * the same map converts RV -> frame and frame -> RV. Identity when ESP_SWAP_HIP_KNEE is 0. */
#if ESP_SWAP_HIP_KNEE
static const int ACTION_MAP[ESP_ACTION_COUNT] = {2, 3, 0, 1, 4, 5};             /* LH RH LK RK LW RW */
static const int FEEDBACK_MAP[ESP_FEEDBACK_COUNT] = {2, 3, 0, 1, 6, 7, 4, 5, 8, 9}; /* 4 pos, 6 vel */
const char *const ESP_MOTOR_NAMES[ESP_MOTOR_COUNT] = {
    "right knee", "right hip", "right wheel", "left knee", "left hip", "left wheel",
};
#else
static const int ACTION_MAP[ESP_ACTION_COUNT] = {0, 1, 2, 3, 4, 5};
static const int FEEDBACK_MAP[ESP_FEEDBACK_COUNT] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
const char *const ESP_MOTOR_NAMES[ESP_MOTOR_COUNT] = {
    "right hip", "right knee", "right wheel", "left hip", "left knee", "left wheel",
};
#endif

const char *esp_bus_name(int bus)
{
    switch (bus) {
    case ESP_BUS_RIGHT: return "UART1 (right leg)";
    case ESP_BUS_LEFT:  return "UART2 (left leg)";
    default:            return NULL;
    }
}

/* ============================= helpers ============================== */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void sleep_s(double s)
{
    if (s <= 0)
        return;
    struct timespec ts;
    ts.tv_sec = (time_t)s;
    ts.tv_nsec = (long)((s - (double)ts.tv_sec) * 1e9);
    nanosleep(&ts, NULL);       /* a signal cuts it short: the caller checks esp->stop */
}

static int fail(esp_link_t *esp, int code, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(esp->error, sizeof esp->error, fmt, ap);
    va_end(ap);
    return code;
}

static int fail_io(esp_link_t *esp)
{
    int saved = errno;
    fail(esp, ESP_ERR_IO, "%s: %s", esp->uart.device, strerror(saved));
    errno = saved;
    return ESP_ERR_IO;
}

static void put_u16le(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)(v >> 8);
}

static uint16_t get_u16le(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

/* round to int16, or ESP_ERR_ARG with "<name> = <v> out of int16 range" */
static int to_int16(esp_link_t *esp, double value, const char *name, int16_t *out)
{
    double r = round(value);
    if (!(r >= -32768.0 && r <= 32767.0))      /* also catches NaN */
        return fail(esp, ESP_ERR_ARG, "%s = %.0f out of int16 range", name, r);
    *out = (int16_t)r;
    return ESP_OK;
}

static int to_uint16(esp_link_t *esp, long value, const char *name, uint16_t *out)
{
    if (value < 0 || value > 0xFFFF)
        return fail(esp, ESP_ERR_ARG, "%s = %ld out of uint16 range (0..65535)", name, value);
    *out = (uint16_t)value;
    return ESP_OK;
}

static void print_hex(const uint8_t *data, size_t len)
{
    for (size_t i = 0; i < len; i++)
        printf(i ? " %02X" : "%02X", data[i]);
}

/* first AA 55 at or after `from`, or -1 */
static long find_header(const uint8_t *buf, size_t len, size_t from)
{
    for (size_t i = from; i + 1 < len; i++)
        if (buf[i] == ESP_HEADER0 && buf[i + 1] == ESP_HEADER1)
            return (long)i;
    return -1;
}

/* ============================= protocol ============================= */

uint8_t esp_checksum(const uint8_t *body, size_t len)
{
    unsigned sum = 0;
    for (size_t i = 0; i < len; i++)
        sum += body[i];
    return (uint8_t)(~sum & 0xFF);
}

size_t esp_build_frame(uint8_t *out, uint8_t cmd, const uint8_t *payload, size_t len)
{
    out[0] = ESP_HEADER0;
    out[1] = ESP_HEADER1;
    out[2] = cmd;
    out[3] = (uint8_t)len;
    if (len)
        memcpy(out + 4, payload, len);
    out[4 + len] = esp_checksum(out + 2, len + 2);
    return len + 5;
}

bool esp_find_frame(const uint8_t *buf, size_t len, uint8_t cmd, size_t size,
                    size_t *payload_at, size_t *used)
{
    size_t frame_len = 2 + 2 + size + 1;
    size_t from = 0;
    for (;;) {
        long found = find_header(buf, len, from);
        if (found < 0) {
            /* keep a trailing AA */
            *used = (len > 0 && buf[len - 1] == ESP_HEADER0) ? len - 1 : len;
            return false;
        }
        size_t i = (size_t)found;
        if (len - i < frame_len) {
            *used = i;                                  /* wait for the rest */
            return false;
        }
        const uint8_t *body = buf + i + 2;
        if (body[0] == cmd && body[1] == size && buf[i + 4 + size] == esp_checksum(body, 2 + size)) {
            *payload_at = i + 4;
            *used = i + frame_len;
            return true;
        }
        from = i + 1;                                   /* not ours / corrupt: keep looking */
    }
}

esp_status_t esp_decode_status(uint8_t flags)
{
    esp_status_t s;
    s.esp_ok = flags & 0x01;
    s.torque = flags & 0x02;
    for (int i = 0; i < ESP_MOTOR_COUNT; i++)
        s.motors_ok[i] = flags & (1u << (2 + i));
    return s;
}

int esp_joint_index(const char *text)
{
    char word[32];
    size_t n = 0;

    while (isspace((unsigned char)*text))
        text++;
    while (*text && n < sizeof word - 1)
        word[n++] = (char)tolower((unsigned char)*text++);
    while (n > 0 && isspace((unsigned char)word[n - 1]))
        n--;
    word[n] = '\0';

    for (int i = 0; i < ESP_GAIN_COUNT; i++)
        if (strcmp(word, ESP_GAIN_NAMES[i]) == 0)
            return i;

    if (n == 0)
        return -1;
    long v = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isdigit((unsigned char)word[i]))
            return -1;
        v = v * 10 + (word[i] - '0');
        if (v >= ESP_GAIN_COUNT)
            return -1;
    }
    return (int)v;
}

/* Set ASYNC_LOW_LATENCY on a serial port. Returns true if it is set, false if the
 * driver does not support it (then nothing changes). */
static bool set_low_latency(int fd)
{
    struct serial_struct ss;
    if (ioctl(fd, TIOCGSERIAL, &ss) < 0)
        return false;
    if (!(ss.flags & ASYNC_LOW_LATENCY)) {
        ss.flags |= ASYNC_LOW_LATENCY;
        if (ioctl(fd, TIOCSSERIAL, &ss) < 0 || ioctl(fd, TIOCGSERIAL, &ss) < 0)
            return false;
    }
    return (ss.flags & ASYNC_LOW_LATENCY) != 0;
}

/* ============================= ESP link ============================= */

void esp_init(esp_link_t *esp, const char *device, int baudrate, bool verbose)
{
    memset(esp, 0, sizeof *esp);
    uart_init(&esp->uart, device, baudrate);
    esp->verbose = verbose;
    esp->low_latency = false;
    esp->check_frames = ESP_CHECK_FRAMES;
    esp->last_delay_s = -1;
    esp->last_wait_s = -1;
    esp->stop = 0;
}

/* ---- open / close ---- */

int esp_open(esp_link_t *esp)
{
    if (uart_open(&esp->uart) < 0) {
        if (errno == EINVAL)
            return fail(esp, ESP_ERR_IO, "unsupported baudrate: %d", esp->uart.baudrate);
        return fail_io(esp);
    }
    if (ESP_LOW_LATENCY)
        esp->low_latency = set_low_latency(esp->uart.fd);
    return ESP_OK;
}

void esp_close(esp_link_t *esp)
{
    uart_close(&esp->uart);
}

const char *esp_last_error(const esp_link_t *esp)
{
    return esp->error;
}

double esp_last_delay_ms(const esp_link_t *esp)
{
    return esp->last_delay_s < 0 ? -1 : esp->last_delay_s * 1000;
}

void esp_request_stop(esp_link_t *esp)
{
    esp->stop = 1;
}

/* ---- low level ---- */

int esp_write(esp_link_t *esp, const uint8_t *frame, size_t len, double *sent_at)
{
    if (uart_send(&esp->uart, frame, len, false) < 0)
        return fail_io(esp);
    double t = now_s();
    if (sent_at)
        *sent_at = t;
    /* A request (sent_at given) prints its tx line in read_frame, after the reply is in: printing it
     * here would delay the read, and the printout would be counted in the reply time. */
    if (esp->verbose && !sent_at) {
        printf("  tx [%zu] ", len);
        print_hex(frame, len);
        printf("\n");
        fflush(stdout);
    }
    return ESP_OK;
}

static void show_rx(const esp_link_t *esp, const uint8_t *buf, size_t len, uint8_t cmd,
                    size_t size, bool got)
{
    printf("  rx [%zu] ", len);
    if (len)
        print_hex(buf, len);
    else
        printf("(nothing)");
    if (esp->last_wait_s < 0)
        printf("\n");
    else if (!got)
        printf("  (no reply, waited %.3f ms)\n", esp->last_wait_s * 1000);
    else
        printf("  (%.3f ms after tx)\n", esp->last_delay_s * 1000);

    if (esp->check_frames || !got)
        return;
    long i = find_header(buf, len, 0);
    if (i < 0) {
        printf("    no AA 55 header: data taken from byte 0\n");
    } else {                                    /* report only, nothing is rejected */
        const uint8_t *body = buf + i + 2;
        printf("    not checked: ID %02X (expect %02X), L %u (expect %zu), CS %02X (expect %02X)\n",
               body[0], cmd, body[1], size, buf[i + 4 + size], esp_checksum(body, 2 + size));
    }
}

/* Wait for the reply to cmd (size data bytes) into payload; ESP_ERR_NO_REPLY after timeout.
 * With check_frames: only a frame with AA 55, this cmd, this size and a good checksum.
 * Otherwise: the size bytes after the first AA 55 | ID | L
 * (or from byte 0 if there is no AA 55).
 * sent_at >= 0: when the request went out (esp_write); sets last_delay_s / last_wait_s. */
static int read_frame(esp_link_t *esp, uint8_t cmd, uint8_t *payload, size_t size,
                      int timeout_ms, double sent_at, const uint8_t *tx, size_t tx_len)
{
    size_t frame_len = 2 + 2 + size + 1;
    double deadline = now_s() + timeout_ms / 1000.0;
    /* at most: junk up to a header found late in the first frame_len bytes, then a frame */
    uint8_t buf[2 * ESP_MAX_FRAME];
    size_t len = 0;
    bool got = false;

    for (;;) {
        size_t need;
        if (esp->check_frames) {
            size_t at, used;
            if (esp_find_frame(buf, len, cmd, size, &at, &used)) {
                memcpy(payload, buf + at, size);
                got = true;
                break;
            }
            memmove(buf, buf + used, len - used);       /* junk before a possible frame */
            len -= used;
            need = frame_len - len;
        } else {
            long i = find_header(buf, len, 0);
            size_t start = i >= 0 ? (size_t)i + 4 : 0;
            size_t want = (i > 0 ? (size_t)i : 0) + frame_len;
            if (len >= want) {
                memcpy(payload, buf + start, size);
                got = true;
                break;
            }
            need = want - len;
        }
        if (need > sizeof buf - len)                    /* cannot happen; be safe */
            need = sizeof buf - len;
        double remaining = deadline - now_s();
        if (remaining <= 0 || need == 0)
            break;
        /* one call that waits until all missing bytes are in (or timeout) */
        ssize_t n = uart_read(&esp->uart, buf + len, need, (int)ceil(remaining * 1000));
        if (n < 0)
            return fail_io(esp);
        len += (size_t)n;
    }

    if (sent_at >= 0) {                     /* taken before the printout, so it is not timed */
        esp->last_wait_s = now_s() - sent_at;
        esp->last_delay_s = got ? esp->last_wait_s : -1;
    }
    if (esp->verbose) {
        if (tx) {
            printf("  tx [%zu] ", tx_len);
            print_hex(tx, tx_len);
            printf("\n");
        }
        show_rx(esp, buf, len, cmd, size, got);
        fflush(stdout);
    }
    if (!got)
        return fail(esp, ESP_ERR_NO_REPLY, "no reply within %d ms", timeout_ms);
    return ESP_OK;
}

int esp_request(esp_link_t *esp, const uint8_t *frame, size_t len, uint8_t cmd,
                uint8_t *payload, size_t reply_size, int timeout_ms)
{
    if (uart_flush_input(&esp->uart) < 0)              /* drop late replies / noise */
        return fail_io(esp);
    esp->last_delay_s = esp->last_wait_s = -1;
    double sent_at;
    int r = esp_write(esp, frame, len, &sent_at);
    if (r != ESP_OK)
        return r;
    return read_frame(esp, cmd, payload, reply_size, timeout_ms, sent_at, frame, len);
}

/* request with no payload */
static int request0(esp_link_t *esp, uint8_t cmd, uint8_t *reply, size_t reply_size, int timeout_ms)
{
    uint8_t frame[5];
    size_t n = esp_build_frame(frame, cmd, NULL, 0);
    return esp_request(esp, frame, n, cmd, reply, reply_size, timeout_ms);
}

static int send_cmd(esp_link_t *esp, uint8_t cmd, const uint8_t *payload, size_t len)
{
    uint8_t frame[ESP_MAX_FRAME];
    size_t n = esp_build_frame(frame, cmd, payload, len);
    return esp_write(esp, frame, n, NULL);
}

/* ---- commands ---- */

int esp_ping(esp_link_t *esp, uint8_t *flags, int timeout_ms)
{
    if (timeout_ms < 0)
        timeout_ms = ESP_PING_TIMEOUT_MS;
    uint8_t payload[1];
    int r = request0(esp, ESP_CMD_PING, payload, 1, timeout_ms);
    if (r == ESP_OK)
        *flags = payload[0];
    return r;
}

int esp_ping_id(esp_link_t *esp, int bus, int motor_id, uint8_t *result, uint8_t *status,
                int timeout_ms)
{
    if (timeout_ms < 0)
        timeout_ms = ESP_PING_ID_TIMEOUT_MS;
    if (!esp_bus_name(bus))
        return fail(esp, ESP_ERR_ARG, "bus must be one of [1, 2], not %d", bus);
    if (motor_id < 0 || motor_id > ESP_MAX_MOTOR_ID)
        return fail(esp, ESP_ERR_ARG, "id must be 0..%d, not %d", ESP_MAX_MOTOR_ID, motor_id);

    uint8_t req[2] = {(uint8_t)bus, (uint8_t)motor_id};
    uint8_t frame[7];
    size_t n = esp_build_frame(frame, ESP_CMD_PING_ID, req, sizeof req);
    uint8_t payload[4];
    int r = esp_request(esp, frame, n, ESP_CMD_PING_ID, payload, sizeof payload, timeout_ms);
    if (r != ESP_OK)
        return r;
    if (payload[0] != bus || payload[1] != motor_id)    /* not the reply to this ping */
        return fail(esp, ESP_ERR_NO_REPLY, "reply is for bus %u id %u, not bus %d id %d",
                    payload[0], payload[1], bus, motor_id);
    *result = payload[2];
    *status = payload[3];
    return ESP_OK;
}

int esp_set_eeprom_lock(esp_link_t *esp, bool locked, bool done[ESP_ACTION_COUNT], int timeout_ms)
{
    if (timeout_ms < 0)
        timeout_ms = ESP_EEPROM_LOCK_TIMEOUT_MS;
    uint8_t cmd = locked ? ESP_CMD_LOCK_EEPROM : ESP_CMD_UNLOCK_EEPROM;
    uint8_t payload[1];
    int r = request0(esp, cmd, payload, 1, timeout_ms);
    if (r != ESP_OK)
        return r;
    for (int j = 0; j < ESP_ACTION_COUNT; j++)
        done[j] = (payload[0] >> ACTION_MAP[j]) & 1;
    return ESP_OK;
}

int esp_lock_eeprom(esp_link_t *esp, bool done[ESP_ACTION_COUNT], int timeout_ms)
{
    return esp_set_eeprom_lock(esp, true, done, timeout_ms);
}

int esp_unlock_eeprom(esp_link_t *esp, bool done[ESP_ACTION_COUNT], int timeout_ms)
{
    return esp_set_eeprom_lock(esp, false, done, timeout_ms);
}

int esp_torque(esp_link_t *esp, bool on)
{
    uint8_t v = on ? 1 : 0;
    return send_cmd(esp, ESP_CMD_TORQUE, &v, 1);
}

int esp_get_feedback(esp_link_t *esp, int16_t fb[ESP_FEEDBACK_COUNT], int timeout_ms)
{
    if (timeout_ms < 0)
        timeout_ms = ESP_FEEDBACK_TIMEOUT_MS;
    uint8_t payload[2 * ESP_FEEDBACK_COUNT];
    int r = request0(esp, ESP_CMD_GET_FEEDBACK, payload, sizeof payload, timeout_ms);
    if (r != ESP_OK)
        return r;
    for (int k = 0; k < ESP_FEEDBACK_COUNT; k++)
        fb[k] = (int16_t)get_u16le(payload + 2 * FEEDBACK_MAP[k]);
    return ESP_OK;
}

int esp_send_action(esp_link_t *esp, const int16_t values[ESP_ACTION_COUNT])
{
    uint8_t payload[2 * ESP_ACTION_COUNT];
    for (int k = 0; k < ESP_ACTION_COUNT; k++)
        put_u16le(payload + 2 * k, (uint16_t)values[ACTION_MAP[k]]);
    return send_cmd(esp, ESP_CMD_SEND_ACTION, payload, sizeof payload);
}

int esp_fold_down(esp_link_t *esp, long angle_deg)
{
    int16_t angle;
    int r = to_int16(esp, (double)angle_deg, "angle", &angle);
    if (r != ESP_OK)
        return r;
    uint8_t payload[2];
    put_u16le(payload, (uint16_t)angle);
    return send_cmd(esp, ESP_CMD_FOLD_DOWN, payload, sizeof payload);
}

int esp_fold_down_vel(esp_link_t *esp, double angle_deg, double speed_deg_s, double hz,
                      double tolerance_deg)
{
    double values[ESP_ACTION_COUNT] = {
        -angle_deg * ESP_COUNTS_PER_TURN / 360.0, angle_deg * ESP_COUNTS_PER_TURN / 360.0,
        ESP_HOLD, ESP_HOLD, 0, 0,
    };
    return esp_move_speed(esp, values, speed_deg_s, hz, tolerance_deg);
}

/* send_action with doubles: round each to int16 (error if out of range) */
static int send_action_d(esp_link_t *esp, const double values[ESP_ACTION_COUNT])
{
    int16_t v[ESP_ACTION_COUNT];
    for (int k = 0; k < ESP_ACTION_COUNT; k++) {
        int r = to_int16(esp, values[k], ESP_ACTION_NAMES[k], &v[k]);
        if (r != ESP_OK)
            return r;
    }
    return esp_send_action(esp, v);
}

int esp_move_speed(esp_link_t *esp, const double values[ESP_ACTION_COUNT], double speed_deg_s,
                   double hz, double tolerance_deg)
{
    if (!(speed_deg_s > 0) || !(hz > 0) || !(tolerance_deg >= 0))
        return fail(esp, ESP_ERR_ARG, "speed and hz must be positive; tolerance must be nonnegative");

    esp->stop = 0;
    bool hold[4];
    double target[4], commanded[4], out[ESP_ACTION_COUNT];
    int16_t fb[ESP_FEEDBACK_COUNT];

    for (int i = 0; i < 4; i++) {
        hold[i] = isnan(values[i]);
        target[i] = values[i];
    }
    double period = 1.0 / hz;

    int r = esp_get_feedback(esp, fb, ESP_TIMEOUT_DEFAULT);
    if (r == ESP_ERR_NO_REPLY)
        return fail(esp, ESP_ERR_ARG, "move_speed: no initial feedback");
    if (r != ESP_OK)
        return r;

    for (int i = 0; i < 4; i++)
        commanded[i] = fb[i];
    double max_counts_s = speed_deg_s * ESP_COUNTS_PER_TURN / 360.0;
    double tol_counts = tolerance_deg * ESP_COUNTS_PER_TURN / 360.0;
    double last = now_s();

    for (;;) {
        if (esp->stop)
            return fail(esp, ESP_ERR_INTERRUPTED, "move_speed: interrupted");

        bool done = true;
        for (int i = 0; i < 4; i++) {
            double error = hold[i] ? 0.0 : target[i] - fb[i];
            if (fabs(error) > tol_counts)
                done = false;
        }
        if (done) {
            for (int i = 0; i < 4; i++)
                out[i] = hold[i] ? fb[i] : target[i];
            out[4] = values[4];
            out[5] = values[5];
            return send_action_d(esp, out);
        }

        double now = now_s();
        double dt = now - last;
        if (dt < 0)
            dt = 0;
        if (dt > 2.0 * period)
            dt = 2.0 * period;
        last = now;

        for (int i = 0; i < 4; i++) {           /* velocity of joint i is fb[4 + i] */
            if (hold[i]) {
                commanded[i] = fb[i];
                continue;
            }
            double error = target[i] - commanded[i];
            if (fabs(error) <= tol_counts)
                continue;
            double step = fmin(fabs(error), max_counts_s * dt);
            commanded[i] += error > 0 ? step : -step;
        }
        for (int i = 0; i < 4; i++)
            out[i] = round(commanded[i]);
        out[4] = values[4];
        out[5] = values[5];
        r = send_action_d(esp, out);
        if (r != ESP_OK)
            return r;

        sleep_s(period - (now_s() - now));
        if (esp->stop)
            return fail(esp, ESP_ERR_INTERRUPTED, "move_speed: interrupted");

        r = esp_get_feedback(esp, fb, ESP_TIMEOUT_DEFAULT);
        if (r == ESP_ERR_NO_REPLY)
            return fail(esp, ESP_ERR_ARG, "move_speed: feedback lost; stopping command updates");
        if (r != ESP_OK)
            return r;
    }
}

int esp_get_gains(esp_link_t *esp, esp_gains_t gains[ESP_GAIN_COUNT], int timeout_ms)
{
    if (timeout_ms < 0)
        timeout_ms = ESP_GAINS_TIMEOUT_MS;
    uint8_t payload[4 * ESP_GAIN_COUNT];        /* kp0 kd0 kp1 kd1 ... uint16 */
    int r = request0(esp, ESP_CMD_GET_GAINS, payload, sizeof payload, timeout_ms);
    if (r != ESP_OK)
        return r;
    for (int k = 0; k < ESP_GAIN_COUNT; k++) {
        const uint8_t *p = payload + 4 * ACTION_MAP[k];
        gains[k].kp = get_u16le(p);
        gains[k].kd = get_u16le(p + 2);
    }
    return ESP_OK;
}

int esp_set_gains(esp_link_t *esp, int joint, long kp, long kd)
{
    if (joint < 0 || joint >= ESP_GAIN_COUNT)
        return fail(esp, ESP_ERR_ARG, "joint must be 0..%d, not %d", ESP_GAIN_COUNT - 1, joint);
    uint16_t ukp, ukd;
    int r = to_uint16(esp, kp, "kp", &ukp);
    if (r == ESP_OK)
        r = to_uint16(esp, kd, "kd", &ukd);
    if (r != ESP_OK)
        return r;
    uint8_t payload[5];
    payload[0] = (uint8_t)ACTION_MAP[joint];
    put_u16le(payload + 1, ukp);
    put_u16le(payload + 3, ukd);
    return send_cmd(esp, ESP_CMD_SET_GAINS, payload, sizeof payload);
}
