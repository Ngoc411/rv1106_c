/*
 * The 2.4 GHz gamepad receiver as the live command source. C port of gamepad.py.
 * See gamepad.h.
 */
#define _GNU_SOURCE
#include "gamepad.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>

_Static_assert(GAMEPAD_STOP_BUTTON == 0 ||
               (GAMEPAD_STOP_BUTTON >= GAMEPAD_BTN_GAMEPAD &&
                GAMEPAD_STOP_BUTTON < GAMEPAD_BTN_GAMEPAD + GAMEPAD_N_BUTTONS),
               "GAMEPAD_STOP_BUTTON: the receiver's buttons are codes 304..318 (0 = none)");

/* the bit of the stop button in the 16-bit buttons field (report bytes 0-1); 0 = none */
#define STOP_MASK (GAMEPAD_STOP_BUTTON ? 1u << (GAMEPAD_STOP_BUTTON - GAMEPAD_BTN_GAMEPAD) : 0u)

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* select() for reading on one fd; >0 ready, 0 timeout, -1 error */
static int wait_readable(int fd, double timeout_s)
{
    fd_set set;
    FD_ZERO(&set);
    FD_SET(fd, &set);
    struct timeval tv;
    if (timeout_s < 0)
        timeout_s = 0;
    tv.tv_sec = (time_t)timeout_s;
    tv.tv_usec = (suseconds_t)((timeout_s - (double)tv.tv_sec) * 1e6);
    return select(fd + 1, &set, NULL, NULL, &tv);
}

/* ============================ decoding ============================== */

double gamepad_stick(uint8_t raw)
{
    double x = raw >= 128 ? (raw - 128) / 127.0 : (raw - 128) / 128.0;
    if (fabs(x) < GAMEPAD_DEADZONE)
        return 0.0;
    return x < -1.0 ? -1.0 : x > 1.0 ? 1.0 : x;
}

unsigned gamepad_buttons(const uint8_t *report, size_t len)
{
    if (len < 2)
        return 0;
    return report[0] | (report[1] << 8);
}

int gamepad_dpad(const uint8_t *report, size_t len)
{
    if (len < 3)
        return -1;
    int d = report[2] & 0x0F;
    return d <= 7 ? d : -1;
}

int gamepad_dpad_y(const uint8_t *report, size_t len)
{
    int d = gamepad_dpad(report, len);              /* 0 = up, clockwise */
    return d == 7 || d == 0 || d == 1 ? -1 : d >= 3 && d <= 5 ? 1 : 0;
}

void gamepad_axes(const uint8_t *report, size_t len, double axes[4])
{
    for (int i = 0; i < 4; i++)
        axes[i] = len >= 7 ? gamepad_stick(report[3 + i]) : 0.0;
}

const char *gamepad_stop_text(void)
{
    static char text[48];
    if (GAMEPAD_STOP_BUTTON == 0)
        return "no stop button";
    snprintf(text, sizeof text, "stop button %d (button %d)", GAMEPAD_STOP_BUTTON,
             GAMEPAD_STOP_BUTTON - GAMEPAD_BTN_GAMEPAD + 1);
    return text;
}

/* ============================ receiver ============================== */

typedef struct {
    int interface;
    char dev[64];
} node_t;

static int compare_node(const void *a, const void *b)
{
    const node_t *x = a, *y = b;
    if (x->interface != y->interface)
        return x->interface - y->interface;
    return strcmp(x->dev, y->dev);
}

int gamepad_find_receiver(char devs[][64], int max)
{
    char want[40];
    snprintf(want, sizeof want, "HID_ID=0003:%08X:%08X", GAMEPAD_VID, GAMEPAD_PID);

    node_t found[GAMEPAD_MAX_NODES];
    int n = 0;
    DIR *dir = opendir("/sys/class/hidraw");
    if (!dir)
        return 0;

    struct dirent *e;
    while ((e = readdir(dir)) != NULL && n < GAMEPAD_MAX_NODES) {
        if (strncmp(e->d_name, "hidraw", 6) != 0)
            continue;
        char path[300], uevent[2048];
        snprintf(path, sizeof path, "/sys/class/hidraw/%s/device/uevent", e->d_name);
        FILE *f = fopen(path, "r");
        if (!f)
            continue;
        size_t len = fread(uevent, 1, sizeof uevent - 1, f);
        fclose(f);
        uevent[len] = '\0';

        char upper[sizeof uevent];
        for (size_t i = 0; i <= len; i++)
            upper[i] = (char)toupper((unsigned char)uevent[i]);
        if (!strstr(upper, want))
            continue;

        int interface = 99;
        for (char *line = strtok(uevent, "\n"); line; line = strtok(NULL, "\n")) {
            if (strncmp(line, "HID_PHYS=", 9) != 0)
                continue;
            char *last = NULL;
            for (char *p = strstr(line, "input"); p; p = strstr(p + 1, "input"))
                last = p;
            if (last) {
                char *end;
                long v = strtol(last + 5, &end, 10);
                if (end != last + 5 && *end == '\0')
                    interface = (int)v;
            }
        }
        found[n].interface = interface;
        snprintf(found[n].dev, sizeof found[n].dev, "/dev/%.50s", e->d_name);
        n++;
    }
    closedir(dir);

    qsort(found, (size_t)n, sizeof found[0], compare_node);
    if (n > max)
        n = max;
    for (int i = 0; i < n; i++)
        snprintf(devs[i], 64, "%s", found[i].dev);
    return n;
}

void gamepad_init(gamepad_t *pad)
{
    memset(pad, 0, sizeof *pad);
    pad->fd = -1;
}

void gamepad_close(gamepad_t *pad)
{
    if (pad->fd >= 0)
        close(pad->fd);
    for (int i = 0; i < pad->n_keep; i++)
        close(pad->keep[i]);
    pad->fd = -1;
    pad->n_keep = 0;
    pad->report_len = 0;
}

int gamepad_open(gamepad_t *pad)
{
    char devs[GAMEPAD_MAX_NODES][64];
    int n = gamepad_find_receiver(devs, GAMEPAD_MAX_NODES);
    if (n == 0) {
        snprintf(pad->error, sizeof pad->error, "receiver %04x:%04x not found",
                 GAMEPAD_VID, GAMEPAD_PID);
        errno = ENODEV;
        return -1;
    }
    for (int i = 0; i < n; i++) {
        int fd = open(devs[i], O_RDONLY | O_NONBLOCK);
        if (fd < 0) {
            int saved = errno;
            snprintf(pad->error, sizeof pad->error, "%s: %s", devs[i], strerror(saved));
            gamepad_close(pad);
            errno = saved;
            return -1;
        }
        if (i == 0)
            pad->fd = fd;
        else
            pad->keep[pad->n_keep++] = fd;
    }
    snprintf(pad->device, sizeof pad->device, "%s", devs[0]);
    pad->report_len = 0;
    pad->last_time = now_s();
    pad->stop_down = false;     /* a press counts only if this connection saw it go down */
    return 0;
}

int gamepad_poll(gamepad_t *pad, double timeout_s)
{
    uint8_t data[GAMEPAD_REPORT_MAX];
    int r = wait_readable(pad->fd, timeout_s);
    int n = 0;

    while (r > 0 && n < GAMEPAD_MAX_READS) {
        ssize_t len = read(pad->fd, data, sizeof data);
        if (len < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
            break;
        if (len < 0) {
            snprintf(pad->error, sizeof pad->error, "%s: %s", pad->device, strerror(errno));
            return -1;
        }
        if (len == 0) {
            snprintf(pad->error, sizeof pad->error, "receiver closed");
            return -1;
        }
        if (len >= 7) {
            memcpy(pad->report, data, (size_t)len);
            pad->report_len = (size_t)len;
            pad->last_time = now_s();
            bool down = (gamepad_buttons(data, (size_t)len) & STOP_MASK) != 0;
            if (down != pad->stop_down) {
                if (!down)
                    pad->stop_clicks++;         /* released after a press */
                pad->stop_down = down;
            }
        }
        n++;
        r = wait_readable(pad->fd, 0);
    }
    if (r < 0 && errno != EINTR) {
        snprintf(pad->error, sizeof pad->error, "%s: %s", pad->device, strerror(errno));
        return -1;
    }

    /* drain the other interfaces so their buffers never fill up */
    for (int i = 0; i < pad->n_keep; i++)
        for (int k = 0; k < GAMEPAD_MAX_READS; k++)
            if (wait_readable(pad->keep[i], 0) <= 0 || read(pad->keep[i], data, sizeof data) <= 0)
                break;
    return 0;
}

bool gamepad_alive(const gamepad_t *pad)
{
    return pad->report_len > 0 && now_s() - pad->last_time < GAMEPAD_TIMEOUT_S;
}

/* ======================= background receiver ======================== */

static void default_say(const char *message)
{
    printf("%s\n", message);
    fflush(stdout);
}

__attribute__((format(printf, 2, 3)))
static void say(gamepad_receiver_t *rx, const char *fmt, ...)
{
    char text[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(text, sizeof text, fmt, ap);
    va_end(ap);
    rx->say(text);
}

int gamepad_receiver_init(gamepad_receiver_t *rx, const speed_limits_t *limits, gamepad_say_fn say_fn)
{
    memset(rx, 0, sizeof *rx);
    gamepad_init(&rx->pad);
    rx->say = say_fn ? say_fn : default_say;
    rx->limits = *limits;
    rx->wake[0] = rx->wake[1] = -1;
    if (pipe(rx->wake) < 0)
        return -1;
    if (pthread_mutex_init(&rx->lock, NULL) != 0) {
        close(rx->wake[0]);
        close(rx->wake[1]);
        rx->wake[0] = rx->wake[1] = -1;
        return -1;
    }
    return 0;
}

/* wait up to s seconds; true if close() asked the thread to end */
static bool wait_stop(gamepad_receiver_t *rx, double s)
{
    return wait_readable(rx->wake[0], s) > 0;
}

/* the ramped command -> store (call with the lock held) */
static void write_store(gamepad_receiver_t *rx)
{
    rx->store[CMD_VX] = rx->vx;
    rx->store[CMD_VY] = rx->vy;
    rx->store[CMD_WZ] = rx->wz;
    rx->store[CMD_PITCH] = 0.0;
    rx->store[CMD_ROLL] = 0.0;
}

static void zero(gamepad_receiver_t *rx)
{
    rx->vx = rx->vy = rx->wz = 0.0;
    rx->height = 0;
    write_store(rx);
}

/* a STOP_BUTTON click seen by the last poll -> stop_requested (lock held) */
static void take_stop(gamepad_receiver_t *rx)
{
    if (rx->pad.stop_clicks) {
        rx->pad.stop_clicks = 0;
        rx->stop_requested = true;
    }
}

/* open the receiver; true if open. told: the 'not found' message was already printed */
static bool connect_pad(gamepad_receiver_t *rx, bool told)
{
    pthread_mutex_lock(&rx->lock);
    int r = gamepad_open(&rx->pad);
    pthread_mutex_unlock(&rx->lock);
    if (r < 0) {
        if (!told)
            say(rx, "gamepad: %s, retrying every %g s (command 0)", rx->pad.error, GAMEPAD_RETRY_S);
        return false;
    }
    say(rx, "gamepad: reading %s", rx->pad.device);
    return true;
}

static void *receiver_loop(void *arg)
{
    gamepad_receiver_t *rx = arg;
    const double period = 1.0 / GAMEPAD_LOOP_HZ;
    const speed_limits_t *lim = &rx->limits;
    bool told = false;                          /* "not found" printed once, not every RETRY_S */
    double next_tick = now_s();

    while (!wait_stop(rx, 0)) {
        /* (re)connect */
        if (rx->pad.fd < 0) {
            if (!connect_pad(rx, told)) {
                told = true;
                pthread_mutex_lock(&rx->lock);
                zero(rx);
                pthread_mutex_unlock(&rx->lock);
                if (wait_stop(rx, GAMEPAD_RETRY_S))
                    break;
                next_tick = now_s();
                continue;
            }
            told = false;
        }

        /* one tick: wait, then read every report that came meanwhile (one wake-up per tick) */
        next_tick += period;
        double delay = next_tick - now_s();
        if (delay > 0) {
            if (wait_stop(rx, delay))
                break;
        } else if (delay < -period) {           /* fell behind: don't try to catch up */
            next_tick = now_s();
        }

        pthread_mutex_lock(&rx->lock);
        if (gamepad_poll(&rx->pad, 0) < 0) {
            take_stop(rx);                      /* a click read just before the unplug still counts */
            gamepad_close(&rx->pad);
            zero(rx);
            pthread_mutex_unlock(&rx->lock);
            say(rx, "gamepad: receiver disconnected (command 0)");
            continue;
        }
        take_stop(rx);

        /* targets from the sticks (zero if the receiver went quiet) */
        double t_vx = 0, t_vy = 0, t_wz = 0;
        rx->height = 0;
        if (gamepad_alive(&rx->pad)) {
            rx->height = GAMEPAD_SIGN_HEIGHT * gamepad_dpad_y(rx->pad.report, rx->pad.report_len);
            double ax[4];                       /* lx ly rx ry; right stick Y: free for later */
            gamepad_axes(rx->pad.report, rx->pad.report_len, ax);
            t_vx = GAMEPAD_SIGN_VX * -ax[1] * lim->vx;  /* stick up    -> +vx */
            t_vy = GAMEPAD_SIGN_VY * -ax[0] * DRIVE_MAX_VY;  /* stick left  -> +vy */
            t_wz = GAMEPAD_SIGN_WZ * -ax[2] * lim->wz;  /* stick left  -> +wz */
        }
        rx->vx = command_ramp(rx->vx, t_vx, lim->accel_vx, lim->decel_vx, period);
        rx->vy = command_ramp(rx->vy, t_vy, lim->accel_vx, lim->decel_vx, period);
        rx->wz = command_ramp(rx->wz, t_wz, lim->accel_wz, lim->accel_wz, period);
        write_store(rx);
        pthread_mutex_unlock(&rx->lock);
    }
    return NULL;
}

int gamepad_receiver_start(gamepad_receiver_t *rx)
{
    int r = pthread_create(&rx->thread, NULL, receiver_loop, rx);
    if (r != 0) {
        errno = r;
        return -1;
    }
    rx->running = true;
    return 0;
}

void gamepad_receiver_command(gamepad_receiver_t *rx, double out[CMD_COUNT])
{
    pthread_mutex_lock(&rx->lock);
    memcpy(out, rx->store, sizeof rx->store);
    pthread_mutex_unlock(&rx->lock);
}

int gamepad_receiver_height(gamepad_receiver_t *rx)
{
    pthread_mutex_lock(&rx->lock);
    int height = rx->pad.fd >= 0 && gamepad_alive(&rx->pad) ? rx->height : 0;
    pthread_mutex_unlock(&rx->lock);
    return height;
}

bool gamepad_receiver_alive(gamepad_receiver_t *rx)
{
    pthread_mutex_lock(&rx->lock);
    bool alive = rx->pad.fd >= 0 && gamepad_alive(&rx->pad);
    pthread_mutex_unlock(&rx->lock);
    return alive;
}

bool gamepad_receiver_stop_requested(gamepad_receiver_t *rx)
{
    pthread_mutex_lock(&rx->lock);
    bool stop = rx->stop_requested;
    pthread_mutex_unlock(&rx->lock);
    return stop;
}

void gamepad_receiver_clear_stop(gamepad_receiver_t *rx)
{
    pthread_mutex_lock(&rx->lock);
    rx->stop_requested = false;
    pthread_mutex_unlock(&rx->lock);
}

size_t gamepad_receiver_report(gamepad_receiver_t *rx, uint8_t *buf, size_t max)
{
    pthread_mutex_lock(&rx->lock);
    size_t len = rx->pad.report_len < max ? rx->pad.report_len : max;
    memcpy(buf, rx->pad.report, len);
    pthread_mutex_unlock(&rx->lock);
    return len;
}

void gamepad_receiver_describe(gamepad_receiver_t *rx, char *buf, size_t size)
{
    pthread_mutex_lock(&rx->lock);
    snprintf(buf, size,
             "gamepad %04x:%04x (%s), full stick vx +-%g m/s, wz +-%g rad/s, ramp %g m/s^2 (slowing %g) "
             "%g rad/s^2, %d Hz, lost after %g s, %s",
             GAMEPAD_VID, GAMEPAD_PID, rx->pad.device[0] ? rx->pad.device : "not open yet",
             rx->limits.vx, rx->limits.wz, rx->limits.accel_vx, rx->limits.decel_vx, rx->limits.accel_wz,
             GAMEPAD_LOOP_HZ, GAMEPAD_TIMEOUT_S,
             gamepad_stop_text());
    pthread_mutex_unlock(&rx->lock);
}

void gamepad_receiver_close(gamepad_receiver_t *rx)
{
    if (rx->running) {
        ssize_t w = write(rx->wake[1], "x", 1);     /* the pipe stays readable: every wait ends */
        (void)w;
        pthread_join(rx->thread, NULL);
        rx->running = false;
    }
    pthread_mutex_lock(&rx->lock);
    gamepad_close(&rx->pad);
    memset(rx->store, 0, sizeof rx->store);
    rx->vx = rx->vy = rx->wz = 0.0;
    rx->height = 0;
    pthread_mutex_unlock(&rx->lock);
    if (rx->wake[0] >= 0) {
        close(rx->wake[0]);
        close(rx->wake[1]);
        rx->wake[0] = rx->wake[1] = -1;
    }
    pthread_mutex_destroy(&rx->lock);
}
