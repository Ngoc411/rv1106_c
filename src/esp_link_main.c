/*
 * Command line for the ESP32 link (esp_link.h). C port of ESP_link.py's terminal part.
 *
 *     esp_link ping [raw]
 *     esp_link torque on
 *     esp_link get_feedback [n 1] [hz 1]
 *     esp_link send_action <left_hip> <right_hip> <left_knee> <right_knee> <left_wheel> <right_wheel>
 *     esp_link move_speed <left_hip> <right_hip> <left_knee> <right_knee> <left_wheel> <right_wheel> [speed DEG_S] [hz HZ]
 *     esp_link fold_down [angle]        # whole degrees, default ESP_FOLD_DOWN_ANGLE_DEG (175)
 *     esp_link fold_down_vel [angle] [speed DEG_S] [hz HZ]
 *     esp_link get_gains                # alias: getgains
 *     esp_link set_gains <joint> <kp> <kd>   # alias: setgains, setgain; joint 0..5 or name
 *     esp_link lock_eeprom              # alias: lockeeprom; 0x2F = 1 on all six motors
 *     esp_link unlock_eeprom            # alias: unlockeeprom; 0x2F = 0 (needed before an id change)
 *     esp_link                          # interactive prompt
 *
 *     esp_link help                     # all commands; esp_link <command> help: one command
 *
 * Options are plain words, each followed by its value if it has one; global options go before
 * the command: device DEV, baud N, quiet (don't print raw frames).
 *     esp_link quiet get_feedback n 300 hz 100
 *     esp_link device /dev/ttyS1 ping
 * Exit status: 0 ok, 1 error or no reply, 2 bad arguments, 130 interrupted (Ctrl+C).
 */
#define _GNU_SOURCE
#include "esp_link.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PROG "esp_link"

#define RC_OK          0
#define RC_FAIL        1
#define RC_USAGE       2
#define RC_INTERRUPTED 130

#define MAX_ARGS 32

/* ============================== args ================================ */

enum { OPT_RAW = 1, OPT_N = 2, OPT_HZ = 4, OPT_SPEED = 8 };

typedef struct {
    const char *typed;          /* command name as typed (may be an alias) */
    int npos;
    const char *pos[MAX_ARGS];
    bool raw;
    long n;
    double hz;
    double speed;
} args_t;

struct command;
typedef int (*command_fn)(esp_link_t *esp, const struct command *c, const args_t *a);

typedef struct command {
    const char *name;
    const char *aliases[3];
    int min_pos, max_pos;
    unsigned opts;
    double default_hz;
    const char *usage;          /* arguments, for usage lines */
    const char *help;
    command_fn func;
} command_t;

typedef struct {
    const char *device;
    int baud;
    bool quiet;
    bool help;
} globals_t;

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
    nanosleep(&ts, NULL);
}

static bool parse_long(const char *s, long *out)
{
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (end == s || errno == ERANGE)
        return false;
    while (isspace((unsigned char)*end))
        end++;
    if (*end)
        return false;
    *out = v;
    return true;
}

static bool parse_double(const char *s, double *out)
{
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (end == s || errno == ERANGE)
        return false;
    while (isspace((unsigned char)*end))
        end++;
    if (*end)
        return false;
    *out = v;
    return true;
}

static void print_command_usage(FILE *f, const command_t *c)
{
    fprintf(f, "usage: %s %s%s%s\n", PROG, c->name, c->usage[0] ? " " : "", c->usage);
}

static int usage_error(const command_t *c, const char *fmt, ...)
{
    va_list ap;
    if (c)
        print_command_usage(stderr, c);
    else
        fprintf(stderr, "usage: %s [device DEV] [baud N] [quiet] [command [args ...]]   (%s help: the list)\n",
                PROG, PROG);
    fprintf(stderr, "%s%s%s: error: ", PROG, c ? " " : "", c ? c->name : "");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    return RC_USAGE;
}

static void print_command_help(const command_t *c)
{
    print_command_usage(stdout, c);
    printf("\n%s\n", c->help);
    if (c->opts & OPT_RAW)
        printf("  raw          just dump every byte received for %g s\n", ESP_PING_TIMEOUT_MS / 1000.0);
    if (c->opts & OPT_N)
        printf("  n N          read N times (default 1)\n");
    if (c->opts & OPT_HZ)
        printf("  hz HZ        %s (default %g)\n",
               c->opts & OPT_N ? "reads per second when N > 1" : "feedback/action update rate",
               c->default_hz);
    if (c->opts & OPT_SPEED)
        printf("  speed DEG_S  maximum %s speed in deg/s (default %g)\n",
               strcmp(c->name, "fold_down_vel") == 0 ? "hip" : "leg", ESP_FOLD_DOWN_VEL_DEG_S);
}

/* Parse a command's arguments. Returns RC_OK, RC_USAGE, or -1 when help was shown. */
static int parse_command_args(const command_t *c, int argc, char **argv, args_t *a)
{
    memset(a, 0, sizeof *a);
    a->n = 1;
    a->hz = c->default_hz;
    a->speed = ESP_FOLD_DOWN_VEL_DEG_S;

    for (int i = 0; i < argc; i++) {
        const char *tok = argv[i];
        if (strcmp(tok, "help") == 0) {
            print_command_help(c);
            return -1;
        }
        if (strcmp(tok, "raw") == 0 && (c->opts & OPT_RAW)) {
            a->raw = true;
            continue;
        }
        bool is_n = strcmp(tok, "n") == 0 && (c->opts & OPT_N);
        bool is_hz = strcmp(tok, "hz") == 0 && (c->opts & OPT_HZ);
        bool is_speed = strcmp(tok, "speed") == 0 && (c->opts & OPT_SPEED);
        if (!is_n && !is_hz && !is_speed) {             /* not an option word: an argument */
            if (a->npos >= c->max_pos)
                return usage_error(c, "unexpected argument: %s", tok);
            a->pos[a->npos++] = tok;
            continue;
        }
        if (i + 1 >= argc)
            return usage_error(c, "%s needs a value", tok);
        const char *value = argv[++i];
        if (is_n) {
            if (!parse_long(value, &a->n))
                return usage_error(c, "n: not a whole number: '%s'", value);
        } else if (!parse_double(value, is_hz ? &a->hz : &a->speed)) {
            return usage_error(c, "%s: not a number: '%s'", tok, value);
        }
    }
    if (a->npos < c->min_pos)
        return usage_error(c, "missing arguments: %s", c->usage);
    return RC_OK;
}

/* positional i as an int; on failure prints a usage error */
static int pos_long(const command_t *c, const args_t *a, int i, const char *name, long *out)
{
    if (!parse_long(a->pos[i], out))
        return usage_error(c, "%s: not a whole number: '%s'", name, a->pos[i]);
    return RC_OK;
}

/* ============================= terminal ============================= */

static esp_link_t *g_esp;       /* for the SIGINT handler */

static void on_sigint(int sig)
{
    (void)sig;
    if (g_esp)
        esp_request_stop(g_esp);
}

/* Ctrl+C stops move_speed instead of killing the program; returns the old action */
static struct sigaction catch_sigint(esp_link_t *esp)
{
    struct sigaction sa, old;
    g_esp = esp;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;      /* no SA_RESTART: a sleep is cut short at once */
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, &old);
    return old;
}

static int report_error(esp_link_t *esp)
{
    printf("  error: %s\n", esp_last_error(esp));
    return RC_FAIL;
}

static void show_status(uint8_t flags)
{
    esp_status_t s = esp_decode_status(flags);
    printf("   ESP32   %s\n", s.esp_ok ? "ok" : "FAULT");
    printf("   torque  %s\n", s.torque ? "on" : "off");
    for (int i = 0; i < ESP_MOTOR_COUNT; i++)
        printf("   %-12s %s\n", ESP_MOTOR_NAMES[i], s.motors_ok[i] ? "ok" : "FAULT / no reply");
}

static const char *no_reply_text(const esp_link_t *esp, int timeout_ms)
{
    static char text[96];
    double waited = esp->last_wait_s < 0 ? 0 : esp->last_wait_s * 1000;
    snprintf(text, sizeof text, "no reply within %d ms (waited %.3f ms)", timeout_ms, waited);
    return text;
}

static void print_hex(const uint8_t *data, size_t len)
{
    for (size_t i = 0; i < len; i++)
        printf(i ? " %02X" : "%02X", data[i]);
}

static int cmd_ping(esp_link_t *esp, const command_t *c, const args_t *a)
{
    (void)c;
    if (a->raw) {
        /* raw debug: send ping, then dump every byte received for ESP_PING_TIMEOUT_MS, no frame checks */
        static uint8_t data[4096];
        uint8_t frame[5];
        size_t flen = esp_build_frame(frame, ESP_CMD_PING, NULL, 0);

        if (uart_flush_input(&esp->uart) < 0 || uart_send(&esp->uart, frame, flen, false) < 0) {
            printf("  error: %s: %s\n", esp->uart.device, strerror(errno));
            return RC_FAIL;
        }
        double sent_at = now_s();
        ssize_t first = uart_read(&esp->uart, data, 1, ESP_PING_TIMEOUT_MS);
        double first_ms = (now_s() - sent_at) * 1000;
        ssize_t rest = 0;
        if (first > 0) {
            double left = ESP_PING_TIMEOUT_MS - first_ms;
            rest = uart_read(&esp->uart, data + 1, sizeof data - 1, left > 0 ? (int)ceil(left) : 0);
        }
        if (first < 0 || rest < 0) {
            printf("  error: %s: %s\n", esp->uart.device, strerror(errno));
            return RC_FAIL;
        }
        size_t len = (size_t)(first + rest);

        printf("-> ping tx [%zu] ", flen);
        print_hex(frame, flen);
        printf("\n-> ping rx [%zu] ", len);
        if (len)
            print_hex(data, len);
        else
            printf("nothing");
        printf("\n");
        if (first > 0)
            printf("-> first byte %.3f ms after send\n", first_ms);
        return len ? RC_OK : RC_FAIL;
    }

    uint8_t flags;
    int r = esp_ping(esp, &flags, ESP_TIMEOUT_DEFAULT);
    if (r == ESP_ERR_NO_REPLY) {
        printf("-> ping: %s\n", no_reply_text(esp, ESP_PING_TIMEOUT_MS));
        return RC_FAIL;
    }
    if (r != ESP_OK)
        return report_error(esp);
    printf("-> ping: reply %.3f ms after send, STATUS_FLAGS 0x%02X\n", esp_last_delay_ms(esp), flags);
    show_status(flags);
    return RC_OK;
}

static int cmd_torque(esp_link_t *esp, const command_t *c, const args_t *a)
{
    const char *state = a->pos[0];
    if (strcmp(state, "on") != 0 && strcmp(state, "off") != 0)
        return usage_error(c, "state must be on or off, not '%s'", state);
    if (esp_torque(esp, strcmp(state, "on") == 0) != ESP_OK)
        return report_error(esp);
    printf("-> torque %s sent (no reply; check with ping)\n", state);
    return RC_OK;
}

static int compare_double(const void *x, const void *y)
{
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

static int cmd_get_feedback(esp_link_t *esp, const command_t *c, const args_t *a)
{
    if (a->n > 1 && !(a->hz > 0))
        return usage_error(c, "hz must be positive");

    double *delays = NULL;                              /* ms, one per reply */
    if (a->n > 1) {
        delays = malloc((size_t)a->n * sizeof *delays);
        if (!delays) {
            printf("  error: out of memory for n %ld\n", a->n);
            return RC_FAIL;
        }
    }
    long replies = 0;
    int rc = RC_OK;

    for (long n = 0; n < a->n; n++) {
        if (n)
            sleep_s(1.0 / a->hz);
        int16_t fb[ESP_FEEDBACK_COUNT];
        int r = esp_get_feedback(esp, fb, ESP_TIMEOUT_DEFAULT);
        if (r == ESP_ERR_NO_REPLY) {
            printf("-> get_feedback: %s\n", no_reply_text(esp, ESP_FEEDBACK_TIMEOUT_MS));
            continue;
        }
        if (r != ESP_OK) {
            rc = report_error(esp);
            break;
        }
        double ms = esp_last_delay_ms(esp);
        if (delays)
            delays[replies] = ms;
        replies++;
        printf("-> get_feedback: reply %.3f ms after send, raw:", ms);
        for (int i = 0; i < ESP_FEEDBACK_COUNT; i++)
            printf(" %d", fb[i]);
        printf("\n");
        if (a->n == 1)
            for (int i = 0; i < ESP_FEEDBACK_COUNT; i++)
                printf("   %-21s %6d\n", ESP_FEEDBACK_NAMES[i], fb[i]);
    }

    if (a->n > 1 && rc == RC_OK) {
        if (replies) {
            qsort(delays, (size_t)replies, sizeof *delays, compare_double);
            double sum = 0;
            for (long i = 0; i < replies; i++)
                sum += delays[i];
            printf("-> %ld requests, %ld replies, %ld lost; reply delay min %.3f / mean %.3f / "
                   "p50 %.3f / max %.3f ms\n",
                   a->n, replies, a->n - replies, delays[0], sum / replies,
                   delays[replies / 2], delays[replies - 1]);
        } else {
            printf("-> %ld requests, no reply\n", a->n);
        }
    }
    free(delays);
    if (rc == RC_OK && a->n > 0 && replies == 0)
        rc = RC_FAIL;
    return rc;
}

/* the six action values from the positionals; RC_OK or a usage error */
static int action_args(const command_t *c, const args_t *a, long out[ESP_ACTION_COUNT])
{
    for (int i = 0; i < ESP_ACTION_COUNT; i++) {
        int r = pos_long(c, a, i, ESP_ACTION_NAMES[i], &out[i]);
        if (r != RC_OK)
            return r;
    }
    return RC_OK;
}

static int cmd_send_action(esp_link_t *esp, const command_t *c, const args_t *a)
{
    long v[ESP_ACTION_COUNT];
    int16_t values[ESP_ACTION_COUNT];
    int r = action_args(c, a, v);
    if (r != RC_OK)
        return r;
    for (int i = 0; i < ESP_ACTION_COUNT; i++) {
        if (v[i] < -32768 || v[i] > 32767) {
            printf("  error: %s = %ld out of int16 range\n", ESP_ACTION_NAMES[i], v[i]);
            return RC_FAIL;
        }
        values[i] = (int16_t)v[i];
    }
    if (esp_send_action(esp, values) != ESP_OK)
        return report_error(esp);
    printf("-> send_action:");
    for (int i = 0; i < ESP_ACTION_COUNT; i++)
        printf("%s%s=%d", i ? "  " : " ", ESP_ACTION_NAMES[i], values[i]);
    printf("\n");
    return RC_OK;
}

/* run move_speed with Ctrl+C caught; RC_INTERRUPTED if it was stopped */
static int run_move(esp_link_t *esp, const double values[ESP_ACTION_COUNT], double speed,
                    double hz, const char *name, const char *stopped_text, const char *done_text)
{
    struct sigaction old = catch_sigint(esp);
    int r = esp_move_speed(esp, values, speed, hz, ESP_FOLD_DOWN_TOL_DEG);
    sigaction(SIGINT, &old, NULL);

    if (r == ESP_ERR_INTERRUPTED) {
        printf("\n-> %s interrupted; %s\n", name, stopped_text);
        return RC_INTERRUPTED;
    }
    if (r != ESP_OK)
        return report_error(esp);
    printf("-> %s\n", done_text);
    return RC_OK;
}

static int cmd_move_speed(esp_link_t *esp, const command_t *c, const args_t *a)
{
    long v[ESP_ACTION_COUNT];
    double values[ESP_ACTION_COUNT];
    int r = action_args(c, a, v);
    if (r != RC_OK)
        return r;
    for (int i = 0; i < ESP_ACTION_COUNT; i++)
        values[i] = (double)v[i];
    printf("-> move_speed at max %.1f deg/s; Ctrl+C to stop\n", a->speed);
    fflush(stdout);
    return run_move(esp, values, a->speed, a->hz, "move_speed",
                    "last position action remains active", "move_speed targets reached");
}

static int cmd_fold_down(esp_link_t *esp, const command_t *c, const args_t *a)
{
    long angle = ESP_FOLD_DOWN_ANGLE_DEG;
    if (a->npos > 0) {
        int r = pos_long(c, a, 0, "angle", &angle);
        if (r != RC_OK)
            return r;
    }
    if (esp_fold_down(esp, angle) != ESP_OK)
        return report_error(esp);
    printf("-> fold_down %ld deg sent (no reply)\n", angle);
    return RC_OK;
}

static int cmd_fold_down_vel(esp_link_t *esp, const command_t *c, const args_t *a)
{
    long angle = ESP_FOLD_DOWN_ANGLE_DEG;
    if (a->npos > 0) {
        int r = pos_long(c, a, 0, "angle", &angle);
        if (r != RC_OK)
            return r;
    }
    double values[ESP_ACTION_COUNT] = {
        -angle * ESP_COUNTS_PER_TURN / 360.0, angle * ESP_COUNTS_PER_TURN / 360.0,
        ESP_HOLD, ESP_HOLD, 0, 0,
    };
    printf("-> fold_down_vel toward %ld deg at max %.1f deg/s; Ctrl+C to stop\n", angle, a->speed);
    fflush(stdout);
    return run_move(esp, values, a->speed, a->hz, "fold_down_vel",
                    "holding last commanded hip positions", "fold_down_vel target reached");
}

static int cmd_get_gains(esp_link_t *esp, const command_t *c, const args_t *a)
{
    (void)c;
    (void)a;
    esp_gains_t gains[ESP_GAIN_COUNT];
    int r = esp_get_gains(esp, gains, ESP_TIMEOUT_DEFAULT);
    if (r == ESP_ERR_NO_REPLY) {
        printf("-> get_gains: %s\n", no_reply_text(esp, ESP_GAINS_TIMEOUT_MS));
        return RC_FAIL;
    }
    if (r != ESP_OK)
        return report_error(esp);
    printf("-> get_gains: reply %.3f ms after send\n", esp_last_delay_ms(esp));
    printf("   %-2s %-12s %6s %6s\n", "#", "joint", "kp", "kd");
    for (int i = 0; i < ESP_GAIN_COUNT; i++)
        printf("   %-2d %-12s %6u %6u\n", i, ESP_GAIN_NAMES[i], gains[i].kp, gains[i].kd);
    return RC_OK;
}

static int cmd_set_gains(esp_link_t *esp, const command_t *c, const args_t *a)
{
    long kp, kd;
    int r = pos_long(c, a, 1, "kp", &kp);
    if (r == RC_OK)
        r = pos_long(c, a, 2, "kd", &kd);
    if (r != RC_OK)
        return r;

    int joint = esp_joint_index(a->pos[0]);
    if (joint < 0) {
        printf("  error: joint must be 0..%d or one of ", ESP_GAIN_COUNT - 1);
        for (int i = 0; i < ESP_GAIN_COUNT; i++)
            printf("%s%s", i ? ", " : "", ESP_GAIN_NAMES[i]);
        printf(", not '%s'\n", a->pos[0]);
        return RC_FAIL;
    }
    if (esp_set_gains(esp, joint, kp, kd) != ESP_OK)
        return report_error(esp);
    printf("-> set_gains %s kp=%ld kd=%ld sent (no reply; check with get_gains)\n",
           ESP_GAIN_NAMES[joint], kp, kd);
    return RC_OK;
}

static int cmd_eeprom_lock(esp_link_t *esp, const command_t *c, const args_t *a)
{
    bool locked = strcmp(c->name, "lock_eeprom") == 0;
    const char *word = locked ? "locked" : "unlocked";
    bool done[ESP_ACTION_COUNT];

    int r = esp_set_eeprom_lock(esp, locked, done, ESP_TIMEOUT_DEFAULT);
    if (r == ESP_ERR_NO_REPLY) {
        printf("-> %s: %s; firmware with LOCK_EEPROM / UNLOCK_EEPROM (0x0B / 0x0C)?\n",
               a->typed, no_reply_text(esp, ESP_EEPROM_LOCK_TIMEOUT_MS));
        return RC_FAIL;
    }
    if (r != ESP_OK)
        return report_error(esp);

    int count = 0;
    for (int i = 0; i < ESP_ACTION_COUNT; i++)
        count += done[i];
    printf("-> %s: reply %.3f ms after send, %d/%d motors %s\n",
           a->typed, esp_last_delay_ms(esp), count, ESP_ACTION_COUNT, word);
    for (int i = 0; i < ESP_ACTION_COUNT; i++) {
        if (done[i])
            printf("   %-12s %s\n", ESP_ACTION_NAMES[i], word);
        else
            printf("   %-12s NOT %s (no answer, or reads back otherwise)\n", ESP_ACTION_NAMES[i], word);
    }
    return count == ESP_ACTION_COUNT ? RC_OK : RC_FAIL;
}

#define ACTION_ARGS "left_hip right_hip left_knee right_knee left_wheel right_wheel"

static const command_t COMMANDS[] = {
    {"ping", {NULL}, 0, 0, OPT_RAW, 0, "[raw]",
     "0x01: ESP32, torque and motor status", cmd_ping},
    {"torque", {NULL}, 1, 1, 0, 0, "on|off",
     "0x02: torque on|off for all motors", cmd_torque},
    {"get_feedback", {NULL}, 0, 0, OPT_N | OPT_HZ, 1.0, "[n N] [hz HZ]",
     "0x03: 4 pos + 6 vel (raw int16)", cmd_get_feedback},
    {"send_action", {NULL}, 6, 6, 0, 0, ACTION_ARGS,
     "0x04: 6 int16, no reply", cmd_send_action},
    {"move_speed", {NULL}, 6, 6, OPT_SPEED | OPT_HZ, ESP_FOLD_DOWN_VEL_HZ,
     ACTION_ARGS " [speed DEG_S] [hz HZ]",
     "send_action targets with feedback-controlled leg speed", cmd_move_speed},
    {"fold_down", {NULL}, 0, 1, 0, 0, "[angle]",
     "0x05: fold down to <angle> whole deg (right +, left -), no reply", cmd_fold_down},
    {"fold_down_vel", {NULL}, 0, 1, OPT_SPEED | OPT_HZ, ESP_FOLD_DOWN_VEL_HZ,
     "[angle] [speed DEG_S] [hz HZ]",
     "feedback-controlled fold down using send_action", cmd_fold_down_vel},
    {"get_gains", {"getgains"}, 0, 0, 0, 0, "",
     "0x06: kp kd of all 6 motors", cmd_get_gains},
    {"set_gains", {"setgains", "setgain"}, 3, 3, 0, 0, "joint kp kd",
     "0x07: kp kd of one motor (raw uint16, 0.001 units), no reply; "
     "joint 0..5 or name: left_hip, right_hip, left_knee, right_knee, left_wheel, right_wheel",
     cmd_set_gains},
    {"lock_eeprom", {"lockeeprom"}, 0, 0, 0, 0, "",
     "0x0B: 0x2F = 1 on all motors: their EEPROM (id, baud, reply level) can't be written",
     cmd_eeprom_lock},
    {"unlock_eeprom", {"unlockeeprom"}, 0, 0, 0, 0, "",
     "0x0C: 0x2F = 0 on all motors: EEPROM writes (e.g. an id change) allowed again",
     cmd_eeprom_lock},
};
static const size_t N_COMMANDS = sizeof COMMANDS / sizeof COMMANDS[0];

static void print_help(void)
{
    printf("usage: %s [device DEV] [baud N] [quiet] [command [args ...]]\n\n", PROG);
    printf("Send commands to the ESP32 over UART. With no command, opens a prompt.\n\n");
    printf("commands:\n");
    for (size_t i = 0; i < N_COMMANDS; i++) {
        const command_t *c = &COMMANDS[i];
        char head[160];
        snprintf(head, sizeof head, "%s%s%s", c->name, c->usage[0] ? " " : "", c->usage);
        printf("  %s\n      %s", head, c->help);
        if (c->aliases[0]) {
            printf(" (alias:");
            for (int k = 0; k < 3 && c->aliases[k]; k++)
                printf(" %s", c->aliases[k]);
            printf(")");
        }
        printf("\n");
    }
    printf("\noptions (before the command):\n");
    printf("  device DEV   default %s\n", UART_DEFAULT_DEVICE);
    printf("  baud N       default %d\n", UART_DEFAULT_BAUDRATE);
    printf("  quiet        don't print raw frames\n");
    printf("  help         this list; %s <command> help: one command\n\n", PROG);
    printf("values are raw int16; units are set by the ESP32 firmware\n");
}

static const command_t *find_command(const char *name)
{
    for (size_t i = 0; i < N_COMMANDS; i++) {
        const command_t *c = &COMMANDS[i];
        if (strcmp(name, c->name) == 0)
            return c;
        for (int k = 0; k < 3 && c->aliases[k]; k++)
            if (strcmp(name, c->aliases[k]) == 0)
                return c;
    }
    return NULL;
}

/* ============================== main ================================ */

/* Global options up to the command. *next = index of the command (argc if none).
 * Returns RC_OK or RC_USAGE. */
static int parse_globals(int argc, char **argv, globals_t *g, int *next)
{
    int i = 0;
    for (; i < argc; i++) {
        const char *tok = argv[i];
        if (strcmp(tok, "help") == 0) {
            g->help = true;
        } else if (strcmp(tok, "quiet") == 0) {
            g->quiet = true;
        } else if (strcmp(tok, "device") == 0) {
            if (++i >= argc)
                return usage_error(NULL, "device needs a value");
            g->device = argv[i];
        } else if (strcmp(tok, "baud") == 0) {
            if (++i >= argc)
                return usage_error(NULL, "baud needs a value");
            long baud;
            if (!parse_long(argv[i], &baud) || baud <= 0 || baud > 0x7FFFFFFF)
                return usage_error(NULL, "baud: not a valid number: '%s'", argv[i]);
            g->baud = (int)baud;
        } else {
            break;                                      /* the command */
        }
    }
    *next = i;
    return RC_OK;
}

static int run_command(esp_link_t *esp, int argc, char **argv)
{
    const command_t *c = find_command(argv[0]);
    if (!c) {
        return usage_error(NULL, "unknown command '%s'", argv[0]);
    }
    args_t a;
    int r = parse_command_args(c, argc - 1, argv + 1, &a);
    if (r < 0)
        return RC_OK;                                   /* help shown */
    if (r != RC_OK)
        return r;
    a.typed = argv[0];
    r = c->func(esp, c, &a);
    fflush(stdout);
    return r;
}

/* shlex-like split: whitespace, 'single', "double" quotes, backslash escapes.
 * Writes the words into line itself. Returns the count, or -1 on an open quote. */
static int split_line(char *line, char **argv, int max)
{
    int argc = 0;
    char *src = line, *dst = line;

    for (;;) {
        while (isspace((unsigned char)*src))
            src++;
        if (!*src)
            return argc;
        if (argc >= max)
            return argc;
        argv[argc++] = dst;
        char quote = 0;
        while (*src && (quote || !isspace((unsigned char)*src))) {
            char ch = *src++;
            if (quote) {
                if (ch == quote)
                    quote = 0;
                else if (ch == '\\' && quote == '"' && (*src == '"' || *src == '\\'))
                    *dst++ = *src++;
                else
                    *dst++ = ch;
            } else if (ch == '\'' || ch == '"') {
                quote = ch;
            } else if (ch == '\\' && *src) {
                *dst++ = *src++;
            } else {
                *dst++ = ch;
            }
        }
        if (quote)
            return -1;
        if (*src)
            src++;
        *dst++ = '\0';
    }
}

static int interactive(esp_link_t *esp)
{
    char line[1024];
    char *argv[MAX_ARGS];

    print_help();
    printf("\ntype a command (e.g. ping), 'help', or 'q' to quit\n");
    for (;;) {
        printf("> ");
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) {
            printf("\n");
            return RC_OK;
        }
        int argc = split_line(line, argv, MAX_ARGS);
        if (argc < 0) {
            printf("  error: no closing quotation\n");
            continue;
        }
        if (argc == 0)
            continue;
        if (argc == 1 && (strcmp(argv[0], "q") == 0 || strcmp(argv[0], "quit") == 0 ||
                          strcmp(argv[0], "exit") == 0))
            return RC_OK;
        if (argc == 1 && strcmp(argv[0], "help") == 0) {
            print_help();
            continue;
        }

        /* global options are accepted, as in the Python prompt, but change nothing here */
        globals_t g = {0};
        int next;
        if (parse_globals(argc, argv, &g, &next) != RC_OK)
            continue;
        if (g.help) {
            print_help();
            continue;
        }
        if (next >= argc) {
            printf("  error: no command; type help\n");
            continue;
        }
        if (run_command(esp, argc - next, argv + next) == RC_INTERRUPTED)
            return RC_INTERRUPTED;          /* Ctrl+C ends the program, as in ESP_link.py */
    }
}

int main(int argc, char **argv)
{
    globals_t g = {UART_DEFAULT_DEVICE, UART_DEFAULT_BAUDRATE, false, false};
    int next;
    int rc = parse_globals(argc - 1, argv + 1, &g, &next);
    if (rc != RC_OK)
        return rc;
    if (g.help) {
        print_help();
        return RC_OK;
    }
    next += 1;                              /* index into argv */

    /* line-buffer stdout so output shows up promptly when piped */
    setvbuf(stdout, NULL, _IOLBF, 0);

    esp_link_t esp;
    esp_init(&esp, g.device, g.baud, !g.quiet);
    if (esp_open(&esp) != ESP_OK) {
        fprintf(stderr, "error: %s\n", esp_last_error(&esp));
        return RC_FAIL;
    }

    if (next >= argc) {
        printf("Opened %s @ %d baud, 8N1\n", g.device, g.baud);
        rc = interactive(&esp);
    } else {
        rc = run_command(&esp, argc - next, argv + next);
    }
    esp_close(&esp);
    return rc;
}
