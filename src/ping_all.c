/*
 * Scan the ESP32's two motor buses for motor ids: pings every id 0..253 on UART1 (right leg)
 * and UART2 (left leg) through the ESP32 (esp_link.h esp_ping_id, RV command 0x0A PING_ID),
 * then lists the ids that answered. C port of ping_all.py.
 *
 * - Needs ESP32 firmware with PING_ID (rv_link.cpp, 0x0A). With older firmware the ESP32 still
 *   answers ping (0x01) but not PING_ID, and this tool stops and says so.
 * - Read only: it only pings, nothing is written to any motor. Torque stays as it is.
 * - Ids 254 (0xFE, the broadcast id: every motor would answer at once) and 255 (0xFF, the frame
 *   header) can't be pinged one at a time, so the scan stops at 253.
 * - Each id with no motor costs the ESP32's 20 ms ping timeout: about 5-6 s per bus.
 *   Meanwhile the ESP32 reads its six joints less often, so don't run it while a policy runs
 *   (the runners also hold /dev/ttyS2).
 *
 *     ping_all                         both buses, ids 0..253
 *     ping_all bus 2                   UART2 (left leg) only (bus 1 2 = both)
 *     ping_all ids 1-10,20             only these ids
 *     ping_all device /dev/ttyS2 baud 921600
 *     ping_all help
 * Ctrl+C stops the scan and prints the results so far.
 */
#define _GNU_SOURCE
#include "esp_link.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define RETRIES 2               /* extra tries for an id when the ESP32 itself gives no reply */
#define N_IDS (ESP_MAX_MOTOR_ID + 1)
#define N_BUSES 2

/* one id's scan result */
enum { NOT_SCANNED = -2, NO_ESP_REPLY = -1 };   /* else the ping_id result 0..3 */

typedef struct {
    int result[N_IDS];          /* NOT_SCANNED, NO_ESP_REPLY, or 0 no reply / 1 ok / 2 bad reply / 3 bus error */
    uint8_t status[N_IDS];      /* the motor's error flags (result 1) */
    int scanned;
} bus_scan_t;

static volatile sig_atomic_t stop;

static void on_sigint(int sig)
{
    (void)sig;
    stop = 1;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* "0-253" or "1,2,3,10-20" (decimal or 0x..) -> want[id] = true. NULL, or the bad part. */
static const char *parse_ids(const char *text, bool want[N_IDS], char *err, size_t errlen)
{
    char buf[512];
    snprintf(buf, sizeof buf, "%s", text);
    memset(want, 0, N_IDS * sizeof want[0]);
    int count = 0;
    for (char *part = strtok(buf, ","); part; part = strtok(NULL, ",")) {
        while (*part == ' ')
            part++;
        if (!*part)
            continue;
        char *end;
        errno = 0;
        long lo = strtol(part, &end, 0), hi = lo;
        if (end == part || errno) {
            snprintf(err, errlen, "bad id or range: '%s'", part);
            return err;
        }
        if (*end == '-') {
            char *start = end + 1;
            hi = strtol(start, &end, 0);
            if (end == start || errno) {
                snprintf(err, errlen, "bad id or range: '%s'", part);
                return err;
            }
        }
        while (*end == ' ')
            end++;
        if (*end) {
            snprintf(err, errlen, "bad id or range: '%s'", part);
            return err;
        }
        if (!(0 <= lo && lo <= hi && hi <= ESP_MAX_MOTOR_ID)) {
            snprintf(err, errlen, "'%s': ids must be 0..%d (254 = broadcast and 255 can't be pinged)",
                     part, ESP_MAX_MOTOR_ID);
            return err;
        }
        for (long i = lo; i <= hi; i++) {
            count += !want[i];
            want[i] = true;
        }
    }
    if (count == 0) {
        snprintf(err, errlen, "no ids in '%s'", text);
        return err;
    }
    return NULL;
}

/* ids where pick[id] -> "0-2, 5, 7-8" */
static const char *ranges(const bool pick[N_IDS])
{
    static char text[1024];
    size_t len = 0;
    text[0] = '\0';
    for (int i = 0; i < N_IDS; i++) {
        if (!pick[i])
            continue;
        int j = i;
        while (j + 1 < N_IDS && pick[j + 1])
            j++;
        len += snprintf(text + len, sizeof text - len, "%s", len ? ", " : "");
        if (i == j)
            len += snprintf(text + len, sizeof text - len, "%d", i);
        else
            len += snprintf(text + len, sizeof text - len, "%d-%d", i, j);
        if (len >= sizeof text - 16)
            break;
        i = j;
    }
    return text;
}

static const char *label(int motor_id)
{
    static char text[24];
    const char *name = motor_id == ESP_WHEEL_ID ? "wheel" : motor_id == ESP_KNEE_ID ? "knee"
                     : motor_id == ESP_HIP_ID ? "hip" : NULL;   /* config.hpp's ids, for labels */
    if (name)
        snprintf(text, sizeof text, "%d (%s)", motor_id, name);
    else
        snprintf(text, sizeof text, "%d", motor_id);
    return text;
}

/* esp_ping_id with RETRIES extra tries when the ESP32 does not answer.
 * ESP_OK, ESP_ERR_NO_REPLY if it never does, or another error (stops the scan). */
static int ping_retry(esp_link_t *esp, int bus, int motor_id, uint8_t *result, uint8_t *status)
{
    int r = ESP_ERR_NO_REPLY;
    for (int k = 0; k < 1 + RETRIES && !stop; k++) {
        r = esp_ping_id(esp, bus, motor_id, result, status, ESP_TIMEOUT_DEFAULT);
        if (r != ESP_ERR_NO_REPLY)
            return r;
    }
    return r;
}

/* Ping each wanted id on one bus into scan (filled as it goes, so a Ctrl+C keeps what was
 * scanned). Returns ESP_OK, or the error that stopped it. */
static int scan_bus(esp_link_t *esp, int bus, const bool want[N_IDS], int n_want, bus_scan_t *scan)
{
    const char *name = esp_bus_name(bus);
    double start = now_s();
    int n = 0, rc = ESP_OK;
    for (int id = 0; id < N_IDS && !stop; id++) {
        if (!want[id])
            continue;
        uint8_t result = 0, status = 0;
        int r = ping_retry(esp, bus, id, &result, &status);
        if (stop)
            break;                              /* this id was cut short: not counted */
        if (r != ESP_OK && r != ESP_ERR_NO_REPLY) {
            rc = r;
            break;
        }
        n++;
        scan->result[id] = r == ESP_OK ? result : NO_ESP_REPLY;
        scan->status[id] = status;
        scan->scanned++;
        if (r == ESP_OK && result == 1)
            printf("\r  %s: id %-12s answered, status 0x%02X%s%10s\n", name, label(id), status,
                   status == 0 ? "" : " (error flags)", "");
        printf("\r  %s: id %3d  (%d/%d)", name, id, n, n_want);
        fflush(stdout);
    }
    printf("\r%60s\r", "");
    printf("  %s: %d ids in %.1f s\n", name, scan->scanned, now_s() - start);
    return rc;
}

static void summary(int bus, const bus_scan_t *scan)
{
    bool bad[N_IDS] = {0}, err[N_IDS] = {0}, lost[N_IDS] = {0};
    bool any_bad = false, any_err = false, any_lost = false;
    int ok = 0;
    for (int i = 0; i < N_IDS; i++) {
        int r = scan->result[i];
        ok += r == 1;
        if (r == 2)
            any_bad = bad[i] = true;
        if (r == 3)
            any_err = err[i] = true;
        if (r == NO_ESP_REPLY)
            any_lost = lost[i] = true;
    }
    printf("%s:\n", esp_bus_name(bus));
    if (ok) {
        printf("  %d id(s) answered: ", ok);
        int k = 0;
        for (int i = 0; i < N_IDS; i++) {
            if (scan->result[i] != 1)
                continue;
            printf("%s%s", k++ ? ", " : "", label(i));
            if (scan->status[i])
                printf(" status 0x%02X", scan->status[i]);
        }
        printf("\n");
    } else {
        printf("  no id answered\n");
    }
    if (any_bad)
        printf("  %s at id(s): %s\n", ESP_PING_ID_RESULTS[2], ranges(bad));
    if (any_err)
        printf("  %s at id(s): %s\n", ESP_PING_ID_RESULTS[3], ranges(err));
    if (any_lost)
        printf("  the ESP32 did not answer for id(s): %s\n", ranges(lost));
}

static void usage(FILE *f)
{
    fprintf(f, "usage: ping_all [bus 1|2 ...] [ids LIST] [device DEV] [baud N]   (ping_all help: more)\n");
}

static void help(void)
{
    usage(stdout);
    printf("\nPing motor ids 0..%d on the ESP32's UART1 and UART2 motor buses and list the ids that\n"
           "answer (ESP32 command 0x0A PING_ID, read only).\n\n"
           "  bus 1|2 ...   1 = UART1 (right leg), 2 = UART2 (left leg); default both (bus 1 2)\n"
           "  ids LIST      ids to ping, e.g. 1-10,20 (default 0-%d)\n"
           "  device DEV    default %s\n"
           "  baud N        default %d\n",
           ESP_MAX_MOTOR_ID, ESP_MAX_MOTOR_ID, UART_DEFAULT_DEVICE, UART_DEFAULT_BAUDRATE);
}

static int arg_error(const char *message)
{
    usage(stderr);
    fprintf(stderr, "ping_all: error: %s\n", message);
    return 2;
}

int main(int argc, char **argv)
{
    const char *device = UART_DEFAULT_DEVICE;
    int baud = UART_DEFAULT_BAUDRATE;
    bool use_bus[N_BUSES + 1] = {false, true, true};    /* index = bus number */
    bool want[N_IDS];
    char err[160];
    for (int i = 0; i < N_IDS; i++)
        want[i] = true;

    for (int i = 1; i < argc; i++) {
        const char *w = argv[i];
        if (!strcmp(w, "help")) {
            help();
            return 0;
        } else if (!strcmp(w, "bus")) {
            bool any = false;
            use_bus[1] = use_bus[2] = false;
            while (i + 1 < argc && (!strcmp(argv[i + 1], "1") || !strcmp(argv[i + 1], "2"))) {
                use_bus[argv[++i][0] - '0'] = true;
                any = true;
            }
            if (!any)
                return arg_error("bus needs 1 and/or 2");
        } else if (!strcmp(w, "ids")) {
            if (i + 1 >= argc)
                return arg_error("ids needs a value, e.g. 1-10,20");
            if (parse_ids(argv[++i], want, err, sizeof err))
                return arg_error(err);
        } else if (!strcmp(w, "device")) {
            if (i + 1 >= argc)
                return arg_error("device needs a value");
            device = argv[++i];
        } else if (!strcmp(w, "baud")) {
            char *end;
            if (i + 1 >= argc)
                return arg_error("baud needs a value");
            long v = strtol(argv[++i], &end, 10);
            if (*end || v <= 0 || v > 0x7FFFFFFF)
                return arg_error("baud: not a valid number");
            baud = (int)v;
        } else {
            snprintf(err, sizeof err, "unknown option '%s'", w);
            return arg_error(err);
        }
    }

    int buses[N_BUSES], n_buses = 0, n_want = 0, first_id = -1;
    for (int b = 1; b <= N_BUSES; b++)
        if (use_bus[b])
            buses[n_buses++] = b;
    for (int i = 0; i < N_IDS; i++)
        if (want[i]) {
            n_want++;
            if (first_id < 0)
                first_id = i;
        }

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;                  /* Ctrl+C: stop the scan, keep the results */
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);

    esp_link_t esp;
    esp_init(&esp, device, baud, false);
    if (esp_open(&esp) != ESP_OK) {
        fprintf(stderr, "error: %s\n", esp_last_error(&esp));
        return 1;
    }

    uint8_t flags;
    int r = esp_ping(&esp, &flags, ESP_TIMEOUT_DEFAULT);
    if (r != ESP_OK) {
        if (r == ESP_ERR_NO_REPLY)
            printf("ESP32 does not answer ping on %s. Check the link, and that no other program "
                   "(a runner, rb_runtime) uses the port.\n", device);
        else
            printf("error: %s\n", esp_last_error(&esp));
        esp_close(&esp);
        return 1;
    }
    printf("ESP32 on %s: ping ok, torque %s\n", device, esp_decode_status(flags).torque ? "on" : "off");

    uint8_t result, status;
    r = ping_retry(&esp, buses[0], first_id, &result, &status);
    if (r != ESP_OK) {
        if (r == ESP_ERR_NO_REPLY && !stop)
            printf("The ESP32 answers ping (0x01) but not PING_ID (0x0A): flash the ESP32 firmware "
                   "with PING_ID (rv_link.cpp handle_ping_id).\n");
        else if (!stop)
            printf("error: %s\n", esp_last_error(&esp));
        esp_close(&esp);
        return 1;
    }

    printf("Pinging %d id(s) (%s) on ", n_want, ranges(want));
    for (int k = 0; k < n_buses; k++)
        printf("%s%s", k ? " and " : "", esp_bus_name(buses[k]));
    printf("...\n");

    static bus_scan_t scans[N_BUSES];
    int n_scanned = 0, rc = 0;
    for (int k = 0; k < n_buses && !stop; k++) {
        for (int i = 0; i < N_IDS; i++)
            scans[k].result[i] = NOT_SCANNED;
        scans[k].scanned = 0;
        n_scanned++;
        r = scan_bus(&esp, buses[k], want, n_want, &scans[k]);
        if (r != ESP_OK) {
            printf("error: %s\n", esp_last_error(&esp));
            rc = 1;
            break;
        }
    }
    if (stop)
        printf("\nstopped; results so far:\n");
    esp_close(&esp);

    printf("\n");
    for (int k = 0; k < n_scanned; k++)
        summary(buses[k], &scans[k]);
    return rc;
}
