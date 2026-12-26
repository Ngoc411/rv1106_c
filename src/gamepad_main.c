/*
 * Check the gamepad receiver alone (no robot, no runner). C port of gamepad.py's main().
 *
 *     gamepad            the command, printed each time it changes; a line for each STOP_BUTTON click
 *     gamepad raw        also every raw report that changes (buttons and their Linux codes, d-pad, axes)
 */
#define _GNU_SOURCE
#include "gamepad.h"

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static volatile sig_atomic_t quit;

static void on_sigint(int sig)
{
    (void)sig;
    quit = 1;
}

static void print_report(const uint8_t *report, size_t len)
{
    unsigned bits = gamepad_buttons(report, len);
    int dpad = gamepad_dpad(report, len);
    double ax[4];
    gamepad_axes(report, len, ax);

    printf("raw");
    for (size_t i = 0; i < len; i++)
        printf(i ? " %02x" : " %02x", report[i]);
    printf("  buttons [");
    for (int i = 0, n = 0; i < 16; i++)
        if (bits & (1u << i))
            printf(n++ ? ", %d" : "%d", i + 1);
    printf("] (codes [");
    for (int i = 0, n = 0; i < 16; i++)
        if (bits & (1u << i))
            printf(n++ ? ", %d" : "%d", GAMEPAD_BTN_GAMEPAD + i);
    printf("])  dpad ");
    if (dpad < 0)
        printf("None");
    else
        printf("%d", dpad);
    printf("  axes %+.2f %+.2f %+.2f %+.2f\n", ax[0], ax[1], ax[2], ax[3]);
}

int main(int argc, char **argv)
{
    bool raw = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "raw") == 0) {
            raw = true;
        } else {
            fprintf(stderr, "usage: gamepad [raw]\n");
            return 2;
        }
    }

    setvbuf(stdout, NULL, _IOLBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    gamepad_receiver_t rx;
    const speed_limits_t limits = DRIVE_LIMITS;
    if (gamepad_receiver_init(&rx, &limits, NULL) < 0) {
        perror("gamepad");
        return 1;
    }
    char text[320];
    gamepad_receiver_describe(&rx, text, sizeof text);
    printf("%s\n", text);
    printf("Ctrl+C to stop\n");
    if (gamepad_receiver_start(&rx) < 0) {
        perror("gamepad: thread");
        gamepad_receiver_close(&rx);
        return 1;
    }

    uint8_t report[GAMEPAD_REPORT_MAX], last_report[GAMEPAD_REPORT_MAX];
    size_t last_len = 0;
    int last_alive = -1;
    long last_cmd[3] = {0};
    bool have_cmd = false;
    int last_height = 0;
    struct timespec tick = {0, 1000000000L / GAMEPAD_LOOP_HZ};

    while (!quit) {
        nanosleep(&tick, NULL);

        if (raw) {
            size_t len = gamepad_receiver_report(&rx, report, sizeof report);
            if (len && (len != last_len || memcmp(report, last_report, len) != 0)) {
                print_report(report, len);
                memcpy(last_report, report, len);
                last_len = len;
            }
        }
        if (gamepad_receiver_stop_requested(&rx)) {
            gamepad_receiver_clear_stop(&rx);
            printf("%s pressed and released: the runner would stop here\n", gamepad_stop_text());
        }
        int alive = gamepad_receiver_alive(&rx);
        if (alive != last_alive) {
            if (alive)
                printf("gamepad alive\n");
            else
                printf("gamepad quiet (no report for %g s): command to 0\n", GAMEPAD_TIMEOUT_S);
            last_alive = alive;
        }

        double cmd[CMD_COUNT];
        gamepad_receiver_command(&rx, cmd);
        long now[3];                            /* rounded to 0.001, as the Python round(v, 3) */
        for (int i = 0; i < 3; i++)
            now[i] = lround(cmd[i] * 1000);
        if (!have_cmd || memcmp(now, last_cmd, sizeof now) != 0) {
            printf("cmd vx=%+.3f  vy=%+.3f  wz=%+.3f\n", now[0] / 1000.0, now[1] / 1000.0, now[2] / 1000.0);
            memcpy(last_cmd, now, sizeof now);
            have_cmd = true;
        }
        int height = gamepad_receiver_height(&rx);
        if (height != last_height) {
            printf("height %s\n", height > 0 ? "raise (held)" : height < 0 ? "lower (held)" : "hold");
            last_height = height;
        }
    }
    printf("\n");
    gamepad_receiver_close(&rx);
    return 0;
}
