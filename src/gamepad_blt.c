/*
 * DualShock 4 Bluetooth input for run_policy_mlp --command-source udp.
 * Device identity and BlueZ setup: luckfox-ultra-w-ds4-bluetooth-guide.md.
 * gamepad_blt status prints the current controller connection state.
 * gamepad_blt raw prints the live axes and commands without sending UDP.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <linux/input.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "config/limits.h"
#include "config/runner.h"

#define DS4_MAC "41:42:00:02:07:5B"
#define DS4_PATH "/org/bluez/hci0/dev_41_42_00_02_07_5B"
#define DS4_VENDOR 0x054c
#define DS4_PRODUCT 0x09cc
#define LEFT_Y_CENTER 127
#define RIGHT_X_CENTER 128
#define RETRY_SECONDS 10

static volatile sig_atomic_t stopped;

static void stop(int sig)
{
    (void)sig;
    stopped = 1;
}

static bool byte_axis(int fd, unsigned code, struct input_absinfo *axis)
{
    return ioctl(fd, EVIOCGABS(code), axis) >= 0 &&
           axis->minimum == 0 && axis->maximum == 255;
}

static int right_x_axis(const char *device)
{
    char path[128], driver[256];
    const char *event = strrchr(device, '/') + 1;
    snprintf(path, sizeof(path), "/sys/class/input/%s/device/../../driver", event);
    ssize_t len = readlink(path, driver, sizeof(driver) - 1);
    if (len < 0)
        return -1;
    driver[len] = '\0';
    const char *name = strrchr(driver, '/');
    if (!name)
        return -1;

    /* The generic descriptor uses Z for the right stick and RX for a trigger. */
    if (strcmp(name + 1, "hid-generic") == 0)
        return ABS_Z;
    if (strcmp(name + 1, "sony") == 0 || strcmp(name + 1, "playstation") == 0)
        return ABS_RX;
    return -1;
}

static int open_controller(int *right_x, bool status)
{
    glob_t devices = {0};
    int fd = -1;
    if (glob("/dev/input/event*", 0, NULL, &devices) == 0) {
        for (size_t i = 0; i < devices.gl_pathc; ++i) {
            const char *path = devices.gl_pathv[i];
            fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0)
                continue;
            struct input_id id;
            struct input_absinfo ly, rx;
            char uniq[64] = {0};
            if (ioctl(fd, EVIOCGID, &id) >= 0 &&
                id.bustype == BUS_BLUETOOTH && id.vendor == DS4_VENDOR && id.product == DS4_PRODUCT &&
                ioctl(fd, EVIOCGUNIQ(sizeof(uniq) - 1), uniq) >= 0 &&
                strcasecmp(uniq, DS4_MAC) == 0 && byte_axis(fd, ABS_Y, &ly)) {
                int axis = right_x_axis(path);
                if (axis >= 0 && byte_axis(fd, (unsigned)axis, &rx)) {
                    *right_x = axis;
                    if (status)
                        printf("PS4 controller ONLINE (%s)\n", path);
                    else
                        printf("gamepad_blt: controller ONLINE at %s (right X: %s)\n",
                               path, axis == ABS_Z ? "ABS_Z" : "ABS_RX");
                    break;
                }
            }
            close(fd);
            fd = -1;
        }
    }
    globfree(&devices);
    return fd;
}

static int controller_status(void)
{
    int right_x;
    int fd = open_controller(&right_x, true);
    if (fd < 0) {
        puts("PS4 controller OFFLINE. Press PS to connect.");
        return 1;
    }
    close(fd);
    return 0;
}

/* The guide's boot script brings up BlueZ and stores the pairing. */
static void reconnect(void)
{
    pid_t child = fork();
    if (child == 0) {
        int null = open("/dev/null", O_WRONLY);
        if (null >= 0) {
            dup2(null, STDOUT_FILENO);
            dup2(null, STDERR_FILENO);
            close(null);
        }
        execlp("dbus-send", "dbus-send", "--system", "--print-reply",
               "--reply-timeout=2000", "--dest=org.bluez", DS4_PATH,
               "org.bluez.Device1.Connect", (char *)NULL);
        _exit(127);
    }
    if (child > 0)
        while (waitpid(child, NULL, 0) < 0 && errno == EINTR)
            ;
}

/* 0 = full up/left, center = measured resting value, 255 = full down/right. */
static double command_from_byte(int raw, int center)
{
    return (double)(center - raw) / (raw <= center ? center : 255 - center);
}

static bool read_controls(int fd, bool *down, bool *dropped, const char **sound,
                          int *volume_steps)
{
    bool clicked = false;
    /* Read queued events so a short click between command ticks is still seen. */
    for (int batch = 0; batch < 4; ++batch) {
        struct input_event events[64];
        ssize_t bytes = read(fd, events, sizeof(events));
        if (bytes <= 0)
            break;
        for (size_t i = 0; i < (size_t)bytes / sizeof(events[0]); ++i) {
            const struct input_event *event = &events[i];
            if (event->type == EV_SYN && event->code == SYN_DROPPED) {
                *down = false;
                *dropped = true;
            } else if (event->type == EV_SYN && event->code == SYN_REPORT) {
                *dropped = false;
            } else if (!*dropped && event->type == EV_KEY && event->code == BTN_THUMBL) {
                if (event->value == 0) {
                    clicked |= *down;
                    *down = false;
                } else if (event->value == 1) {
                    *down = true;
                }
            } else if (!*dropped && event->type == EV_KEY && event->value == 1) {
                if (event->code == BTN_Z)
                    *sound = "/root/wav/carhonk.wav";
                else if (event->code == BTN_WEST)
                    *sound = "/root/wav/police.wav";
            } else if (!*dropped && event->type == EV_ABS && event->code == ABS_HAT0X &&
                       (event->value == -1 || event->value == 1)) {
                *volume_steps += event->value;
            }
        }
    }
    return clicked;
}

static pid_t play_sound(const char *path)
{
    pid_t child = fork();
    if (child == 0) {
        execlp("aplay", "aplay", "-q", "-D", "hw:0,0", path, (char *)NULL);
        perror("gamepad_blt: aplay");
        _exit(127);
    }
    if (child < 0) {
        perror("gamepad_blt: sound playback");
        return 0;
    }
    return child;
}

static pid_t adjust_volume(int steps)
{
    char adjustment[24];
    snprintf(adjustment, sizeof(adjustment), "%d%c", abs(steps) * 2, steps > 0 ? '+' : '-');
    pid_t child = fork();
    if (child == 0) {
        execlp("amixer", "amixer", "-q", "-c", "0", "sset", "DAC LINEOUT", adjustment,
               (char *)NULL);
        perror("gamepad_blt: amixer");
        _exit(127);
    }
    if (child < 0) {
        perror("gamepad_blt: volume adjustment");
        return 0;
    }
    return child;
}

static void send_command(int sock, double vx, double wz, bool stop_requested)
{
    const struct sockaddr_in destination = {
        .sin_family = AF_INET,
        .sin_port = htons(UDP_PORT),
        .sin_addr.s_addr = htonl(INADDR_LOOPBACK),
    };
    char packet[96];
    int len = snprintf(packet, sizeof(packet), "{\"vx\":%.9g,\"wz\":%.9g%s}", vx, wz,
                       stop_requested ? ",\"stop\":true" : "");
    sendto(sock, packet, (size_t)len, 0, (const struct sockaddr *)&destination,
           sizeof(destination));
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "status") == 0)
        return controller_status();

    bool raw = argc == 2 && strcmp(argv[1], "raw") == 0;
    if (argc != 1 && !raw) {
        fputs("usage: gamepad_blt [status|raw]\n", stderr);
        return 2;
    }

    int lock = -1, sock = -1;
    if (!raw) {
        lock = open("/run/gamepad_blt.lock", O_RDONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0644);
        if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) < 0) {
            if (lock >= 0 && errno == EWOULDBLOCK) {
                close(lock);
                controller_status();
                return 0;
            }
            perror("gamepad_blt: lock");
            return 1;
        }
        sock = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (sock < 0) {
            perror("gamepad_blt: UDP socket");
            return 1;
        }
    }

    setvbuf(stdout, NULL, _IOLBF, 0);
    struct sigaction action = {.sa_handler = stop};
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, NULL);
    sigaction(SIGTERM, &action, NULL);
    printf("gamepad_blt: controller OFFLINE, waiting for %s\n", DS4_MAC);

    int fd = -1, right_x = -1, last_y = -1, last_rx = -1;
    bool stop_down = false, dropped = false;
    time_t retry_at = 0;
    pid_t playback = 0, mixer = 0;
    int pending_volume = 0;
    const char *pending_sound = NULL;
    while (!stopped) {
        if (mixer > 0 && waitpid(mixer, NULL, WNOHANG) == mixer)
            mixer = 0;
        if (mixer == 0 && pending_volume) {
            mixer = adjust_volume(pending_volume);
            pending_volume = 0;
        }
        if (playback > 0 && waitpid(playback, NULL, WNOHANG) == playback)
            playback = 0;
        if (playback == 0 && pending_sound) {
            playback = play_sound(pending_sound);
            pending_sound = NULL;
        }
        if (fd < 0) {
            fd = open_controller(&right_x, false);
            if (fd < 0) {
                struct timespec now;
                clock_gettime(CLOCK_MONOTONIC, &now);
                if (!raw && now.tv_sec >= retry_at) {
                    retry_at = now.tv_sec + RETRY_SECONDS;
                    reconnect();
                }
                const struct timespec wait = {.tv_sec = 1};
                nanosleep(&wait, NULL);
                continue;
            }
            last_y = last_rx = -1;
            stop_down = dropped = false;
        }

        const struct timespec tick = {.tv_nsec = 20000000};
        nanosleep(&tick, NULL);
        if (stopped)
            break;

        const char *sound = NULL;
        int volume_steps = 0;
        bool stop_requested = read_controls(fd, &stop_down, &dropped, &sound, &volume_steps);
        if (volume_steps != 0) {
            if (raw)
                printf("gamepad_blt: volume %s\n", volume_steps > 0 ? "up" : "down");
            else
                pending_volume += volume_steps;
        }
        if (sound) {
            if (raw) {
                printf("gamepad_blt: sound button pressed (%s)\n", sound);
            } else {
                pending_sound = sound;
                if (playback > 0)
                    kill(playback, SIGTERM);
            }
        }
        if (stop_requested)
            puts("gamepad_blt: button 317 pressed and released");

        /* Read the kernel's current state even while the sticks are held still. */
        struct input_absinfo ly, rx;
        if (!byte_axis(fd, ABS_Y, &ly) || !byte_axis(fd, (unsigned)right_x, &rx)) {
            if (!raw)
                send_command(sock, 0, 0, stop_requested);
            close(fd);
            fd = -1;
            puts("gamepad_blt: controller OFFLINE");
            continue;
        }
        double vx = PS4_MAX_VX * command_from_byte(ly.value, LEFT_Y_CENTER);
        double wz = PS4_MAX_WZ * command_from_byte(rx.value, RIGHT_X_CENTER);
        if (!raw) {
            send_command(sock, stop_requested ? 0 : vx, stop_requested ? 0 : wz, stop_requested);
        } else if (ly.value != last_y || rx.value != last_rx) {
            printf("left_y=%3d right_x=%3d  vx=%+.6f wz=%+.6f\n", ly.value, rx.value, vx, wz);
            last_y = ly.value;
            last_rx = rx.value;
        }
    }

    if (fd >= 0) {
        if (!raw)
            send_command(sock, 0, 0, false);
        close(fd);
    }
    if (!raw) {
        close(sock);
        close(lock);
    }
    return 0;
}
