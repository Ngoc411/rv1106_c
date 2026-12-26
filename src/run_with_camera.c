/* Start the existing RV1106 camera service alongside a policy runner. */
#define _GNU_SOURCE
#include "policy_json.h"
#ifdef POLICY_CPU_LAUNCHER
#include "policy_cpu.h"
#endif

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <limits.h>
#include <math.h>
#include <net/if.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/inotify.h>
#include <sys/prctl.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define BOARD_POLICY_DIR "/opt/lumi/highlv/src/rv1106"
#define CAMERA_NICE "10"
#define CAMERA_READY_MS 10000
#define CAMERA_STOP_MS 5000
#define DEFAULT_RUNNER "run_policy_mlp"
#define CPU_LAUNCHER "run_with_camera_rl-cpu"
#define DEFAULT_YOLO_MODEL "../models/yolov8n_person_576x352_raw6_rv1106_int8.rknn"

typedef struct {
    const char *runner, *fps, *size, *port, *yolo_model, *yolo_fps;
    bool camera, record, model_root, help, yolo;
    char **args;
    size_t count;
} options_t;

typedef struct {
    pid_t camera, runner;
    int camera_status, runner_status, signals, watch, log;
    bool camera_exited, runner_exited, stopping;
    off_t log_offset;
    char *log_path;
    sigset_t blocked, original;
} session_t;

static void usage(bool cpu)
{
    printf("Usage: %s [camera options] [policy runner arguments]\n", cpu ? CPU_LAUNCHER : "run_with_camera");
    if (cpu)
        puts("  Runs the built-in CPU policy with NPU YOLO enabled by default.\n"
             "  --model FOLDER       CPU policy folder (default models/rbr1_6699_cpu)");
    else
        puts("  --runner FILE        run_policy_mlp (default) or another executable");
    puts(
         "  --camera-fps N       camera frame rate (default 5)\n"
         "  --camera-size WxH    capture size (default 640x360)\n"
         "  --camera-port N      browser port (default 8090)\n"
         "  --camera-record      start recording immediately\n"
         "  --yolo               show person boxes from the RV1106 NPU (make camera-yolo)\n"
         "  --no-yolo            stream the camera without person detection\n"
         "  --yolo-fps N         detection rate limit (default 2)\n"
         "  --yolo-model FILE    use a different 576x352 raw6 person RKNN model\n"
         "                       Use YOLO with a CPU policy, preview, diagnostic or native LQR runner\n"
         "  --no-camera          run the policy alone\n"
         "  --bench-cpu SECONDS  run for this duration and save CPU usage at 20 Hz (0 disables)\n"
         "  --models, --terms    pass through without starting the camera\n"
         "  RV1106_PY_DIR        directory containing camera_stream.py and the Python runners\n"
         "  --help               show this help, or use --no-camera -- --help for runner help");
}

static bool option(const char *arg, const char *name)
{
    size_t n = strlen(name);
    return strncmp(arg, name, n) == 0 && (arg[n] == '\0' || arg[n] == '=');
}

static bool valid_camera_options(const options_t *opt)
{
    char *end;
    double fps = strtod(opt->fps, &end);
    if (end == opt->fps || *end || !isfinite(fps) || fps < .5 || fps > 30) {
        fprintf(stderr, "--camera-fps must be between 0.5 and 30\n");
        return false;
    }
    double yolo_fps = strtod(opt->yolo_fps, &end);
    if (end == opt->yolo_fps || *end || !isfinite(yolo_fps) || yolo_fps < .5 || yolo_fps > 30) {
        fprintf(stderr, "--yolo-fps must be between 0.5 and 30\n");
        return false;
    }
    long port = strtol(opt->port, &end, 10);
    if (end == opt->port || *end || port < 1 || port > 65535) {
        fprintf(stderr, "--camera-port must be between 1 and 65535\n");
        return false;
    }
    long width = strtol(opt->size, &end, 10);
    long height = (*end == 'x' || *end == 'X') ? strtol(end + 1, &end, 10) : 0;
    if (*end || width < 32 || width > 2304 || height < 32 || height > 1296 ||
        width % 8 || height % 8) {
        fprintf(stderr, "--camera-size must be WIDTHxHEIGHT in steps of 8 (32x32 to 2304x1296)\n");
        return false;
    }
    return true;
}

static bool parse_options(options_t *opt, int argc, char **argv, bool cpu)
{
    *opt = (options_t){.runner = cpu ? CPU_LAUNCHER : DEFAULT_RUNNER, .fps = "5", .size = "640x360", .port = "8090",
                       .yolo_fps = "2", .camera = true, .yolo = cpu, .args = argv};
    bool passthrough = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!passthrough) {
            const char **value = NULL;
            if (cpu && option(arg, "--runner")) {
                fputs("run_with_camera_rl-cpu uses the built-in CPU policy runner.\n", stderr);
                return false;
            }
            if (option(arg, "--runner"))
                value = &opt->runner;
            else if (option(arg, "--camera-fps"))
                value = &opt->fps;
            else if (option(arg, "--camera-size"))
                value = &opt->size;
            else if (option(arg, "--camera-port"))
                value = &opt->port;
            else if (option(arg, "--yolo-fps"))
                value = &opt->yolo_fps;
            else if (option(arg, "--yolo-model"))
                value = &opt->yolo_model;
            if (value) {
                const char *eq = strchr(arg, '=');
                *value = eq ? eq + 1 : ++i < argc ? argv[i] : "";
                if (!**value) {
                    fprintf(stderr, "%s needs a value\n", arg);
                    return false;
                }
                if (value == &opt->yolo_model || value == &opt->yolo_fps)
                    opt->yolo = true;
                continue;
            }
            if (strcmp(arg, "--yolo") == 0 || strcmp(arg, "--no-yolo") == 0) {
                opt->yolo = strcmp(arg, "--yolo") == 0;
                continue;
            }
            if (strcmp(arg, "--camera-record") == 0) {
                opt->record = true;
                continue;
            }
            if (strcmp(arg, "--no-camera") == 0) {
                opt->camera = false;
                continue;
            }
            if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
                opt->help = true;
                continue;
            }
            if (strcmp(arg, "--") == 0) {
                passthrough = true;
                continue;
            }
        }
        if (strcmp(arg, "--models") == 0 || strcmp(arg, "--terms") == 0 ||
            strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0)
            opt->camera = false;
        opt->model_root |= option(arg, "--model-root");
        opt->args[opt->count++] = argv[i];
    }
    return opt->help || valid_camera_options(opt);
}

static bool join(char path[PATH_MAX], const char *dir, const char *name)
{
    if (!dir || !*dir || !name || name[0] == '/')
        return false;
    int n = snprintf(path, PATH_MAX, "%s/%s", dir, name);
    return n >= 0 && n < PATH_MAX;
}

static bool find_file(char path[PATH_MAX], const char *name, const char *bin, const char *python)
{
    const char *dirs[] = {".", bin, python};
    char candidate[PATH_MAX];
    for (size_t i = 0; i < sizeof(dirs) / sizeof(*dirs); ++i) {
        const char *file = name;
        if (name[0] != '/') {
            if (!join(candidate, dirs[i], name))
                continue;
            file = candidate;
        }
        struct stat st;
        if (stat(file, &st) == 0 && S_ISREG(st.st_mode) && realpath(file, path))
            return true;
        if (name[0] == '/')
            break;
    }
    return false;
}

static void executable_dir(char dir[PATH_MAX])
{
    ssize_t n = readlink("/proc/self/exe", dir, PATH_MAX - 1);
    if (n > 0 && n < PATH_MAX - 1) {
        dir[n] = '\0';
        char *slash = strrchr(dir, '/');
        if (slash) {
            *slash = '\0';
            return;
        }
    }
    strcpy(dir, ".");
}

static const char *python_dir(const char *bin, char resolved[PATH_MAX])
{
    const char *env = getenv("RV1106_PY_DIR");
    if (env && *env)
        return realpath(env, resolved) ? resolved : env;
    char sibling[PATH_MAX];
    const char *dirs[] = {BOARD_POLICY_DIR, ".", join(sibling, bin, "../../rv1106") ? sibling : NULL};
    for (size_t i = 0; i < sizeof(dirs) / sizeof(*dirs); ++i) {
        char file[PATH_MAX];
        if (join(file, dirs[i], "camera_stream.py") && access(file, R_OK) == 0 && realpath(dirs[i], resolved))
            return resolved;
    }
    return BOARD_POLICY_DIR;
}

static bool python_script(const char *path)
{
    size_t n = strlen(path);
    return n > 3 && strcmp(path + n - 3, ".py") == 0;
}

static const char *basename_of(const char *path)
{
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static int64_t now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void reap(session_t *s)
{
    int status;
    pid_t pid;
    while ((pid = waitpid(-1, &status, WNOHANG)) > 0) {
        if (pid == s->runner) {
            s->runner_status = status;
            s->runner_exited = true;
        } else if (pid == s->camera) {
            s->camera_status = status;
            s->camera_exited = true;
            /* Reap the camera group even if the Python backend exited abnormally. */
            kill(-pid, SIGKILL);
        }
    }
}

static void show_warnings(session_t *s)
{
    char line[2048];
    ssize_t n;
    while ((n = pread(s->log, line, sizeof(line), s->log_offset)) > 0) {
        char *end = memrchr(line, '\n', (size_t)n);
        if (!end && n < (ssize_t)sizeof(line))
            break;
        size_t length = end ? (size_t)(end - line + 1) : (size_t)n;
        for (char *p = line; p < line + length;) {
            char *nl = memchr(p, '\n', (size_t)(line + length - p));
            size_t size = nl ? (size_t)(nl - p) : (size_t)(line + length - p);
            if ((size >= 7 && memcmp(p, "WARNING", 7) == 0) ||
                (size >= 5 && memcmp(p, "ERROR", 5) == 0))
                fprintf(stderr, "[camera] %.*s\n", (int)size, p);
            p += size + (nl != NULL);
        }
        s->log_offset += (off_t)length;
    }
}

static void events(session_t *s, int timeout)
{
    struct pollfd fds[] = {{.fd = s->signals, .events = POLLIN}, {.fd = s->watch, .events = POLLIN}};
    int result = poll(fds, 2, timeout);
    if (result <= 0)
        return;
    if (fds[1].revents & POLLIN) {
        char events_buffer[4096];
        while (read(s->watch, events_buffer, sizeof(events_buffer)) > 0)
            ;
        show_warnings(s);
    }
    if (fds[0].revents & POLLIN) {
        struct signalfd_siginfo signal;
        while (read(s->signals, &signal, sizeof(signal)) == sizeof(signal)) {
            if (signal.ssi_signo == SIGCHLD) {
                reap(s);
            } else if (!s->stopping) {
                s->stopping = true;
                if (s->runner > 0 && !s->runner_exited &&
                    (signal.ssi_signo != SIGINT || signal.ssi_code != SI_KERNEL))
                    kill(s->runner, SIGINT);
            }
        }
    }
}

static bool init_events(session_t *s)
{
    sigemptyset(&s->blocked);
    sigaddset(&s->blocked, SIGINT);
    sigaddset(&s->blocked, SIGTERM);
    sigaddset(&s->blocked, SIGHUP);
    sigaddset(&s->blocked, SIGCHLD);
    if (sigprocmask(SIG_BLOCK, &s->blocked, &s->original) < 0)
        return false;
    s->signals = signalfd(-1, &s->blocked, SFD_NONBLOCK | SFD_CLOEXEC);
    return s->signals >= 0;
}

static bool begin_camera(session_t *s, const options_t *opt, const char *script, const char *dir)
{
    char log_path[] = "/tmp/camera_stream.XXXXXX";
    s->log = mkostemp(log_path, O_CLOEXEC);
    if (s->log < 0) {
        perror("camera log");
        return false;
    }
    s->log_path = strdup(log_path);
    if (!s->log_path) {
        perror("camera log path");
        close(s->log);
        s->log = -1;
        unlink(log_path);
        return false;
    }
    s->watch = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (s->watch >= 0 && inotify_add_watch(s->watch, log_path, IN_MODIFY) < 0) {
        close(s->watch);
        s->watch = -1;
    }
    printf("[run_with_camera] starting camera (%s, %s fps, rotation 0, nice %s). Log %s\n",
           opt->size, opt->fps, CAMERA_NICE, log_path);
    fflush(stdout);
    pid_t parent = getpid();
    s->camera = fork();
    if (s->camera < 0) {
        perror("fork camera");
        return false;
    }
    if (s->camera == 0) {
        if (setsid() < 0 || prctl(PR_SET_PDEATHSIG, SIGTERM) < 0 || getppid() != parent)
            _exit(1);
        if (dup2(s->log, STDOUT_FILENO) < 0 || dup2(s->log, STDERR_FILENO) < 0)
            _exit(1);
        int null = open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (null < 0 || dup2(null, STDIN_FILENO) < 0 || chdir(dir) < 0) {
            perror("camera setup");
            _exit(1);
        }
        if (opt->yolo && (setenv("RV1106_YOLO_MODEL", opt->yolo_model, 1) < 0 ||
                          setenv("RV1106_YOLO_FPS", opt->yolo_fps, 1) < 0)) {
            perror("YOLO setup");
            _exit(1);
        }
        sigprocmask(SIG_SETMASK, &s->original, NULL);
        char *args[] = {"python3", "-u", (char *)script, "--fps", (char *)opt->fps, "--size", (char *)opt->size,
                        "--port", (char *)opt->port, "--nice", CAMERA_NICE, "--rotate", "0", NULL, NULL};
        if (opt->record)
            args[13] = "--record";
        execvp(args[0], args);
        perror("python3 camera_stream.py");
        _exit(127);
    }
    return true;
}

/* A bounded request verifies this child, rather than treating any server on the port as ready. */
static bool camera_ready(pid_t camera, unsigned port)
{
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0)
        return false;
    struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port),
                                  .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    bool ready = false;
    const char request[] = "GET /status HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    struct pollfd p = {.fd = fd, .events = POLLOUT};
    if ((connect(fd, (struct sockaddr *)&address, sizeof(address)) == 0 || errno == EINPROGRESS) &&
        poll(&p, 1, 100) > 0 && send(fd, request, sizeof(request) - 1, MSG_NOSIGNAL) == sizeof(request) - 1) {
        char buffer[4096];
        size_t length = 0;
        p.events = POLLIN;
        int64_t end = now_ms() + 100;
        while (length < sizeof(buffer) - 1 && now_ms() < end &&
               poll(&p, 1, 100) > 0) {
            ssize_t n = recv(fd, buffer + length, sizeof(buffer) - 1 - length, 0);
            if (n <= 0)
                break;
            length += (size_t)n;
        }
        buffer[length] = '\0';
        char *body = strstr(buffer, "\r\n\r\n");
        if (body && (strncmp(buffer, "HTTP/1.0 200 ", 13) == 0 || strncmp(buffer, "HTTP/1.1 200 ", 13) == 0)) {
            json_doc_t doc = {0};
            body += 4;
            char error[80];
            if (json_parse(&doc, body, length - (size_t)(body - buffer), error, sizeof(error)) == 0) {
                const json_value_t *pid = json_get(&doc, doc.values, "pid");
                ready = json_is(pid, JSON_NUMBER) && pid->number == camera;
            }
            json_free(&doc);
        }
    }
    close(fd);
    return ready;
}

static void print_urls(const options_t *opt, unsigned port)
{
    struct ifaddrs *interfaces;
    bool printed = false;
    const char *record = opt->record ? " (recording requested)" : "";
    if (getifaddrs(&interfaces) == 0) {
        for (struct ifaddrs *p = interfaces; p; p = p->ifa_next) {
            if (!p->ifa_addr || p->ifa_addr->sa_family != AF_INET ||
                (p->ifa_flags & (IFF_UP | IFF_LOOPBACK)) != IFF_UP)
                continue;
            const struct sockaddr_in *addr = (const struct sockaddr_in *)p->ifa_addr;
            char ip[INET_ADDRSTRLEN];
            if (inet_ntop(AF_INET, &addr->sin_addr, ip, sizeof(ip))) {
                printf("[run_with_camera] camera http://%s:%u/%s\n", ip, port, record);
                printed = true;
            }
        }
        freeifaddrs(interfaces);
    }
    if (!printed)
        printf("[run_with_camera] camera http://<board-ip>:%u/%s\n", port, record);
}

static void stop_camera(session_t *s)
{
    if (s->camera <= 0)
        return;
    bool was_alive = !s->camera_exited;
    if (was_alive) {
        kill(s->camera, SIGINT);
        int64_t left, deadline = now_ms() + CAMERA_STOP_MS;
        while (!s->camera_exited && (left = deadline - now_ms()) > 0)
            events(s, (int)left);
    }
    if (!s->camera_exited && kill(-s->camera, SIGKILL) < 0)
        kill(s->camera, SIGKILL);
    while (!s->camera_exited)
        events(s, -1);
    show_warnings(s);
    if (was_alive)
        puts("[run_with_camera] camera stopped");
}

static int exit_code(int status)
{
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

#ifdef POLICY_CPU_LAUNCHER
int run_with_camera_main(int argc, char **argv, int (*cpu_runner)(int, char **))
#else
int main(int argc, char **argv)
#endif
{
#ifndef POLICY_CPU_LAUNCHER
    int (*cpu_runner)(int, char **) = NULL;
#endif
    options_t opt;
    if (!parse_options(&opt, argc, argv, cpu_runner != NULL))
        return 2;
    if (opt.help) {
        usage(cpu_runner != NULL);
        return 0;
    }
    char bin[PATH_MAX], resolved[PATH_MAX], runner[PATH_MAX] = CPU_LAUNCHER, camera[PATH_MAX];
    executable_dir(bin);
    const char *python = python_dir(bin, resolved);
    bool found = strcmp(opt.runner, DEFAULT_RUNNER) == 0 && join(runner, bin, DEFAULT_RUNNER) &&
                 access(runner, X_OK) == 0;
    if (!cpu_runner && !found && !find_file(runner, opt.runner, bin, python)) {
        fprintf(stderr, "runner not found: %s\n", opt.runner);
        return 127;
    }

    char **command = calloc(opt.count + 5, sizeof(*command));
    if (!command) {
        perror("runner arguments");
        return 1;
    }
    size_t n = 0;
    bool python_runner = python_script(runner) || python_script(opt.runner);
    if (python_runner) {
        command[n++] = "python3";
        command[n++] = runner;
    } else {
        command[n++] = (char *)opt.runner;
    }
    if (!opt.model_root && strcmp(basename_of(runner), DEFAULT_RUNNER) == 0 && access(python, R_OK | X_OK) == 0) {
        command[n++] = "--model-root";
        command[n++] = (char *)python;
    }
    memcpy(command + n, opt.args, opt.count * sizeof(*command));
    if (cpu_runner && !opt.camera) {
        int result = cpu_runner((int)(n + opt.count), command);
        free(command);
        return result;
    }
    if (opt.camera && (!join(camera, python, "camera_stream.py") || access(camera, R_OK) != 0)) {
        fprintf(stderr, "[run_with_camera] camera_stream.py unavailable in %s; starting the runner\n", python);
        opt.camera = false;
    }
    char adapter[PATH_MAX], library[PATH_MAX], model[PATH_MAX], default_model[PATH_MAX];
    const char *camera_script = camera;
    if (opt.camera && opt.yolo) {
        const char *requested = opt.yolo_model;
        if (!requested && join(default_model, bin, DEFAULT_YOLO_MODEL))
            requested = default_model;
        if (!requested || !realpath(requested, model) || access(model, R_OK) != 0 ||
            !join(adapter, bin, "camera_yolo.py") || access(adapter, R_OK) != 0 ||
            !join(library, bin, "libcamera_yolo.so") || access(library, R_OK) != 0) {
            fprintf(stderr, "[run_with_camera] YOLO files unavailable; build with make camera-yolo and install the model. Starting the regular camera.\n");
            opt.yolo = false;
        } else {
            opt.yolo_model = model;
            camera_script = adapter;
        }
    }
    if (opt.camera && opt.yolo && python_runner &&
        (strcmp(basename_of(runner), "run_policy_gru.py") == 0 ||
         strcmp(basename_of(runner), "run_policy_mlp.py") == 0)) {
        bool diagnostic = false;
        for (size_t i = 0; i < opt.count; ++i)
            if (strcmp(opt.args[i], "--model-test") == 0 || strcmp(opt.args[i], "--loop-test") == 0)
                diagnostic = true;
        if (!diagnostic) {
            fputs("Camera YOLO can miss live Python policy deadlines on the shared NPU. "
                  "Use a preview or omit --yolo for this runner.\n", stderr);
            free(command);
            return 1;
        }
    }
    session_t s = {.signals = -1, .watch = -1, .log = -1};
    if (!init_events(&s)) {
        perror("set up process events");
        free(command);
        return 1;
    }
    if (opt.camera && begin_camera(&s, &opt, camera_script, python)) {
        int64_t deadline = now_ms() + CAMERA_READY_MS;
        unsigned port = (unsigned)strtoul(opt.port, NULL, 10);
        bool ready = false;
        while (!s.camera_exited && !s.stopping && now_ms() < deadline) {
            if (camera_ready(s.camera, port)) {
                ready = true;
                break;
            }
            events(&s, 100);
        }
        if (ready)
            print_urls(&opt, port);
        else if (!s.stopping) {
            if (s.camera_exited)
                fprintf(stderr, "[run_with_camera] camera exited during startup (%d); starting the runner. See %s\n",
                        exit_code(s.camera_status), s.log_path);
            else
                fprintf(stderr, "[run_with_camera] camera not ready; starting the runner. See %s\n", s.log_path);
        }
    }
    events(&s, 0);
    int code = 130;
    if (!s.stopping) {
        printf("[run_with_camera] %s\n", basename_of(opt.runner));
        fflush(stdout);
        s.runner = fork();
        if (s.runner == 0) {
            /* Let the launcher translate a terminal hang-up into the runner's clean stop. */
            signal(SIGHUP, SIG_IGN);
            if (!cpu_runner && opt.camera && opt.yolo && s.camera > 0 && !s.camera_exited &&
                setenv("RV1106_CAMERA_YOLO_ACTIVE", "1", 1) < 0) {
                perror("YOLO runner setup");
                _exit(1);
            }
            sigprocmask(SIG_SETMASK, &s.original, NULL);
            if (cpu_runner) {
                if (s.watch >= 0)
                    close(s.watch);
                if (s.log >= 0)
                    close(s.log);
                close(s.signals);
                exit(cpu_runner((int)(n + opt.count), command));
            }
            execvp(python_runner ? "python3" : runner, command);
            perror(command[0]);
            _exit(127);
        }
        if (s.runner < 0) {
            perror("fork runner");
            code = 1;
        } else {
            bool camera_reported = s.camera_exited;
            while (!s.runner_exited) {
                events(&s, -1);
                if (s.camera_exited && !camera_reported && !s.runner_exited) {
                    fprintf(stderr, "[run_with_camera] camera exited (%d); runner still running. See %s\n",
                            exit_code(s.camera_status), s.log_path);
                    camera_reported = true;
                }
            }
            code = exit_code(s.runner_status);
        }
    }
    stop_camera(&s);
    if (s.watch >= 0)
        close(s.watch);
    if (s.log >= 0)
        close(s.log);
    close(s.signals);
    free(s.log_path);
    free(command);
    return code;
}
