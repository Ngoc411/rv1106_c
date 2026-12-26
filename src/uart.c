/*
 * UART helper for RV1106 (Luckfox Pico), C port of UART.py.
 * See uart.h for the API.
 */
#include "uart.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

/* ---- helpers --------------------------------------------------------- */

static int check_open(const uart_t *u)
{
    if (u->fd < 0) {
        errno = EBADF;
        return -1;
    }
    return 0;
}

static int64_t now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

/* Milliseconds left until deadline (never negative), or -1 for no deadline. */
static int remaining_ms(int64_t deadline)
{
    if (deadline < 0)
        return -1;
    int64_t left = deadline - now_ms();
    return left > 0 ? (int)left : 0;
}

/* select() on one fd. timeout_ms < 0 waits forever.
 * Returns >0 if ready, 0 on timeout, -1 on error. Retries on EINTR. */
static int wait_fd(int fd, bool for_write, int timeout_ms)
{
    for (;;) {
        fd_set set;
        FD_ZERO(&set);
        FD_SET(fd, &set);

        struct timeval tv, *ptv = NULL;
        if (timeout_ms >= 0) {
            tv.tv_sec = timeout_ms / 1000;
            tv.tv_usec = (timeout_ms % 1000) * 1000;
            ptv = &tv;
        }

        int r = for_write ? select(fd + 1, NULL, &set, NULL, ptv)
                          : select(fd + 1, &set, NULL, NULL, ptv);
        if (r < 0 && errno == EINTR)
            continue;
        return r;
    }
}

static speed_t baud_to_speed(int baudrate)
{
    switch (baudrate) {
    case 1200:    return B1200;
    case 2400:    return B2400;
    case 4800:    return B4800;
    case 9600:    return B9600;
    case 19200:   return B19200;
    case 38400:   return B38400;
    case 57600:   return B57600;
    case 115200:  return B115200;
    case 230400:  return B230400;
#ifdef B460800
    case 460800:  return B460800;
#endif
#ifdef B500000
    case 500000:  return B500000;
#endif
#ifdef B576000
    case 576000:  return B576000;
#endif
#ifdef B921600
    case 921600:  return B921600;
#endif
#ifdef B1000000
    case 1000000: return B1000000;
#endif
#ifdef B1152000
    case 1152000: return B1152000;
#endif
#ifdef B1500000
    case 1500000: return B1500000;
#endif
#ifdef B2000000
    case 2000000: return B2000000;
#endif
#ifdef B2500000
    case 2500000: return B2500000;
#endif
#ifdef B3000000
    case 3000000: return B3000000;
#endif
#ifdef B3500000
    case 3500000: return B3500000;
#endif
#ifdef B4000000
    case 4000000: return B4000000;
#endif
    default:      return 0;
    }
}

static int configure(uart_t *u)
{
    speed_t speed = baud_to_speed(u->baudrate);
    if (speed == 0) {
        errno = EINVAL;   /* unsupported baudrate */
        return -1;
    }

    struct termios tio;
    if (tcgetattr(u->fd, &tio) < 0)
        return -1;

    /* Raw mode, 8N1, no flow control */
    tio.c_iflag &= ~(IGNBRK | BRKINT | PARMRK | ISTRIP | INLCR | IGNCR | ICRNL
                     | IXON | IXOFF | IXANY);
    tio.c_oflag &= ~OPOST;
    tio.c_lflag &= ~(ECHO | ECHONL | ICANON | ISIG | IEXTEN);
    tio.c_cflag &= ~(CSIZE | PARENB | CSTOPB | CRTSCTS);
    tio.c_cflag |= CS8 | CREAD | CLOCAL;
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;

    if (cfsetispeed(&tio, speed) < 0 || cfsetospeed(&tio, speed) < 0)
        return -1;

    return tcsetattr(u->fd, TCSANOW, &tio);
}

/* ---- open / close ---------------------------------------------------- */

void uart_init(uart_t *u, const char *device, int baudrate)
{
    u->device = device ? device : UART_DEFAULT_DEVICE;
    u->baudrate = baudrate > 0 ? baudrate : UART_DEFAULT_BAUDRATE;
    u->fd = -1;
}

int uart_open(uart_t *u)
{
    if (u->fd >= 0)
        return 0;

    u->fd = open(u->device, O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (u->fd < 0)
        return -1;
    /* One program at a time on the port: a second one would mix its requests and replies into the
     * first one's (e.g. --model-test reading feedback while a policy runs). Released on close. */
    if (flock(u->fd, LOCK_EX | LOCK_NB) < 0) {
        int saved = errno == EWOULDBLOCK ? EBUSY : errno;
        close(u->fd);
        u->fd = -1;
        errno = saved;
        return -1;
    }

    if (configure(u) < 0) {
        int saved = errno;
        close(u->fd);
        u->fd = -1;
        errno = saved;
        return -1;
    }
    return uart_flush(u);
}

void uart_close(uart_t *u)
{
    if (u->fd >= 0) {
        close(u->fd);
        u->fd = -1;
    }
}

bool uart_is_open(const uart_t *u)
{
    return u->fd >= 0;
}

/* ---- send ------------------------------------------------------------ */

int uart_send(uart_t *u, const void *data, size_t len, bool drain)
{
    if (check_open(u) < 0)
        return -1;

    const uint8_t *p = data;
    while (len > 0) {
        /* The fd is nonblocking. Small ESP32 packets normally fit in the
         * kernel queue, so wait for space only when a write can't progress. */
        ssize_t n = write(u->fd, p, len);
        if (n > 0) {
            p += n;
            len -= (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)
            return -1;
        if (wait_fd(u->fd, true, UART_TIMEOUT_INFINITE) < 0)
            return -1;
    }

    if (drain) {
        while (tcdrain(u->fd) < 0) {
            if (errno != EINTR)
                return -1;
        }
    }
    return 0;
}

/* ---- read ------------------------------------------------------------ */

int uart_available(uart_t *u)
{
    if (check_open(u) < 0)
        return -1;
    int n = 0;
    if (ioctl(u->fd, FIONREAD, &n) < 0)
        return -1;
    return n;
}

ssize_t uart_read(uart_t *u, void *buf, size_t size, int timeout_ms)
{
    if (check_open(u) < 0)
        return -1;

    int64_t deadline = timeout_ms < 0 ? -1 : now_ms() + timeout_ms;
    uint8_t *p = buf;
    size_t got = 0;

    while (got < size) {
        int r = wait_fd(u->fd, false, remaining_ms(deadline));
        if (r < 0)
            return -1;
        if (r == 0)
            break;   /* timeout */

        ssize_t n = read(u->fd, p + got, size - got);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
                continue;
            return -1;
        }
        got += (size_t)n;
    }
    return (ssize_t)got;
}

ssize_t uart_read_all(uart_t *u, void *buf, size_t size)
{
    int n = uart_available(u);
    if (n <= 0)
        return n;
    if ((size_t)n > size)
        n = (int)size;
    return uart_read(u, buf, (size_t)n, 0);
}

ssize_t uart_read_until(uart_t *u, void *buf, size_t max_size,
                        const void *terminator, size_t term_len,
                        int timeout_ms)
{
    if (check_open(u) < 0)
        return -1;

    int64_t deadline = timeout_ms < 0 ? -1 : now_ms() + timeout_ms;
    uint8_t *p = buf;
    size_t got = 0;

    while (got < max_size) {
        if (term_len > 0 && got >= term_len &&
            memcmp(p + got - term_len, terminator, term_len) == 0)
            break;

        ssize_t n = uart_read(u, p + got, 1, remaining_ms(deadline));
        if (n < 0)
            return -1;
        if (n == 0)
            break;   /* timeout */
        got += (size_t)n;
    }
    return (ssize_t)got;
}

/* ---- buffers --------------------------------------------------------- */

int uart_flush(uart_t *u)
{
    if (check_open(u) < 0)
        return -1;
    return tcflush(u->fd, TCIOFLUSH);
}

int uart_flush_input(uart_t *u)
{
    if (check_open(u) < 0)
        return -1;
    return tcflush(u->fd, TCIFLUSH);
}

int uart_flush_output(uart_t *u)
{
    if (check_open(u) < 0)
        return -1;
    return tcflush(u->fd, TCOFLUSH);
}
