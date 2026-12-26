/*
 * UART helper for RV1106 (Luckfox Pico), C port of UART.py.
 *
 * UART2_TX_M1 -> GPIO1_B2 (pin 42)
 * UART2_RX_M1 -> GPIO1_B3 (pin 43)
 *
 * Example:
 *     uart_t u;
 *     uart_init(&u, UART_DEFAULT_DEVICE, UART_DEFAULT_BAUDRATE);
 *     if (uart_open(&u) == 0) {
 *         const uint8_t hdr[] = {0xAA, 0x55};
 *         uint8_t buf[13];
 *         uart_send(&u, hdr, sizeof hdr, true);
 *         ssize_t n = uart_read(&u, buf, sizeof buf, 100);   // 100 ms
 *         uart_close(&u);
 *     }
 *
 * All functions that can fail return -1 and set errno.
 * Timeouts are in milliseconds: a negative value blocks until done,
 * 0 returns only what is already buffered.
 */
#ifndef UART_H
#define UART_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#define UART_DEFAULT_DEVICE     "/dev/ttyS2"
#define UART_DEFAULT_BAUDRATE   921600

#define UART_LEFT_LEG           "/dev/ttyS0"
#define UART_LEFT_LEG_BAUDRATE  921600

#define UART_RIGHT_LEG          "/dev/ttyS4"
#define UART_RIGHT_LEG_BAUDRATE 921600

#define UART_TIMEOUT_INFINITE (-1)

typedef struct {
    const char *device;
    int baudrate;
    int fd;              /* -1 when closed */
} uart_t;

/* Fill in the struct; does not open the device. */
void uart_init(uart_t *u, const char *device, int baudrate);

/* ---- open / close ---------------------------------------------------- */

/* Open and configure as raw 8N1, no flow control, then flush. 0 on success.
 * errno is EINVAL if the baudrate is not supported. */
int  uart_open(uart_t *u);
void uart_close(uart_t *u);
bool uart_is_open(const uart_t *u);

/* ---- send ------------------------------------------------------------ */

/* Write all `len` bytes. If drain, block until they are shifted out.
 * Returns 0 on success. */
int uart_send(uart_t *u, const void *data, size_t len, bool drain);

/* ---- read ------------------------------------------------------------ */

/* Number of bytes waiting in the RX buffer, or -1 on error. */
int uart_available(uart_t *u);

/* Read up to `size` bytes into buf. Returns early with fewer bytes on
 * timeout. Returns the number of bytes read, or -1 on error. */
ssize_t uart_read(uart_t *u, void *buf, size_t size, int timeout_ms);

/* Read everything currently in the RX buffer (up to `size`) without
 * waiting. Returns the number of bytes read, or -1 on error. */
ssize_t uart_read_all(uart_t *u, void *buf, size_t size);

/* Read until `terminator` (of term_len bytes) is seen, `max_size` bytes
 * are read, or timeout. Returns the number of bytes read (terminator
 * included), or -1 on error. */
ssize_t uart_read_until(uart_t *u, void *buf, size_t max_size,
                        const void *terminator, size_t term_len,
                        int timeout_ms);

/* ---- buffers --------------------------------------------------------- */

int uart_flush(uart_t *u);         /* discard RX and TX */
int uart_flush_input(uart_t *u);   /* discard RX */
int uart_flush_output(uart_t *u);  /* discard TX */

#endif /* UART_H */
