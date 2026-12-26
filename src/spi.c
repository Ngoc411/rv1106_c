/*
 * Full-duplex transfers on /dev/spidev. See spi.h.
 */
#include "spi.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <linux/spi/spidev.h>

void spi_init(spi_t *spi, const char *device, uint32_t speed_hz, uint8_t mode)
{
    spi->device = device;
    spi->speed_hz = speed_hz;
    spi->mode = mode;
    spi->fd = -1;
}

int spi_open(spi_t *spi)
{
    if (spi->fd >= 0)
        return 0;
    spi->fd = open(spi->device, O_RDWR);
    if (spi->fd < 0)
        return -1;

    uint8_t mode = spi->mode, bits = 8;
    uint32_t speed = spi->speed_hz;
    if (ioctl(spi->fd, SPI_IOC_WR_MODE, &mode) < 0 ||
        ioctl(spi->fd, SPI_IOC_WR_BITS_PER_WORD, &bits) < 0 ||
        ioctl(spi->fd, SPI_IOC_WR_MAX_SPEED_HZ, &speed) < 0) {
        int saved = errno;
        spi_close(spi);
        errno = saved;
        return -1;
    }
    return 0;
}

void spi_close(spi_t *spi)
{
    if (spi->fd >= 0) {
        close(spi->fd);
        spi->fd = -1;
    }
}

int spi_transfer(spi_t *spi, const uint8_t *tx, uint8_t *rx, size_t len, uint32_t speed_hz)
{
    if (spi->fd < 0) {
        errno = EBADF;
        return -1;
    }
    struct spi_ioc_transfer xfer;
    memset(&xfer, 0, sizeof xfer);
    xfer.tx_buf = (uintptr_t)tx;
    xfer.rx_buf = (uintptr_t)rx;
    xfer.len = (uint32_t)len;
    xfer.speed_hz = speed_hz ? speed_hz : spi->speed_hz;
    xfer.bits_per_word = 8;
    return ioctl(spi->fd, SPI_IOC_MESSAGE(1), &xfer) < 0 ? -1 : 0;
}
