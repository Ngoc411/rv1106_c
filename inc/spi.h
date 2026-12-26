/*
 * Full-duplex transfers on /dev/spidevB.C, CS driven by the SPI controller.
 * C port of the SPI class in MPU9265.py.
 */
#ifndef SPI_H
#define SPI_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *device;
    uint32_t speed_hz;      /* default clock for transfers */
    uint8_t mode;           /* SPI mode 0..3 */
    int fd;                 /* -1 when closed */
} spi_t;

void spi_init(spi_t *spi, const char *device, uint32_t speed_hz, uint8_t mode);

/* Open and set mode, 8 bits per word, max speed. 0, or -1 with errno set. */
int  spi_open(spi_t *spi);
void spi_close(spi_t *spi);

/* NSS goes low, len bytes of tx are clocked out while len bytes are read into rx, NSS goes
 * high. speed_hz 0 = spi->speed_hz. 0, or -1 with errno set. */
int spi_transfer(spi_t *spi, const uint8_t *tx, uint8_t *rx, size_t len, uint32_t speed_hz);

#endif /* SPI_H */
