/*
 * uclibc_compat.c: the imports a uClibc library may get from this program (see uclibc_compat.h).
 */
#define _GNU_SOURCE
#include "uclibc_compat.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

/* ---- uClibc's character tables (the "C" locale), copied from the board's libuClibc-1.0.31.so.
 * The library reads table[c] for c = -128..255 through a pointer to entry 128. */

static const uint16_t CTYPE_B_DATA[384] = {   /* index c + 128, c = -128..255 */
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0200, 0x0200, 0x0200, 0x0200,
    0x0200, 0x0200, 0x0200, 0x0200, 0x0200, 0x0320, 0x0220, 0x0220, 0x0220, 0x0220, 0x0200, 0x0200,
    0x0200, 0x0200, 0x0200, 0x0200, 0x0200, 0x0200, 0x0200, 0x0200, 0x0200, 0x0200, 0x0200, 0x0200,
    0x0200, 0x0200, 0x0200, 0x0200, 0x0160, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0,
    0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x08d8, 0x08d8, 0x08d8, 0x08d8,
    0x08d8, 0x08d8, 0x08d8, 0x08d8, 0x08d8, 0x08d8, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0,
    0x04c0, 0x08d5, 0x08d5, 0x08d5, 0x08d5, 0x08d5, 0x08d5, 0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5,
    0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5, 0x08c5,
    0x08c5, 0x08c5, 0x08c5, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x04c0, 0x08d6, 0x08d6, 0x08d6,
    0x08d6, 0x08d6, 0x08d6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6,
    0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x08c6, 0x04c0,
    0x04c0, 0x04c0, 0x04c0, 0x0200, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
};

static const int16_t CTYPE_TOLOWER_DATA[384] = {   /* index c + 128, c = -128..255 */
    -128, -127, -126, -125, -124, -123, -122, -121, -120, -119, -118, -117,
    -116, -115, -114, -113, -112, -111, -110, -109, -108, -107, -106, -105,
    -104, -103, -102, -101, -100, -99, -98, -97, -96, -95, -94, -93,
    -92, -91, -90, -89, -88, -87, -86, -85, -84, -83, -82, -81,
    -80, -79, -78, -77, -76, -75, -74, -73, -72, -71, -70, -69,
    -68, -67, -66, -65, -64, -63, -62, -61, -60, -59, -58, -57,
    -56, -55, -54, -53, -52, -51, -50, -49, -48, -47, -46, -45,
    -44, -43, -42, -41, -40, -39, -38, -37, -36, -35, -34, -33,
    -32, -31, -30, -29, -28, -27, -26, -25, -24, -23, -22, -21,
    -20, -19, -18, -17, -16, -15, -14, -13, -12, -11, -10, -9,
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3,
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119,
    120, 121, 122, 91, 92, 93, 94, 95, 96, 97, 98, 99,
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
    124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135,
    136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147,
    148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
    160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
    172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183,
    184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,
    196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
    220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231,
    232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243,
    244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
};

static const int16_t CTYPE_TOUPPER_DATA[384] = {   /* index c + 128, c = -128..255 */
    -128, -127, -126, -125, -124, -123, -122, -121, -120, -119, -118, -117,
    -116, -115, -114, -113, -112, -111, -110, -109, -108, -107, -106, -105,
    -104, -103, -102, -101, -100, -99, -98, -97, -96, -95, -94, -93,
    -92, -91, -90, -89, -88, -87, -86, -85, -84, -83, -82, -81,
    -80, -79, -78, -77, -76, -75, -74, -73, -72, -71, -70, -69,
    -68, -67, -66, -65, -64, -63, -62, -61, -60, -59, -58, -57,
    -56, -55, -54, -53, -52, -51, -50, -49, -48, -47, -46, -45,
    -44, -43, -42, -41, -40, -39, -38, -37, -36, -35, -34, -33,
    -32, -31, -30, -29, -28, -27, -26, -25, -24, -23, -22, -21,
    -20, -19, -18, -17, -16, -15, -14, -13, -12, -11, -10, -9,
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3,
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
    76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
    88, 89, 90, 91, 92, 93, 94, 95, 96, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 123,
    124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135,
    136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147,
    148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
    160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
    172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183,
    184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,
    196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
    208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
    220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231,
    232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243,
    244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
};

static const uint16_t *uc_ctype_b = CTYPE_B_DATA + 128;
static const int16_t *uc_ctype_tolower = CTYPE_TOLOWER_DATA + 128;
static const int16_t *uc_ctype_toupper = CTYPE_TOUPPER_DATA + 128;

/* ---- wrappers where uClibc's ABI differs (32-bit time_t and off_t) ---- */

struct uc_timeval {
    int32_t tv_sec;
    int32_t tv_usec;
};

static int uc_gettimeofday(struct uc_timeval *tv, void *tz)
{
    (void)tz;
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0)
        return -1;
    if (tv != NULL) {
        tv->tv_sec = (int32_t)ts.tv_sec;
        tv->tv_usec = (int32_t)(ts.tv_nsec / 1000);
    }
    return 0;
}

static long uc_lseek(int fd, long offset, int whence)
{
    off_t r = lseek(fd, (off_t)offset, whence);
    if (r > INT32_MAX) {
        errno = EOVERFLOW;
        return -1;
    }
    return (long)r;
}

static int uc_ftruncate(int fd, long length)
{
    return ftruncate(fd, (off_t)length);
}

/* uClibc's mmap passes its 32-bit offset on as an unsigned page number (mmap2) */
static void *uc_mmap(void *addr, size_t len, int prot, int flags, int fd, long offset)
{
    return mmap(addr, len, prot, flags, fd, (off_t)(unsigned long)offset);
}

static int uc_isnan(double x) { return isnan(x) ? 1 : 0; }
static int uc_isnanf(float x) { return isnan(x) ? 1 : 0; }
static int uc_isinf(double x) { return isinf(x) ? (x > 0 ? 1 : -1) : 0; }
static int uc_isinff(float x) { return isinf(x) ? (x > 0 ? 1 : -1) : 0; }

/* ---- the table ---- */

#define F(name) {#name, (void *)name}

const elf_import_t UCLIBC_IMPORTS[] = {
    /* uClibc data and differing ABI */
    {"__ctype_b", (void *)&uc_ctype_b},
    {"__ctype_tolower", (void *)&uc_ctype_tolower},
    {"__ctype_toupper", (void *)&uc_ctype_toupper},
    {"stdout", (void *)&stdout},
    {"stderr", (void *)&stderr},
    {"gettimeofday", (void *)uc_gettimeofday},
    {"lseek", (void *)uc_lseek},
    {"ftruncate", (void *)uc_ftruncate},
    {"mmap", (void *)uc_mmap},
    {"__isnan", (void *)uc_isnan},
    {"__isnanf", (void *)uc_isnanf},
    {"__isinf", (void *)uc_isinf},
    {"__isinff", (void *)uc_isinff},
    /* the system loader's weak hooks: not needed by a library loaded this way */
    {"__cxa_finalize", NULL},
    {"__register_frame_info", NULL},
    {"__deregister_frame_info", NULL},
    {"_ITM_registerTMCloneTable", NULL},
    {"_ITM_deregisterTMCloneTable", NULL},
    /* the same ABI in both C libraries */
    F(__errno_location), F(abort), F(raise), F(getenv), F(atoi), F(atof), F(strtol), F(strtoul), F(strtod),
    F(malloc), F(calloc), F(realloc), F(free),
    F(open), F(close), F(read), F(write), F(ioctl), F(munmap), F(access),
    F(fopen), F(fclose), F(fread), F(fwrite), F(fseek), F(ftell), F(ferror), F(fflush),
    F(printf), F(fprintf), F(sprintf), F(snprintf), F(vsnprintf), F(sscanf),
    F(puts), F(fputs), F(fputc), F(putchar),
    F(memcmp), F(memcpy), F(memmove), F(memset),
    F(strlen), F(strcmp), F(strncmp), F(strcpy), F(strncpy), F(stpcpy), F(strcat), F(strncat),
    F(strchr), F(strrchr), F(strstr), F(strtok), F(strdup), F(strerror),
    F(expf), F(exp), F(log), F(log10), F(sqrt), F(sqrtf), F(floor), F(ceil), F(rint),
};

const size_t UCLIBC_IMPORT_COUNT = sizeof UCLIBC_IMPORTS / sizeof UCLIBC_IMPORTS[0];
