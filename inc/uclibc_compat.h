/*
 * What a library built for the board's uClibc (1.0.31, ARM EABI hard-float) may import, served by
 * this static program's own C library (musl), for elf_loader.c.
 *
 * Most functions are the same on both sides (same ARM calling convention, same kernel flags and
 * error numbers). Where uClibc's ABI differs, a small wrapper converts:
 *     time_t and off_t are 32-bit in uClibc, 64-bit in musl: gettimeofday, lseek, ftruncate, mmap
 *     __isnan / __isinf: uClibc's internal names
 *     __ctype_b / __ctype_tolower / __ctype_toupper: uClibc's character tables (the inline
 *         isspace() etc. of code built against uClibc read them): copied from the board's libc
 *     stdout / stderr: musl's own streams
 * Only what librknnmrt.so needs (and a few harmless extras) is listed: a library asking for
 * anything else is refused by name by elf_load(), never given a wrong function.
 */
#ifndef UCLIBC_COMPAT_H
#define UCLIBC_COMPAT_H

#include <stddef.h>

#include "elf_loader.h"

extern const elf_import_t UCLIBC_IMPORTS[];
extern const size_t UCLIBC_IMPORT_COUNT;

#endif /* UCLIBC_COMPAT_H */
