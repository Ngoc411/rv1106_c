/*
 * A minimal loader for one 32-bit ARM shared library (.so) inside a static program.
 *
 * Why: the programs here are built static (Zig, musl C library), so they run whatever C library the
 * board has; a static program cannot dlopen(). librknnmrt.so (the NPU runtime) is a shared library
 * built for the board's uClibc. This loader maps it into the program itself, applies its relocations
 * and points each function / variable it imports at an address from a table the caller gives
 * (uclibc_compat.c: musl's functions, with small wrappers where uClibc's ABI differs).
 *
 * Handles what such a library needs: PT_LOAD segments, the R_ARM_RELATIVE / ABS32 / GLOB_DAT /
 * JUMP_SLOT relocations (resolved at once, no lazy binding), DT_INIT and DT_INIT_ARRAY. Refuses
 * thread-local storage, other relocation types and any import the table does not have (weak ones
 * become NULL, as the system loader does).
 *
 *     elf_lib_t lib;
 *     char err[256];
 *     if (elf_load(&lib, "/oem/usr/lib/librknnmrt.so", UCLIBC_IMPORTS, UCLIBC_IMPORT_COUNT,
 *                  err, sizeof err) != 0) { puts(err); ... }
 *     int (*rknn_run)(uint32_t, void *) = (int (*)(uint32_t, void *))elf_symbol(&lib, "rknn_run");
 */
#ifndef ELF_LOADER_H
#define ELF_LOADER_H

#include <stddef.h>
#include <stdint.h>

/* one import the library may ask for: its name and the address to give it (a function, or for a
 * variable such as stdout: the variable's address) */
typedef struct {
    const char *name;
    void *addr;
} elf_import_t;

typedef struct {
    uint8_t *base;              /* load address (the library's vaddr 0) */
    size_t size;                /* bytes mapped from base */
    const void *symtab;         /* Elf32_Sym[], in the mapped image */
    const char *strtab;
    uint32_t n_symbols;
    char path[256];
} elf_lib_t;

/* Load the library at path. 0, or -1 with the reason in err. Runs its initialisers. */
int elf_load(elf_lib_t *lib, const char *path, const elf_import_t *imports, size_t n_imports,
             char *err, size_t errlen);

/* Address of a function / variable the library defines, or NULL. */
void *elf_symbol(const elf_lib_t *lib, const char *name);

/* Unmap it (its finalisers are not run: call only when nothing of it is in use). */
void elf_unload(elf_lib_t *lib);

#endif /* ELF_LOADER_H */
