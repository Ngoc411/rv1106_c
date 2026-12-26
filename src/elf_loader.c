/*
 * elf_loader.c: a minimal loader for one 32-bit ARM shared library (see elf_loader.h).
 */
#define _GNU_SOURCE
#include "elf_loader.h"

#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define PAGE 4096u
#define PAGE_DOWN(x) ((x) & ~(uintptr_t)(PAGE - 1))
#define PAGE_UP(x) (((x) + PAGE - 1) & ~(uintptr_t)(PAGE - 1))

#ifndef R_ARM_ABS32
#define R_ARM_ABS32 2
#endif
#ifndef R_ARM_GLOB_DAT
#define R_ARM_GLOB_DAT 21
#endif
#ifndef R_ARM_JUMP_SLOT
#define R_ARM_JUMP_SLOT 22
#endif
#ifndef R_ARM_RELATIVE
#define R_ARM_RELATIVE 23
#endif

#define ARM_NR_CACHEFLUSH 0x0f0002      /* ARM private syscall: make new code visible to the CPU */

static int fail(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (err != NULL && errlen > 0)
        vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return -1;
}

static int read_file(const char *path, uint8_t **data, size_t *size)
{
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        int e = errno ? errno : EINVAL;
        close(fd);
        errno = e;
        return -1;
    }
    uint8_t *buf = malloc((size_t)st.st_size);
    if (buf == NULL) {
        close(fd);
        errno = ENOMEM;
        return -1;
    }
    size_t got = 0;
    while (got < (size_t)st.st_size) {
        ssize_t n = read(fd, buf + got, (size_t)st.st_size - got);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0) {
            int e = n < 0 ? errno : EIO;
            free(buf);
            close(fd);
            errno = e;
            return -1;
        }
        got += (size_t)n;
    }
    close(fd);
    *data = buf;
    *size = got;
    return 0;
}

static void *find_import(const elf_import_t *imports, size_t n, const char *name, int *found)
{
    for (size_t i = 0; i < n; i++)
        if (strcmp(imports[i].name, name) == 0) {
            *found = 1;
            return imports[i].addr;
        }
    *found = 0;
    return NULL;
}

/* apply one table of REL relocations; missing strong imports are listed in `missing` */
static int relocate(elf_lib_t *lib, const Elf32_Rel *rel, size_t count, const elf_import_t *imports,
                    size_t n_imports, char *missing, size_t missing_len, char *err, size_t errlen)
{
    const Elf32_Sym *syms = lib->symtab;
    for (size_t i = 0; i < count; i++) {
        uint32_t type = ELF32_R_TYPE(rel[i].r_info);
        uint32_t sym = ELF32_R_SYM(rel[i].r_info);
        if (rel[i].r_offset + 4 > lib->size)
            return fail(err, errlen, "%s: relocation %u outside the image", lib->path, (unsigned)i);
        uint32_t *where = (uint32_t *)(lib->base + rel[i].r_offset);
        if (type == R_ARM_RELATIVE) {
            *where += (uint32_t)(uintptr_t)lib->base;
            continue;
        }
        if (type != R_ARM_ABS32 && type != R_ARM_GLOB_DAT && type != R_ARM_JUMP_SLOT)
            return fail(err, errlen, "%s: relocation type %u not supported", lib->path, (unsigned)type);
        if (sym >= lib->n_symbols)
            return fail(err, errlen, "%s: relocation symbol %u out of range", lib->path, (unsigned)sym);
        const Elf32_Sym *s = &syms[sym];
        const char *name = lib->strtab + s->st_name;
        uint32_t value;
        if (s->st_shndx != SHN_UNDEF) {
            value = (uint32_t)(uintptr_t)(lib->base + s->st_value);     /* defined in the library */
        } else {
            int found;
            void *addr = find_import(imports, n_imports, name, &found);
            if (!found && ELF32_ST_BIND(s->st_info) != STB_WEAK) {
                if (strstr(missing, name) == NULL && strlen(missing) + strlen(name) + 2 < missing_len) {
                    if (missing[0])
                        strcat(missing, " ");
                    strcat(missing, name);
                }
                continue;
            }
            value = (uint32_t)(uintptr_t)addr;      /* weak and not given: NULL */
        }
        if (type == R_ARM_ABS32)
            *where += value;
        else
            *where = value;
    }
    return 0;
}

int elf_load(elf_lib_t *lib, const char *path, const elf_import_t *imports, size_t n_imports,
             char *err, size_t errlen)
{
    memset(lib, 0, sizeof *lib);
    snprintf(lib->path, sizeof lib->path, "%s", path);

    uint8_t *file;
    size_t file_size;
    if (read_file(path, &file, &file_size) != 0)
        return fail(err, errlen, "%s: %s", path, strerror(errno));

    int rc = -1;
    const Elf32_Ehdr *eh = (const Elf32_Ehdr *)file;
    if (file_size < sizeof *eh || memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0) {
        fail(err, errlen, "%s: not an ELF file", path);
        goto out;
    }
    if (eh->e_ident[EI_CLASS] != ELFCLASS32 || eh->e_ident[EI_DATA] != ELFDATA2LSB ||
        eh->e_machine != EM_ARM || eh->e_type != ET_DYN) {
        fail(err, errlen, "%s: not a 32-bit little-endian ARM shared library", path);
        goto out;
    }
    if (eh->e_phentsize != sizeof(Elf32_Phdr) ||
        (size_t)eh->e_phoff + (size_t)eh->e_phnum * sizeof(Elf32_Phdr) > file_size) {
        fail(err, errlen, "%s: bad program headers", path);
        goto out;
    }
    const Elf32_Phdr *ph = (const Elf32_Phdr *)(file + eh->e_phoff);

    /* the address span of every PT_LOAD */
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    const Elf32_Phdr *dynamic = NULL;
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type == PT_LOAD) {
            if (ph[i].p_offset + ph[i].p_filesz > file_size || ph[i].p_filesz > ph[i].p_memsz) {
                fail(err, errlen, "%s: segment %d outside the file", path, i);
                goto out;
            }
            if (PAGE_DOWN(ph[i].p_vaddr) < lo)
                lo = PAGE_DOWN(ph[i].p_vaddr);
            if (PAGE_UP(ph[i].p_vaddr + ph[i].p_memsz) > hi)
                hi = PAGE_UP(ph[i].p_vaddr + ph[i].p_memsz);
        } else if (ph[i].p_type == PT_DYNAMIC) {
            dynamic = &ph[i];
        } else if (ph[i].p_type == PT_TLS) {
            fail(err, errlen, "%s: uses thread-local storage (not supported)", path);
            goto out;
        }
    }
    if (hi == 0 || lo != 0 || dynamic == NULL) {
        fail(err, errlen, "%s: no loadable segments at 0 or no dynamic section", path);
        goto out;
    }

    /* map the whole span read-write (zeroed: the .bss parts stay 0), copy the segments in */
    void *map = mmap(NULL, hi, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) {
        fail(err, errlen, "%s: mmap %lu bytes: %s", path, (unsigned long)hi, strerror(errno));
        goto out;
    }
    lib->base = map;
    lib->size = hi;
    for (int i = 0; i < eh->e_phnum; i++)
        if (ph[i].p_type == PT_LOAD)
            memcpy(lib->base + ph[i].p_vaddr, file + ph[i].p_offset, ph[i].p_filesz);

    /* the dynamic section */
    if (dynamic->p_vaddr + dynamic->p_memsz > lib->size) {
        fail(err, errlen, "%s: dynamic section outside the image", path);
        goto unmap;
    }
    const Elf32_Dyn *dyn = (const Elf32_Dyn *)(lib->base + dynamic->p_vaddr);
    uint32_t rel = 0, relsz = 0, jmprel = 0, pltrelsz = 0, pltrel = DT_REL, hash = 0;
    uint32_t init = 0, init_array = 0, init_arraysz = 0, symtab = 0, strtab = 0;
    for (; dyn->d_tag != DT_NULL; dyn++) {
        uint32_t v = dyn->d_un.d_val;
        switch (dyn->d_tag) {
        case DT_REL: rel = v; break;
        case DT_RELSZ: relsz = v; break;
        case DT_JMPREL: jmprel = v; break;
        case DT_PLTRELSZ: pltrelsz = v; break;
        case DT_PLTREL: pltrel = v; break;
        case DT_HASH: hash = v; break;
        case DT_SYMTAB: symtab = v; break;
        case DT_STRTAB: strtab = v; break;
        case DT_INIT: init = v; break;
        case DT_INIT_ARRAY: init_array = v; break;
        case DT_INIT_ARRAYSZ: init_arraysz = v; break;
        case DT_RELA:
            fail(err, errlen, "%s: RELA relocations (not ARM32 style)", path);
            goto unmap;
        case DT_TEXTREL:
            fail(err, errlen, "%s: text relocations (not supported)", path);
            goto unmap;
        default: break;
        }
    }
    if (symtab == 0 || strtab == 0 || hash == 0 || pltrel != DT_REL) {
        fail(err, errlen, "%s: missing symbol table / string table / hash table", path);
        goto unmap;
    }
    lib->symtab = lib->base + symtab;
    lib->strtab = (const char *)(lib->base + strtab);
    lib->n_symbols = ((const uint32_t *)(lib->base + hash))[1];      /* nchain = symbol count */

    char missing[512] = "";
    if (relocate(lib, (const Elf32_Rel *)(lib->base + rel), relsz / sizeof(Elf32_Rel), imports,
                 n_imports, missing, sizeof missing, err, errlen) != 0 ||
        relocate(lib, (const Elf32_Rel *)(lib->base + jmprel), pltrelsz / sizeof(Elf32_Rel), imports,
                 n_imports, missing, sizeof missing, err, errlen) != 0)
        goto unmap;
    if (missing[0]) {
        fail(err, errlen, "%s needs functions this program does not give it: %s", path, missing);
        goto unmap;
    }

    /* final protections per segment (a page two segments share gets both) */
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD)
            continue;
        int prot = (ph[i].p_flags & PF_R ? PROT_READ : 0) | (ph[i].p_flags & PF_W ? PROT_WRITE : 0) |
                   (ph[i].p_flags & PF_X ? PROT_EXEC : 0);
        uintptr_t a = PAGE_DOWN(ph[i].p_vaddr), b = PAGE_UP(ph[i].p_vaddr + ph[i].p_memsz);
        for (int j = 0; j < eh->e_phnum; j++) {
            if (j == i || ph[j].p_type != PT_LOAD)
                continue;
            uintptr_t c = PAGE_DOWN(ph[j].p_vaddr), d = PAGE_UP(ph[j].p_vaddr + ph[j].p_memsz);
            if (c < b && a < d)
                prot |= (ph[j].p_flags & PF_R ? PROT_READ : 0) | (ph[j].p_flags & PF_W ? PROT_WRITE : 0) |
                        (ph[j].p_flags & PF_X ? PROT_EXEC : 0);
        }
        if (mprotect(lib->base + a, b - a, prot) != 0) {
            fail(err, errlen, "%s: mprotect: %s", path, strerror(errno));
            goto unmap;
        }
        if (prot & PROT_EXEC)
            syscall(ARM_NR_CACHEFLUSH, lib->base + a, lib->base + b, 0);
    }

    /* initialisers: DT_INIT, then DT_INIT_ARRAY (already relocated) */
    if (init != 0)
        ((void (*)(void))(void *)(lib->base + init))();
    if (init_array != 0) {
        const uint32_t *fn = (const uint32_t *)(lib->base + init_array);
        for (uint32_t i = 0; i < init_arraysz / 4; i++)
            if (fn[i] != 0 && fn[i] != UINT32_MAX)
                ((void (*)(void))(uintptr_t)fn[i])();
    }
    rc = 0;
    goto out;

unmap:
    munmap(lib->base, lib->size);
    lib->base = NULL;
    lib->size = 0;
out:
    free(file);
    return rc;
}

void *elf_symbol(const elf_lib_t *lib, const char *name)
{
    if (lib->base == NULL)
        return NULL;
    const Elf32_Sym *syms = lib->symtab;
    for (uint32_t i = 1; i < lib->n_symbols; i++) {
        const Elf32_Sym *s = &syms[i];
        int type = ELF32_ST_TYPE(s->st_info);
        if (s->st_shndx == SHN_UNDEF || (type != STT_FUNC && type != STT_OBJECT))
            continue;
        if (ELF32_ST_BIND(s->st_info) == STB_LOCAL)
            continue;
        if (strcmp(lib->strtab + s->st_name, name) == 0)
            return lib->base + s->st_value;
    }
    return NULL;
}

void elf_unload(elf_lib_t *lib)
{
    if (lib->base != NULL)
        munmap(lib->base, lib->size);
    lib->base = NULL;
    lib->size = 0;
}
