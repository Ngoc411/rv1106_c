/* Loading librknnmrt.so and .rknn files. See rknn_lib.h. */
#include "rknn_lib.h"
#include "policy_mlp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef POLICY_STATIC_RKNN
#include "uclibc_compat.h"
#else
#include <dlfcn.h>
#endif

static bool load_library(rknn_lib_t *lib, const char *path, char *error)
{
#ifdef POLICY_STATIC_RKNN
    return elf_load(&lib->library, path, UCLIBC_IMPORTS, UCLIBC_IMPORT_COUNT, error, POLICY_ERROR_SIZE) == 0;
#else
    lib->library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib->library)
        snprintf(error, POLICY_ERROR_SIZE, "%s", dlerror());
    return lib->library != NULL;
#endif
}

static void *symbol(const rknn_lib_t *lib, const char *name)
{
#ifdef POLICY_STATIC_RKNN
    return elf_symbol(&lib->library, name);
#else
    return dlsym(lib->library, name);
#endif
}

bool rknn_lib_open(rknn_lib_t *lib, const char *path, char *error)
{
    const char *paths[] = {"/oem/usr/lib/librknnmrt.so", "/usr/lib/librknnmrt.so", "librknnmrt.so"};
    if (path) {
        if (!load_library(lib, path, error))
            return false;
    } else {
        bool found = false;
        char reason[POLICY_ERROR_SIZE];
        error[0] = 0;
        for (size_t i = 0; !found && i < sizeof(paths) / sizeof(*paths); ++i) {
            found = load_library(lib, paths[i], reason);
            if (!found) {
                size_t used = strlen(error);
                snprintf(error + used, POLICY_ERROR_SIZE - used, "%s%.150s", used ? "; " : "", reason);
            }
        }
        if (!found)
            return false;
    }
#define LOAD(name) do { \
        lib->name = (__typeof__(lib->name))symbol(lib, "rknn_" #name); \
        if (!lib->name) { \
            snprintf(error, POLICY_ERROR_SIZE, "RKNN runtime does not export rknn_" #name); \
            return false; \
        } \
    } while (0)
    LOAD(init);
    LOAD(query);
    LOAD(create_mem);
    LOAD(set_io_mem);
    LOAD(mem_sync);
    LOAD(run);
    LOAD(destroy_mem);
    LOAD(destroy);
#undef LOAD
    return true;
}

void rknn_lib_close(rknn_lib_t *lib)
{
#ifdef POLICY_STATIC_RKNN
    elf_unload(&lib->library);
#else
    if (lib->library)
        dlclose(lib->library);
#endif
    memset(lib, 0, sizeof(*lib));
}

bool rknn_lib_load(const rknn_lib_t *lib, const char *path, rknn_context_t *context, void **binary, char *error)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot open RKNN model %.400s", path);
        return false;
    }
    long length = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (length > 0 && (unsigned long)length <= UINT32_MAX && fseek(f, 0, SEEK_SET) == 0)
        *binary = malloc((size_t)length);
    bool read_ok = *binary && fread(*binary, 1, (size_t)length, f) == (size_t)length;
    fclose(f);
    if (!read_ok) {
        snprintf(error, POLICY_ERROR_SIZE, "cannot read RKNN model %.400s", path);
        return false;
    }
    int code = lib->init(context, *binary, (uint32_t)length, 0, NULL);
    if (code != 0) {
        *context = 0;
        snprintf(error, POLICY_ERROR_SIZE, "rknn_init failed (%d) for %.400s", code, path);
        return false;
    }
    return true;
}
