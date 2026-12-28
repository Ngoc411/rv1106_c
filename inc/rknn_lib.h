/* librknnmrt.so, shared by policy_rknn.c (one .rknn) and policy_npu.c (the split GRU folders).
 * A static program (POLICY_STATIC_RKNN, the Zig builds) maps the library with elf_loader.c, the others with dlopen. */
#ifndef RKNN_LIB_H
#define RKNN_LIB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef POLICY_STATIC_RKNN
#include "elf_loader.h"
#endif

/* The part of the librknnmrt ABI used here. Do not change the fields or their order. */
typedef uintptr_t rknn_context_t;
enum {
    QUERY_IO = 0, QUERY_INPUT = 1, QUERY_OUTPUT = 2, QUERY_VERSION = 5,
    QUERY_NATIVE_INPUT = 8, QUERY_NATIVE_OUTPUT = 9,
    TENSOR_NHWC = 1, TENSOR_NC1HWC2 = 2, TENSOR_INT16 = 4,
    QNT_NONE = 0, QNT_DFP = 1, QNT_AFFINE = 2, SYNC_TO_NPU = 1, SYNC_FROM_NPU = 2
};

typedef struct {
    uint32_t index, n_dims, dims[16];
    char name[256];
    uint32_t n_elems, size;
    int format, type, quantization;
    int8_t fractional_bits;
    int32_t zero;
    float scale;
    uint32_t w_stride, size_with_stride;
    uint8_t pass_through;
    uint32_t h_stride;
} rknn_attr_t;

typedef struct {
    void *address;
    uint64_t physical_address;
    int32_t fd, offset;
    uint32_t size, flags;
    void *private_data;
} rknn_mem_t;

_Static_assert(sizeof(rknn_attr_t) == 376 && offsetof(rknn_attr_t, scale) == 356, "RKNN tensor attribute ABI");

typedef struct {
#ifdef POLICY_STATIC_RKNN
    elf_lib_t library;
#else
    void *library;
#endif
    int (*init)(rknn_context_t *, void *, uint32_t, uint32_t, void *);
    int (*query)(rknn_context_t, int, void *, uint32_t);
    rknn_mem_t *(*create_mem)(rknn_context_t, uint32_t);
    int (*set_io_mem)(rknn_context_t, rknn_mem_t *, rknn_attr_t *);
    int (*mem_sync)(rknn_context_t, rknn_mem_t *, int);
    int (*run)(rknn_context_t, void *);
    int (*destroy_mem)(rknn_context_t, rknn_mem_t *);
    int (*destroy)(rknn_context_t);
} rknn_lib_t;

/* path: librknnmrt.so, NULL = the board's. error: POLICY_ERROR_SIZE bytes */
bool rknn_lib_open(rknn_lib_t *lib, const char *path, char *error);
void rknn_lib_close(rknn_lib_t *lib);
/* rknn_init on a file. *binary holds the model and must stay allocated until the context is destroyed. */
bool rknn_lib_load(const rknn_lib_t *lib, const char *path, rknn_context_t *context, void **binary, char *error);

#endif
