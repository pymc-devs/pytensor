/*
 * C interface to functions compiled by PyTensor's LLVM backend.
 *
 * A consumer (e.g. a sampler written in Rust or C) gets two things from Python:
 *
 *     fn  = program.c_function()                   # address of a PtFunction (new reference)
 *     api = program.c_api_table()                  # address of the matching PtFunctionApi
 *
 * where `program` is `f.maker.linker.program` of a function compiled with mode
 * "LLVM" (the table is also `pytensor_llvm.runtime.c_api_table()`).
 *
 * Everything else goes through the function table, so nothing has to link against the
 * extension. Typical use from one sampler thread:
 *
 *     PtSession *s = api->session_new(fn);          // one per caller (e.g. per chain)
 *     for (...) {
 *         if (api->call(s, inputs, outputs) != 0) {
 *             if (!(api->error_flags(s) & PT_RECOVERABLE))
 *                 fprintf(stderr, "%s\n", api->last_error(s));
 *         }
 *     }
 *     api->session_free(s);
 *     api->function_decref(fn);
 *
 * Threads: a PtFunction is immutable and may be shared; a PtSession must only be used by
 * one thread at a time. No Python or GIL is involved in `call`. A session is everything
 * one caller (e.g. one sampler chain) needs to run the function: the memory of its
 * calls and its context (scratch space, errors, the random state; see `seed`).
 */
#ifndef PYTENSOR_LLVM_H
#define PYTENSOR_LLVM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PT_ABI_VERSION 1
#define PT_API_VERSION 5

/* dtype codes */
enum {
    PT_FLOAT64 = 0,
    PT_FLOAT32 = 1,
    PT_INT64 = 2,
    PT_INT32 = 3,
    PT_INT16 = 4,
    PT_INT8 = 5,
    PT_UINT8 = 6,
    PT_BOOL = 7, /* one byte, 0 or 1 */
    PT_UINT16 = 8,
    PT_UINT32 = 9,
    PT_UINT64 = 10,
};

typedef struct PtBuffer PtBuffer;       /* refcounted memory owned by the runtime */
typedef struct PtFunction PtFunction;   /* a compiled function, refcounted, immutable */
typedef struct PtSession PtSession;     /* one caller's session (memory, context) */

/* Same struct as in the kernel ABI. Strides are in bytes. The caller sets ndim and dtype
 * of every array it passes, outputs included. */
typedef struct {
    char *data;
    int64_t *shape;
    int64_t *strides;
    PtBuffer *owner; /* the buffer data is in, or NULL */
    int32_t ndim;
    int32_t dtype; /* a dtype code (PT_FLOAT64, ...) */
    int32_t flags; /* 0 when passed; PT_OWNED: the caller holds a reference to owner */
} PtArray;

/*
 * The kinds of error (error_kind). The exception a Python call raises is the class of
 * the place that failed (error_exception) when Python knows it, else the kind's.
 */
#define PT_ERR_RUNTIME 1   /* an internal error: a bug, out of memory (RuntimeError) */
#define PT_ERR_VALUE 2     /* invalid values in the computation (ValueError) */
#define PT_ERR_INDEX 3     /* an index out of bounds (IndexError) */
#define PT_ERR_LINALG 4    /* a singular matrix, no convergence (LinAlgError) */
#define PT_ERR_ASSERTION 5 /* a failed assertion, e.g. CheckAndRaise (AssertionError) */
#define PT_ERR_ARGUMENT 6  /* the arguments of `call` don't match the function: dtypes,
                              ranks, static shapes, overlapping outputs (ValueError) */

/* error_flags: the caller may reject the point it evaluated and go on, as a sampler
 * counts a divergence. The session stays usable after any error; this says whether
 * retrying makes sense. Linear algebra failures are recoverable, and the exceptions of
 * CheckAndRaise nodes the function was compiled to treat so (the
 * `recoverable_exceptions` option, e.g. PyMC's ParameterValueError). */
#define PT_RECOVERABLE 1

/* PtArray.flags. The C API only sets PT_OWNED; the others are for kernels. */
#define PT_WANT_SCRATCH 1 /* in: the caller asks for scratch memory for an output */
#define PT_OWNED 2        /* out: the caller holds one reference to owner */
#define PT_SCRATCH 4      /* out: data is scratch memory the caller frees */
#define PT_PROVIDED 8     /* in: the caller provides the output's memory */

typedef struct {
    int32_t dtype;
    int32_t ndim;
    /* static length per axis, -1 if only known at runtime; valid while the
     * PtFunction is alive */
    const int64_t *static_shape;
} PtTypeInfo;

typedef struct {
    uint32_t abi_version; /* PT_ABI_VERSION */
    uint32_t api_version; /* PT_API_VERSION */

    void (*function_incref)(const PtFunction *fn);
    void (*function_decref)(const PtFunction *fn);
    size_t (*n_inputs)(const PtFunction *fn);
    size_t (*n_outputs)(const PtFunction *fn);
    /* 0 on success, nonzero if i is out of range */
    int32_t (*input_type)(const PtFunction *fn, size_t i, PtTypeInfo *out);
    int32_t (*output_type)(const PtFunction *fn, size_t i, PtTypeInfo *out);

    /* The session keeps a reference to fn. */
    PtSession *(*session_new)(const PtFunction *fn);
    void (*session_free)(PtSession *s);

    /*
     * Run the function. Returns 0 on success, otherwise 1; what failed is the error
     * of s (the error functions below; api_version >= 5, before a PT_ERR_* code).
     * Argument checks below fail with kind PT_ERR_ARGUMENT.
     *
     * inputs[i]: data, shape and strides of input i, with the ndim and dtype that
     *   input_type reports. Checked: ndim, dtype, static shapes, non-negative lengths,
     *   non-NULL data for non-empty arrays, alignment of data and strides to the
     *   itemsize. NOT checked (the caller's responsibility): that shape and strides
     *   have ndim entries, and that the memory described really exists and holds
     *   elements of that dtype. The runtime never writes to inputs.
     *
     * outputs[k], with the ndim and dtype that output_type reports (checked), chosen
     * per output by the caller:
     *   - provided (data != NULL): shape must point to the expected shape (checked),
     *     strides to the strides to write with. The result is written there: directly by
     *     the producing kernel when the strides match what the planner chose (usually
     *     C-contiguous), otherwise via one copy. owner is left untouched. Provided
     *     outputs must not overlap any input or each other (checked).
     *   - runtime-allocated (data == NULL): shape and strides must point to caller
     *     arrays of length ndim; the runtime fills them, sets data, sets owner to a
     *     new reference the caller releases with buffer_decref, and sets flags to
     *     PT_OWNED.
     */
    int32_t (*call)(PtSession *s, const PtArray *inputs, PtArray *outputs);

    /* Everything about the error of the last call in s, as one line of UTF-8:
     * "<exception> in <origin>: <message>: <detail> (at step 2, iteration 37 > step 0)";
     * NULL if the call succeeded. Valid until the next call in s, as everything the
     * error functions return. */
    const char *(*last_error)(const PtSession *s);

    void (*buffer_decref)(PtBuffer *buf);

    /*
     * Restart the random state of session `s` from `seed` (api_version >= 2). A session
     * has one random state: everything a call runs draws from it, in order, so calls
     * in a seeded session are reproducible. Unseeded sessions start from process
     * entropy.
     */
    void (*seed)(PtSession *s, uint64_t seed);

    /*
     * Allow (nonzero, the default) or forbid parallel loops on the runtime's thread
     * pool for calls in session `s` (api_version >= 3), e.g. forbid when every core already
     * runs a chain. Results, random draws included, are the same either way.
     */
    void (*set_parallel)(PtSession *s, int32_t on);

    /*
     * The parts of the error of the last call in s (api_version >= 5). If the call
     * succeeded: kind and flags 0, the strings NULL, the path empty.
     */
    int32_t (*error_kind)(const PtSession *s);   /* PT_ERR_VALUE, ... */
    uint32_t (*error_flags)(const PtSession *s); /* PT_RECOVERABLE */
    /* the qualified name of the exception class, e.g.
     * "pymc.logprob.utils.ParameterValueError", or the builtin's, e.g. "ValueError" */
    const char *(*error_exception)(const PtSession *s);
    /* the node that failed, e.g. "Cholesky{lower=True}"; "call" for the arguments of
     * call */
    const char *(*error_origin)(const PtSession *s);
    /*
     * The path to the failure: one frame per level, outermost first. The first level
     * is a step of the function; each further one a step of the inner graph of the
     * node before, a Scan's body or an OpFromGraph's graph. Python maps a path to the
     * nodes with `program.path_nodes`. 0 levels: the error is outside the function's
     * steps, e.g. in the arguments of call.
     */
    size_t (*error_path_len)(const PtSession *s);
    /* The frame of level `level`: the failing step of that level, and the iteration of
     * that step's loop that failed (a Scan's iteration, a Blockwise's batch index; -1
     * if none). Either out-pointer may be NULL. 0 on success, nonzero if level is out
     * of range. */
    int32_t (*error_frame)(const PtSession *s, size_t level, int64_t *step,
                           int64_t *iteration);
} PtFunctionApi;

/* The function table, for programs linked with the runtime crate (exported packages);
 * Python hands it out as `c_api_table()`. */
const PtFunctionApi *ptl_function_api(void);

/*
 * For programs linked with the runtime crate instead of loaded from Python (an
 * exported package): make the function of a program from its kernel (a function with
 * the kernel ABI, whose config is unused) and its saved FunctionSignature (`len` bytes
 * at `signature`, a constant of the program). Returns a new reference, or NULL with a
 * message in `error` (`error_len` bytes, with the NUL).
 *
 * `release`, if not NULL, is called once nothing uses the program's code any more:
 * when the last reference to the function goes, or right away if the function can't
 * be made. It undoes the program's setup. A package's entry function calls this; a
 * host doesn't need to.
 */
const PtFunction *ptl_function_new(const void *kernel, const uint8_t *signature,
                                   size_t len, void (*release)(void),
                                   char *error, size_t error_len);

#ifdef __cplusplus
}
#endif

#endif /* PYTENSOR_LLVM_H */
