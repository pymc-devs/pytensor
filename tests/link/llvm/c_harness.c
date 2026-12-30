/* A C consumer of the PyTensor LLVM C API, used by test_c_api.py.
 * Only depends on pytensor_llvm.h; gets the API table and function from Python. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pytensor_llvm.h"

#define MAXD 32

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static size_t itemsize(int32_t dt) {
    switch (dt) {
    case PT_FLOAT64: case PT_INT64: return 8;
    case PT_FLOAT32: case PT_INT32: return 4;
    case PT_INT16: return 2;
    default: return 1;
    }
}

static double now_ns(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC); /* C11; MSVC has no clock_gettime */
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

/* Write the error of the last call of `s` to `err`, from its parts and then as one
 * line: "<exception> in <origin>[ recoverable] path step/iteration ... | <last_error>".
 * Returns its kind. */
static int describe_error(const PtFunctionApi *api, const PtSession *s, char *err,
                          size_t errlen) {
    int n = snprintf(err, errlen, "%s in %s%s path", api->error_exception(s),
                     api->error_origin(s),
                     api->error_flags(s) & PT_RECOVERABLE ? " recoverable" : "");
    size_t len = api->error_path_len(s);
    int64_t step, iteration;
    for (size_t k = 0; k < len && n >= 0 && (size_t)n < errlen; k++) {
        if (api->error_frame(s, k, &step, &iteration) != 0) return -2;
        n += snprintf(err + n, errlen - (size_t)n, " %lld/%lld", (long long)step,
                      (long long)iteration);
    }
    if (api->error_frame(s, len, &step, &iteration) == 0) return -3;
    if (n >= 0 && (size_t)n < errlen)
        snprintf(err + n, errlen - (size_t)n, " | %s", api->last_error(s));
    return api->error_kind(s);
}

/* One call; outputs as given by the caller (provided or data == NULL). Returns 0, or
 * the kind of the error, which it writes to `err`. */
EXPORT int pt_run_once(const PtFunctionApi *api, const PtFunction *fn, const PtArray *inputs,
                PtArray *outputs, char *err, size_t errlen) {
    PtSession *s = api->session_new(fn);
    int rc = api->call(s, inputs, outputs);
    if (rc != 0) rc = describe_error(api, s, err, errlen);
    else if (api->last_error(s) != NULL || api->error_kind(s) != 0 ||
             api->error_exception(s) != NULL || api->error_path_len(s) != 0)
        rc = -1;
    api->session_free(s);
    return rc;
}

/* Average ns per call over `iters` calls on one state.
 * provided != 0: output buffers are allocated once here (shapes from a first call) and
 *                reused, as a sampler would do.
 * provided == 0: the runtime allocates outputs on every call; we release them. */
EXPORT double pt_bench(const PtFunctionApi *api, const PtFunction *fn, const PtArray *inputs,
                int provided, long iters, char *err, size_t errlen) {
    if (api->abi_version != PT_ABI_VERSION) {
        snprintf(err, errlen, "ABI version mismatch");
        return -1;
    }
    size_t nout = api->n_outputs(fn);
    PtArray *outs = calloc(nout, sizeof(PtArray));
    int64_t *shapes = calloc(nout * MAXD, sizeof(int64_t));
    int64_t *strides = calloc(nout * MAXD, sizeof(int64_t));
    void **bufs = calloc(nout, sizeof(void *));
    PtSession *s = api->session_new(fn);
    double result = -1;

    for (size_t k = 0; k < nout; k++) {
        PtTypeInfo t;
        api->output_type(fn, k, &t);
        outs[k].ndim = t.ndim;
        outs[k].dtype = t.dtype;
        outs[k].shape = shapes + k * MAXD;
        outs[k].strides = strides + k * MAXD;
    }
    /* first call with runtime-allocated outputs tells us the output shapes */
    if (api->call(s, inputs, outs) != 0) {
        describe_error(api, s, err, errlen);
        goto done;
    }
    for (size_t k = 0; k < nout; k++) {
        api->buffer_decref(outs[k].owner);
        outs[k].owner = NULL;
        outs[k].flags = 0;
        outs[k].data = NULL;
        if (provided) {
            PtTypeInfo t;
            api->output_type(fn, k, &t);
            size_t isz = itemsize(t.dtype), n = 1;
            for (int d = (int)outs[k].ndim - 1; d >= 0; d--) {
                outs[k].strides[d] = (int64_t)(n * isz); /* C-contiguous */
                n *= (size_t)outs[k].shape[d];
            }
            bufs[k] = aligned_alloc(64, ((n * isz + 63) / 64) * 64 + 64);
            outs[k].data = bufs[k];
        }
    }
    for (int warm = 0; warm < 2; warm++) {
        double t0 = now_ns();
        long n = warm ? iters : iters / 10 + 1;
        for (long i = 0; i < n; i++) {
            if (api->call(s, inputs, outs) != 0) {
                describe_error(api, s, err, errlen);
                goto done;
            }
            if (!provided) {
                for (size_t k = 0; k < nout; k++) {
                    api->buffer_decref(outs[k].owner);
                    outs[k].owner = NULL;
                    outs[k].flags = 0;
                    outs[k].data = NULL;
                }
            }
        }
        result = (now_ns() - t0) / (double)n;
    }
done:
    api->session_free(s);
    for (size_t k = 0; k < nout; k++) free(bufs[k]);
    free(bufs);
    free(outs);
    free(shapes);
    free(strides);
    return result;
}
