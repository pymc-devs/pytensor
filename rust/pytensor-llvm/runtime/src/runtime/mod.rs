//! The runtime, and the context of a call.
//!
//! * The **runtime** is process-wide: the table of runtime functions (`PtRuntime`, what
//!   kernels reach through `ctx->rt` and generated code links against as `ptl_rt_<name>`)
//!   and the state behind it (the JIT, the thread pool).
//! * A **context** (`PtCtx`) belongs to a session: errors, scratch memory and the random
//!   state of everything one call runs.
//!
//! ```c
//! typedef struct {
//!     uint32_t version;
//!     void *(*alloc)(PtCtx *, size_t bytes, size_t align, PtBuffer **owner);
//!     void  (*buffer_incref)(PtCtx *, PtBuffer *);
//!     void  (*buffer_decref)(PtCtx *, PtBuffer *);
//!     void *(*scratch)(PtCtx *, size_t bytes);    // 64-byte aligned, valid until the task ends
//!     void  (*fail)(PtCtx *, const PtErrorSite *site, const char *detail, size_t len);
//!     int64_t (*scratch_mark)(PtCtx *);
//!     void  (*scratch_release)(PtCtx *, int64_t mark);
//!     ...                                          // see `runtime_functions!`
//!     void  (*scratch_free)(PtCtx *, void *p);   // give up one piece of scratch
//!     void  (*error_frame)(PtCtx *, int64_t step);
//!     uint64_t (*clock_ns)(void);
//!     void  (*counter_add)(uint64_t *counter, uint64_t n);
//!     ...
//!     void  (*error_iteration)(PtCtx *, int64_t iteration, int32_t drop_frames);
//! } PtRuntime;
//! ```
//!
//! Scratch: `rt->scratch(ctx, n)` hands out temporary memory (e.g. faer's work space)
//! that is valid until the task ends. It comes from an arena owned by the context: the
//! arena keeps its largest size, so after the first call a kernel's scratch requests
//! don't allocate. Several requests per kernel are fine; they never move earlier ones.
//! `rt->scratch_free(ctx, p)` gives up one piece early (generated code frees each of
//! its temporaries, so LLVM sees where they end); whatever isn't freed goes at the next
//! release of an earlier mark.

pub mod error;
pub mod math;
pub mod parallel;
pub mod random;

use crate::abi::{ABI_VERSION, OwnedBuf, PT_OWNED, PT_SCRATCH, PT_WANT_SCRATCH, PtBuffer};
pub use error::{
    ERR_ARGUMENT, ERR_ASSERTION, ERR_INDEX, ERR_LINALG, ERR_RUNTIME, ERR_VALUE, ErrorState,
    PT_RECOVERABLE, PtErrorFrame, PtErrorSite, SITE_ALLOC,
};
use std::alloc::{Layout, alloc, dealloc};
use std::ffi::c_char;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Defines the runtime function table (`PtRuntime`, what kernels reach through
/// `ctx->rt`), its static instance, and the JIT symbol names (`ptl_rt_<name>`) that
/// generated code links against: one list, so the two can't drift. Append only: numba
/// fall-backs read `alloc` at a fixed offset.
macro_rules! runtime_functions {
    ($($(#[$doc:meta])* $name:ident: fn($($arg:ident: $ty:ty),*) $(-> $ret:ty)? = $f:path;)*) => {
        #[repr(C)]
        pub struct PtRuntime {
            pub version: u32,
            $($(#[$doc])* pub $name: unsafe extern "C" fn($($ty),*) $(-> $ret)?,)*
        }

        /// The functions under their symbols (`ptl_rt_<name>`), for code linked with the
        /// runtime instead of the JIT: an exported package.
        pub mod symbols {
            #[allow(unused_imports)]
            use super::*;
            $(
                /// # Safety
                /// The contract of the runtime function it forwards to.
                #[unsafe(export_name = concat!("ptl_rt_", stringify!($name)))]
                pub unsafe extern "C" fn $name($($arg: $ty),*) $(-> $ret)? {
                    // SAFETY: the caller's, as the function's contract says.
                    unsafe { $f($($arg),*) }
                }
            )*
        }

        const FUNCTIONS: PtRuntime = PtRuntime { version: ABI_VERSION, $($name: $f,)* };

        impl PtRuntime {
            /// `(ptl_rt_<name>, address)` for every function, for the JIT.
            pub fn symbols(&self) -> Vec<(&'static str, usize)> {
                vec![$((concat!("ptl_rt_", stringify!($name)), self.$name as *const () as usize),)*]
            }

            /// `(name, offset)` of every function in the table, for code that reaches
            /// them through `ctx->rt` (numba kernels).
            pub fn offsets() -> Vec<(&'static str, usize)> {
                vec![$((stringify!($name), std::mem::offset_of!(PtRuntime, $name)),)*]
            }
        }
    };
}

runtime_functions! {
    /// A new buffer of `bytes` (aligned to `align`); `*owner` gets its one reference.
    /// NULL with the error set if it can't be allocated.
    alloc: fn(ctx: *mut PtCtx, bytes: usize, align: usize, owner: *mut *mut PtBuffer) -> *mut u8 = rt_alloc;
    buffer_incref: fn(ctx: *mut PtCtx, buffer: *mut PtBuffer) = rt_incref;
    buffer_decref: fn(ctx: *mut PtCtx, buffer: *mut PtBuffer) = rt_decref;
    /// Scratch memory (64-byte aligned) until the task ends, or until a
    /// `scratch_release` of an earlier mark.
    scratch: fn(ctx: *mut PtCtx, bytes: usize) -> *mut u8 = rt_scratch;
    /// Fail at the site (`crate::runtime::error`), with `len` bytes of detail (may
    /// be null if `len` is 0).
    fail: fn(ctx: *mut PtCtx, site: *const PtErrorSite, detail: *const c_char, len: usize) = rt_fail;
    /// The current scratch position; `scratch_release` frees what was taken since.
    scratch_mark: fn(ctx: *mut PtCtx) -> i64 = rt_scratch_mark;
    scratch_release: fn(ctx: *mut PtCtx, mark: i64) = rt_scratch_release;
    /// Random numbers from the context's random state (`crate::runtime::random`).
    rng_u64: fn(ctx: *mut PtCtx) -> u64 = crate::runtime::random::rng_u64;
    rng_uniform: fn(ctx: *mut PtCtx) -> f64 = crate::runtime::random::rng_uniform;
    rng_normal: fn(ctx: *mut PtCtx) -> f64 = crate::runtime::random::rng_normal;
    rng_fill_uniform: fn(ctx: *mut PtCtx, out: *mut f64, n: i64) = crate::runtime::random::rng_fill_uniform;
    rng_fill_normal: fn(ctx: *mut PtCtx, out: *mut f64, n: i64) = crate::runtime::random::rng_fill_normal;
    rng_gamma: fn(ctx: *mut PtCtx, shape: f64) -> f64 = crate::runtime::random::rng_gamma;
    rng_beta: fn(ctx: *mut PtCtx, a: f64, b: f64) -> f64 = crate::runtime::random::rng_beta;
    rng_poisson: fn(ctx: *mut PtCtx, lam: f64) -> i64 = crate::runtime::random::rng_poisson;
    rng_binomial: fn(ctx: *mut PtCtx, n: i64, p: f64) -> i64 = crate::runtime::random::rng_binomial;
    /// `parallel_for(ctx, n, grain, body, captures)`: chunks of `0..n` on the runtime's
    /// thread pool (`crate::runtime::parallel`).
    parallel_for: fn(ctx: *mut PtCtx, n: i64, grain: i64, body: crate::runtime::parallel::BodyFn, captures: *const u8) -> i32 = crate::runtime::parallel::rt_parallel_for;
    /// Give up the scratch memory `p` (a result of `scratch`). Anything else, null and
    /// memory already released are ignored. The memory is reused once everything
    /// taken after it is freed too (or released).
    scratch_free: fn(ctx: *mut PtCtx, p: *mut u8) = rt_scratch_free;
    /// The error passes up through a level of the program, which failed at `step`.
    error_frame: fn(ctx: *mut PtCtx, step: i64) = rt_error_frame;
    /// Nanoseconds on a monotonic clock (profiling).
    clock_ns: fn() -> u64 = rt_clock_ns;
    /// Add to a counter, atomically (profiling: calls may run concurrently).
    counter_add: fn(counter: *mut u64, n: u64) = rt_counter_add;
    /// 32 random bits (with `rng_u64` and `rng_uniform`, numpy's `bitgen_t`
    /// interface: numba kernels draw through it).
    rng_u32: fn(ctx: *mut PtCtx) -> u32 = crate::runtime::random::rng_u32;
    /// The memory of an output of `bytes` (aligned to `align`, at most 64), of the
    /// kind the output's `*flags` ask for (`crate::abi`): scratch memory for
    /// `PT_WANT_SCRATCH`, else a new buffer, whose reference goes to `*owner`. The
    /// flags then say which (`PT_SCRATCH` or `PT_OWNED`). NULL with the error set if
    /// it can't be allocated.
    alloc_result: fn(ctx: *mut PtCtx, bytes: usize, align: usize, flags: *mut i32, owner: *mut *mut PtBuffer) -> *mut u8 = rt_alloc_result;
    /// Free what an output holds, by its `data`, `owner` and `flags` (`crate::abi`): the
    /// reference to `owner` for `PT_OWNED`, the scratch memory at `data` for
    /// `PT_SCRATCH`, nothing else.
    release: fn(ctx: *mut PtCtx, data: *mut u8, owner: *mut PtBuffer, flags: i32) = rt_release;
    /// The error passes out of an iteration of a loop: the next frame takes it. With
    /// `drop_frames` nonzero, the frames recorded so far are dropped
    /// (`ErrorState::iteration`).
    error_iteration: fn(ctx: *mut PtCtx, iteration: i64, drop_frames: i32) = rt_error_iteration;
}

/// The process-wide runtime: the function table every context points to, and the
/// process-wide state behind it (the thread pool; later e.g. device contexts). Starts
/// with the table, so `ctx->rt` is both. The JIT is not part of it: it belongs to
/// whatever compiles (`pytensor_llvm::jit`).
#[repr(C)]
pub struct Runtime {
    pub functions: PtRuntime,
    /// the thread pool for parallel loops, and its size (0: not chosen yet)
    #[cfg(feature = "parallel")]
    pool: std::sync::OnceLock<rayon::ThreadPool>,
    n_threads: AtomicUsize,
}

static RUNTIME: Runtime = Runtime {
    functions: FUNCTIONS,
    #[cfg(feature = "parallel")]
    pool: std::sync::OnceLock::new(),
    n_threads: AtomicUsize::new(0),
};

pub fn runtime() -> &'static Runtime {
    &RUNTIME
}

impl Runtime {
    /// The thread pool parallel loops run on. Its size is fixed when first used:
    /// `set_threads`, else `PYTENSOR_LLVM_THREADS`, else rayon's default (one per CPU).
    #[cfg(feature = "parallel")]
    pub fn pool(&self) -> &rayon::ThreadPool {
        self.pool.get_or_init(|| {
            let want = self.n_threads.load(Ordering::Relaxed);
            let env = std::env::var("PYTENSOR_LLVM_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let n = if want > 0 { want } else { env };
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("pytensor-llvm-{i}"))
                .build()
                .expect("failed to create the thread pool");
            self.n_threads
                .store(pool.current_num_threads(), Ordering::Relaxed);
            pool
        })
    }

    /// The number of threads parallel loops use: one without the `parallel` feature.
    pub fn threads(&self) -> usize {
        #[cfg(feature = "parallel")]
        return self.pool().current_num_threads();
        #[cfg(not(feature = "parallel"))]
        return 1;
    }

    /// Run `f` on one of the pool's threads and wait for it, so that the parallel work
    /// it starts stays on the pool (see `Function::runs_on_pool`). Without the
    /// `parallel` feature, on the calling thread.
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        #[cfg(feature = "parallel")]
        return self.pool().install(f);
        #[cfg(not(feature = "parallel"))]
        return f();
    }

    /// faer's parallelism on the pool's threads (`install`): `Par::Seq` without the
    /// `parallel` feature.
    pub fn faer_par(&self) -> faer::Par {
        #[cfg(feature = "parallel")]
        return faer::Par::rayon(self.threads());
        #[cfg(not(feature = "parallel"))]
        return faer::Par::Seq;
    }

    /// Choose the pool's size; only before it is first used. Without the `parallel`
    /// feature, only one thread.
    #[cfg(not(feature = "parallel"))]
    pub fn set_threads(&self, n: usize) -> Result<(), String> {
        if n <= 1 {
            Ok(())
        } else {
            Err("the runtime was built without the thread pool (feature `parallel`)".into())
        }
    }

    /// Choose the pool's size; only before it is first used.
    #[cfg(feature = "parallel")]
    pub fn set_threads(&self, n: usize) -> Result<(), String> {
        if let Some(p) = self.pool.get() {
            return if p.current_num_threads() == n {
                Ok(())
            } else {
                Err(format!(
                    "the thread pool already has {} threads",
                    p.current_num_threads()
                ))
            };
        }
        self.n_threads.store(n, Ordering::Relaxed);
        Ok(())
    }
}

// ------------------------------------------------------------------ the call context

/// The context of a call: per session (one per thread or chain, owned by the
/// caller through its session), shared by everything the call runs, subprograms
/// included. Kernels see only `rt`.
#[repr(C)]
pub struct PtCtx {
    pub rt: *const PtRuntime,
    // runtime-private state below
    pub error: ErrorState,
    scratch: Scratch,
    /// positions handed out by `scratch_mark` (tokens are indices)
    marks: Vec<ScratchMark>,
    /// the session's random state: everything the call runs draws from it, in
    /// order (`seed` makes the draws reproducible)
    pub rng: rand_xoshiro::Xoshiro256PlusPlus,
    /// may parallel loops of this session use the thread pool? (Results are
    /// the same either way.)
    pub parallel: bool,
    /// buffer references taken minus given up through the runtime functions (`alloc`,
    /// `buffer_incref`, `buffer_decref`): what the call boundary's memory check counts
    pub buffers: i64,
}

/// Bump arena behind `scratch`.
///
/// One persistent block. A request that doesn't fit gets its own overflow block (so
/// earlier pointers stay valid); when everything is released, the persistent block is
/// regrown to the peak demand, so the next use fits without allocating.
///
/// Pieces are freed one by one (`free`, in any order) or all after a mark (`release`).
/// The arena only moves back over pieces that are all freed: one freed below a live one
/// waits for that one.
struct Scratch {
    block: *mut u8,
    cap: usize,
    off: usize,
    overflow: Vec<(*mut u8, usize)>,
    overflow_bytes: usize,
    peak: usize,
    /// the pieces handed out and not released yet, oldest first
    live: Vec<Piece>,
}

/// A position of the arena: everything handed out before it.
#[derive(Clone, Copy)]
struct ScratchMark {
    off: usize,
    n_overflow: usize,
    overflow_bytes: usize,
    n_live: usize,
}

struct Piece {
    ptr: *mut u8,
    /// the arena's position before the piece
    before: ScratchMark,
    freed: bool,
    /// a result (`alloc_result`): its owner frees it, not the release of a mark the
    /// code that made it took (`PtCtx::scratch_release_work`)
    result: bool,
}

const SCRATCH_ALIGN: usize = 64;

impl Scratch {
    fn new() -> Self {
        Scratch {
            block: std::ptr::null_mut(),
            cap: 0,
            off: 0,
            overflow: Vec::new(),
            overflow_bytes: 0,
            peak: 0,
            live: Vec::new(),
        }
    }

    fn get(&mut self, bytes: usize) -> *mut u8 {
        let before = self.mark();
        let bytes = bytes.max(1).next_multiple_of(SCRATCH_ALIGN);
        let p = if self.off + bytes <= self.cap {
            // SAFETY: off + bytes <= cap, inside the block.
            let p = unsafe { self.block.add(self.off) };
            self.off += bytes;
            p
        } else {
            // SAFETY: bytes >= 64 (non-zero layout).
            let p = unsafe {
                alloc(Layout::from_size_align(bytes, SCRATCH_ALIGN).expect("bad layout"))
            };
            assert!(
                !p.is_null(),
                "out of memory allocating {bytes} bytes of scratch"
            );
            self.overflow.push((p, bytes));
            self.overflow_bytes += bytes;
            p
        };
        self.peak = self.peak.max(self.off + self.overflow_bytes);
        self.live.push(Piece {
            ptr: p,
            before,
            freed: false,
            result: false,
        });
        p
    }

    fn mark(&self) -> ScratchMark {
        ScratchMark {
            off: self.off,
            n_overflow: self.overflow.len(),
            overflow_bytes: self.overflow_bytes,
            n_live: self.live.len(),
        }
    }

    /// Free the piece at `p`, if it is one. The arena moves back over the freed pieces
    /// on top, but not below `floor` pieces (those an outstanding mark keeps).
    fn free(&mut self, p: *mut u8, floor: usize) {
        if let Some(piece) = self.live.iter_mut().rev().find(|x| x.ptr == p && !x.freed) {
            piece.freed = true;
            self.pop_freed(floor);
        }
    }

    fn pop_freed(&mut self, floor: usize) {
        let mut to = None;
        while self.live.len() > floor && self.live.last().is_some_and(|x| x.freed) {
            to = self.live.pop().map(|x| x.before);
        }
        if let Some(m) = to {
            self.release(m);
        }
    }

    fn release(&mut self, m: ScratchMark) {
        self.live.truncate(m.n_live);
        for (p, n) in self.overflow.drain(m.n_overflow..) {
            // SAFETY: allocated in `get` with this size and alignment, released once (drained).
            unsafe { dealloc(p, Layout::from_size_align_unchecked(n, SCRATCH_ALIGN)) };
        }
        self.overflow_bytes = m.overflow_bytes;
        self.off = m.off;
        if self.off == 0 && self.overflow.is_empty() {
            self.regrow();
        }
    }

    /// Nothing is in use: make the block as big as the peak demand.
    fn regrow(&mut self) {
        if self.peak > self.cap {
            self.free_block();
            let cap = self.peak.next_power_of_two();
            // SAFETY: cap >= peak > 0 (non-zero layout).
            self.block =
                unsafe { alloc(Layout::from_size_align(cap, SCRATCH_ALIGN).expect("bad layout")) };
            assert!(
                !self.block.is_null(),
                "out of memory allocating {cap} bytes of scratch"
            );
            self.cap = cap;
        }
        self.peak = 0;
    }

    fn free_block(&mut self) {
        if !self.block.is_null() {
            // SAFETY: allocated in `regrow` with this size and alignment; reset to null after.
            unsafe {
                dealloc(
                    self.block,
                    Layout::from_size_align_unchecked(self.cap, SCRATCH_ALIGN),
                )
            };
            self.block = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for (p, n) in self.overflow.drain(..) {
            // SAFETY: allocated in `get` with this size and alignment.
            unsafe { dealloc(p, Layout::from_size_align_unchecked(n, SCRATCH_ALIGN)) };
        }
        self.free_block();
    }
}

// SAFETY: a context belongs to one session (one thread at a time); `rt` points to a
// static and the scratch arena owns its memory.
unsafe impl Send for PtCtx {}

// The runtime functions, called by kernels (generated, numba, Rust). `ctx` is always the
// context the kernel was called with: valid and exclusively the kernel's for the call.
// These are "C" (not "C-unwind") because generated and numba frames can't be unwound;
// a panic here (out of memory) aborts.

/// The context a runtime function was called with.
///
/// # Safety
/// `ctx` is the context the calling kernel was called with: valid, and used by nobody
/// else while the reference lives (the contract of the runtime functions).
unsafe fn context<'a>(ctx: *mut PtCtx) -> &'a mut PtCtx {
    // SAFETY: the function's contract.
    unsafe { &mut *ctx }
}

unsafe extern "C" fn rt_alloc(
    ctx: *mut PtCtx,
    bytes: usize,
    align: usize,
    owner: *mut *mut PtBuffer,
) -> *mut u8 {
    let (data, buffer) = match OwnedBuf::aligned(bytes, align) {
        Some(buf) => (buf.data(), buf.into_raw()),
        None => {
            // SAFETY: the contract of the runtime functions.
            unsafe { context(ctx) }.fail(&SITE_ALLOC, &format!("could not allocate {bytes} bytes"));
            (std::ptr::null_mut(), std::ptr::null_mut())
        }
    };
    if !buffer.is_null() {
        // SAFETY: the contract of the runtime functions.
        unsafe { context(ctx) }.buffers += 1;
    }
    // SAFETY: `owner` points to the kernel's output slot (a PtArray field).
    unsafe { *owner = buffer };
    data
}

unsafe extern "C" fn rt_incref(ctx: *mut PtCtx, b: *mut PtBuffer) {
    if b.is_null() {
        return;
    }
    // SAFETY: the contract of the runtime functions.
    unsafe { context(ctx) }.buffers += 1;
    // SAFETY: kernels only pass owners of arrays they were given or allocated, which
    // their caller keeps alive. The new reference is the kernel's.
    unsafe { OwnedBuf::from_borrowed(b) }.into_raw();
}

unsafe extern "C" fn rt_decref(ctx: *mut PtCtx, b: *mut PtBuffer) {
    // (null: nothing held, e.g. a view; generated code releases slots unconditionally)
    if b.is_null() {
        return;
    }
    // SAFETY: the contract of the runtime functions.
    unsafe { context(ctx) }.buffers -= 1;
    // SAFETY: as above, and the kernel gives up a reference it holds.
    drop(unsafe { OwnedBuf::from_raw(b) })
}

unsafe extern "C" fn rt_scratch(ctx: *mut PtCtx, bytes: usize) -> *mut u8 {
    // SAFETY: the contract of the runtime functions.
    let ctx = unsafe { context(ctx) };
    if bytes > isize::MAX as usize {
        ctx.fail(
            &SITE_ALLOC,
            &format!("could not allocate {bytes} bytes of scratch"),
        );
        return std::ptr::null_mut();
    }
    ctx.scratch.get(bytes)
}

unsafe extern "C" fn rt_alloc_result(
    ctx: *mut PtCtx,
    bytes: usize,
    align: usize,
    flags: *mut i32,
    owner: *mut *mut PtBuffer,
) -> *mut u8 {
    // SAFETY: `flags` and `owner` are fields of the output's slot (a PtArray or a slot
    // of generated code).
    let wanted = unsafe { *flags } & PT_WANT_SCRATCH;
    // SAFETY: as above.
    unsafe {
        *flags = wanted;
        *owner = std::ptr::null_mut();
    }
    let (p, kind) = if wanted == 0 {
        // SAFETY: as above.
        (unsafe { rt_alloc(ctx, bytes, align, owner) }, PT_OWNED)
    } else {
        // SAFETY: the contract of the runtime functions.
        let ctx = unsafe { context(ctx) };
        if bytes > isize::MAX as usize || align > SCRATCH_ALIGN {
            ctx.fail(
                &SITE_ALLOC,
                &format!("could not allocate {bytes} bytes of scratch"),
            );
            return std::ptr::null_mut();
        }
        let p = ctx.scratch.get(bytes);
        if let Some(piece) = ctx.scratch.live.last_mut() {
            piece.result = true;
        }
        (p, PT_SCRATCH)
    };
    if !p.is_null() {
        // SAFETY: as above.
        unsafe { *flags |= kind };
    }
    p
}

unsafe extern "C" fn rt_release(ctx: *mut PtCtx, data: *mut u8, owner: *mut PtBuffer, flags: i32) {
    if flags & PT_OWNED != 0 {
        // SAFETY: the caller holds this reference (the contract of `PT_OWNED`).
        unsafe { rt_decref(ctx, owner) }
    }
    if flags & PT_SCRATCH != 0 {
        // SAFETY: the contract of the runtime functions.
        unsafe { context(ctx) }.scratch_free(data);
    }
}

unsafe extern "C" fn rt_scratch_free(ctx: *mut PtCtx, p: *mut u8) {
    // SAFETY: the contract of the runtime functions.
    unsafe { context(ctx) }.scratch_free(p)
}

unsafe extern "C" fn rt_fail(
    ctx: *mut PtCtx,
    site: *const PtErrorSite,
    detail: *const c_char,
    len: usize,
) {
    let detail = if detail.is_null() || len == 0 {
        std::borrow::Cow::Borrowed("")
    } else {
        // SAFETY: `detail` points to `len` bytes (the ABI contract).
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(detail as *const u8, len) })
    };
    // SAFETY: the contract of the runtime functions; `site` is a site of the calling
    // code, which lives as long as the function the call runs.
    unsafe { context(ctx) }
        .error
        .set(unsafe { &*site }, &detail);
}

unsafe extern "C" fn rt_error_frame(ctx: *mut PtCtx, step: i64) {
    // SAFETY: the contract of the runtime functions.
    unsafe { context(ctx) }.error.frame(step)
}

unsafe extern "C" fn rt_error_iteration(ctx: *mut PtCtx, iteration: i64, drop_frames: i32) {
    // SAFETY: the contract of the runtime functions.
    unsafe { context(ctx) }
        .error
        .iteration(iteration, drop_frames != 0)
}

unsafe extern "C" fn rt_clock_ns() -> u64 {
    // WebAssembly has no clock std can read (`Instant::now` panics): profiles read 0.
    #[cfg(target_family = "wasm")]
    return 0;
    #[cfg(not(target_family = "wasm"))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_nanos() as u64
    }
}

unsafe extern "C" fn rt_counter_add(counter: *mut u64, n: u64) {
    // SAFETY: `counter` is an aligned u64 that lives as long as the code using it
    // (the caller's contract); all writers go through here, atomically.
    unsafe { std::sync::atomic::AtomicU64::from_ptr(counter) }.fetch_add(n, Ordering::Relaxed);
}

unsafe extern "C" fn rt_scratch_mark(ctx: *mut PtCtx) -> i64 {
    // SAFETY: the contract of the runtime functions.
    unsafe { context(ctx) }.scratch_mark()
}

unsafe extern "C" fn rt_scratch_release(ctx: *mut PtCtx, token: i64) {
    // SAFETY: the contract of the runtime functions.
    unsafe { context(ctx) }.scratch_release_work(token)
}

impl PtCtx {
    pub fn new() -> Self {
        PtCtx {
            rt: &RUNTIME.functions,
            error: ErrorState::default(),
            scratch: Scratch::new(),
            marks: Vec::new(),
            rng: entropy_rng(),
            parallel: true,
            buffers: 0,
        }
    }

    /// Restart the random state from `seed`.
    pub fn seed(&mut self, seed: u64) {
        use rand_core::SeedableRng;
        self.rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
    }

    /// Mark the scratch position; `scratch_release(token)` frees everything handed out
    /// since (and releases later marks). Generated code marks around every kernel it
    /// calls, and around a call of a compiled function (`function`).
    pub fn scratch_mark(&mut self) -> i64 {
        self.marks.push(self.scratch.mark());
        (self.marks.len() - 1) as i64
    }

    /// Release back to the mark `token`. Unknown tokens are ignored.
    pub fn scratch_release(&mut self, token: i64) {
        // the innermost mark, and nothing taken since: nothing to give back
        if token >= 0
            && token as usize + 1 == self.marks.len()
            && self.marks[token as usize].n_live == self.scratch.live.len()
        {
            self.marks.pop();
            self.scratch.pop_freed(self.scratch_floor());
            return;
        }
        if token >= 0 && (token as usize) < self.marks.len() {
            let m = self.marks[token as usize];
            self.marks.truncate(token as usize);
            self.scratch.release(m);
            // pieces freed before the mark can go now
            self.scratch.pop_freed(self.scratch_floor());
        }
    }

    /// Release back to the mark `token`, but keep the results taken since
    /// (`alloc_result`): generated code marks around a kernel it calls, whose results
    /// it frees itself. Everything else taken since is freed; the arena moves back
    /// once the results are freed too.
    pub fn scratch_release_work(&mut self, token: i64) {
        if token < 0 || token as usize >= self.marks.len() {
            return;
        }
        let m = self.marks[token as usize];
        if !self.scratch.live[m.n_live..].iter().any(|x| x.result) {
            return self.scratch_release(token);
        }
        self.marks.truncate(token as usize);
        for piece in &mut self.scratch.live[m.n_live..] {
            if !piece.result {
                piece.freed = true;
            }
        }
        self.scratch.pop_freed(self.scratch_floor());
    }

    /// How many pieces of scratch memory taken since the mark `token` are not freed.
    pub fn scratch_taken_since(&self, token: i64) -> usize {
        let Some(m) = usize::try_from(token).ok().and_then(|t| self.marks.get(t)) else {
            return 0;
        };
        self.scratch.live[m.n_live.min(self.scratch.live.len())..]
            .iter()
            .filter(|x| !x.freed)
            .count()
    }

    /// Give up the scratch memory `p` (see `rt->scratch_free`).
    pub fn scratch_free(&mut self, p: *mut u8) {
        let floor = self.scratch_floor();
        self.scratch.free(p, floor);
    }

    /// The pieces the innermost outstanding mark keeps.
    fn scratch_floor(&self) -> usize {
        self.marks.last().map_or(0, |m| m.n_live)
    }

    /// Scratch memory for `n` values of `T` (same memory as `rt->scratch`): valid until
    /// the task ends, or until a `scratch_release` of an earlier mark. Both need the
    /// context, which stays borrowed while the memory is used.
    pub fn scratch<T>(&mut self, n: usize) -> &mut [std::mem::MaybeUninit<T>] {
        assert!(align_of::<T>() <= SCRATCH_ALIGN);
        let bytes = n
            .checked_mul(size_of::<T>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .expect("scratch size overflows");
        let p = self.scratch.get(bytes) as *mut std::mem::MaybeUninit<T>;
        // SAFETY: the arena hands out `bytes` bytes, 64-byte aligned, distinct from
        // everything it handed out before, that stay valid until a release, which
        // needs `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(p, n) }
    }

    /// Fail at `site` with `detail`; returns 1, for the kernel to return.
    pub fn fail(&mut self, site: &PtErrorSite, detail: &str) -> i32 {
        self.error.set(site, detail);
        1
    }

    /// The memory of an output of `bytes` (not initialized), of the kind its `flags`
    /// ask for (`rt->alloc_result`), which then say what it is; a buffer's reference
    /// goes to `owner`. None if that is more than can be allocated.
    pub fn alloc_result(
        &mut self,
        bytes: usize,
        flags: &mut i32,
        owner: &mut *mut PtBuffer,
    ) -> Option<*mut u8> {
        // SAFETY: `self` is a valid context, `flags` and `owner` valid fields to fill.
        let p = unsafe { rt_alloc_result(self, bytes, SCRATCH_ALIGN, flags, owner) };
        if p.is_null() {
            self.error.clear();
            return None;
        }
        Some(p)
    }

    /// A new buffer of `bytes` (not initialized), e.g. for a kernel-allocated output.
    /// None if that is more than can be allocated.
    pub fn alloc(&mut self, bytes: usize) -> Option<OwnedBuf> {
        OwnedBuf::new(bytes)
    }
}

/// A random state seeded from the process's hash randomness (std's per-instance
/// random keys), for contexts nobody seeded.
fn entropy_rng() -> rand_xoshiro::Xoshiro256PlusPlus {
    use rand_core::SeedableRng;
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_usize(&h as *const _ as usize);
    rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(h.finish())
}

impl Default for PtCtx {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_arena_grows_to_peak_and_keeps_pointers() {
        let mut ctx = PtCtx::new();
        let take = |ctx: &mut PtCtx, n: usize| ctx.scratch::<u8>(n).as_mut_ptr() as *mut u8;
        // first task: nothing reserved, everything overflows but stays valid
        let task = ctx.scratch_mark();
        let a = take(&mut ctx, 100);
        let b = take(&mut ctx, 1000);
        // SAFETY: scratch of 100 and 1000 bytes, valid until the release below.
        unsafe {
            a.write_bytes(1, 100);
            b.write_bytes(2, 1000);
            assert_eq!(*a.add(99), 1);
        }
        assert_eq!(a as usize % 64, 0);
        assert_eq!(b as usize % 64, 0);
        ctx.scratch_release(task);
        // second task with the same demand: served from the persistent block
        let task = ctx.scratch_mark();
        let a2 = take(&mut ctx, 100);
        let b2 = take(&mut ctx, 1000);
        assert!(ctx.scratch.overflow.is_empty());
        assert_eq!(b2 as usize - a2 as usize, 128);
        // nested driver: release to a mark frees only what came after it
        let m = ctx.scratch_mark();
        let _ = take(&mut ctx, 1 << 20); // overflow
        assert_eq!(ctx.scratch.overflow.len(), 1);
        ctx.scratch_release(m);
        assert!(ctx.scratch.overflow.is_empty());
        ctx.scratch_release(task);
        assert!(ctx.scratch.cap >= (1 << 20) + 1152);
    }

    #[test]
    fn scratch_pieces_are_freed_in_any_order() {
        let mut ctx = PtCtx::new();
        let take = |ctx: &mut PtCtx, n: usize| ctx.scratch::<u8>(n).as_mut_ptr() as *mut u8;
        // a first task sizes the block for four pieces of 64 bytes
        let task = ctx.scratch_mark();
        for _ in 0..4 {
            take(&mut ctx, 64);
        }
        ctx.scratch_release(task);
        let task = ctx.scratch_mark();
        let a = take(&mut ctx, 64);
        let b = take(&mut ctx, 64);
        let c = take(&mut ctx, 1 << 20); // overflow
        // freed below a live piece: kept until that one goes
        ctx.scratch_free(b);
        assert_eq!(ctx.scratch.live.len(), 3);
        ctx.scratch_free(c);
        assert_eq!(ctx.scratch.live.len(), 1);
        assert!(ctx.scratch.overflow.is_empty());
        // unknown pointers and double frees are ignored
        ctx.scratch_free(c);
        ctx.scratch_free(std::ptr::null_mut());
        assert_eq!(ctx.scratch.live.len(), 1);
        // a mark keeps what was taken before it, even when freed
        let m = ctx.scratch_mark();
        let d = take(&mut ctx, 64);
        ctx.scratch_free(a);
        assert_eq!(ctx.scratch.live.len(), 2);
        assert_eq!(take(&mut ctx, 64) as usize, d as usize + 64);
        ctx.scratch_release(m);
        // everything is back: the block (regrown to the peak) starts over
        assert!(ctx.scratch.live.is_empty());
        let e = take(&mut ctx, 64);
        assert_eq!(e, ctx.scratch.block);
        ctx.scratch_release(task);
        assert!(ctx.scratch.live.is_empty());
    }
}
