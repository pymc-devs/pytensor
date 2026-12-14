//! Errors of calls: static sites, and the error state of a context.
//!
//! Every place that can fail is a **site**, a constant descriptor (`PtErrorSite`): its
//! kind, its exception class, its message and the node it belongs to. Generated code
//! emits its sites as constants of its module; the runtime's own failures use the
//! static sites below. Failing records a pointer to the site and, from Rust code only,
//! a `detail` known at run time, such as faer's message.
//!
//! As the error passes up through the levels of the program, each level records the
//! step that failed (`ErrorState::frame`). A level whose step runs a loop, such as a
//! Scan or a Blockwise, first records the iteration (`ErrorState::iteration`), which
//! the frame of that step then takes. See the design note
//! `pytensor/link/llvm/notes/2026-12-07-error-sites.md`.

use std::ffi::c_char;

/// An internal error: a bug, a broken contract, out of memory (RuntimeError).
pub const ERR_RUNTIME: i32 = 1;
/// Invalid values or shapes in the computation (ValueError).
pub const ERR_VALUE: i32 = 2;
/// An index out of bounds (IndexError).
pub const ERR_INDEX: i32 = 3;
/// A linear algebra failure: a singular matrix, no convergence (LinAlgError).
pub const ERR_LINALG: i32 = 4;
/// A failed assertion (AssertionError).
pub const ERR_ASSERTION: i32 = 5;
/// Arguments of a call that don't match the function: dtypes, ranks, static shapes,
/// overlapping outputs (ValueError). Never raised by the program itself.
pub const ERR_ARGUMENT: i32 = 6;

/// `PtErrorSite::flags`: the caller may reject the point it evaluated and go on, as a
/// sampler counts a divergence. The session stays usable after any error; this says
/// whether retrying makes sense.
pub const PT_RECOVERABLE: u32 = 1;

/// A string the API hands out: valid UTF-8 without NUL inside, NUL-terminated, with
/// its length. Never NULL: a string with nothing to say is empty.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PtStr {
    pub data: *const c_char,
    /// in bytes, without the terminator
    pub len: usize,
}

impl PtStr {
    /// The string, for Rust callers.
    pub fn as_str(&self) -> &str {
        // SAFETY: the guarantees of every PtStr the runtime or codegen makes: `data`
        // points to `len` bytes of valid UTF-8 that live as long as `self` is used.
        unsafe {
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                self.data as *const u8,
                self.len,
            ))
        }
    }
}

/// A static `PtStr` of a string literal.
macro_rules! pt_str {
    ($s:expr) => {
        $crate::runtime::error::PtStr {
            data: concat!($s, "\0").as_ptr() as *const std::ffi::c_char,
            len: $s.len(),
        }
    };
}

/// A place that can fail, with everything known about it before running.
#[repr(C)]
#[derive(Debug)]
pub struct PtErrorSite {
    /// `ERR_VALUE`, ...
    pub kind: i32,
    /// `PT_RECOVERABLE`
    pub flags: u32,
    /// the qualified name of the exception class, e.g.
    /// "pymc.logprob.utils.ParameterValueError", or the builtin's, e.g. "ValueError"
    pub exception: PtStr,
    pub message: PtStr,
    /// the node it belongs to, e.g. "Cholesky{lower=True}"
    pub origin: PtStr,
}

// SAFETY: a site is immutable, and its strings are constants.
unsafe impl Sync for PtErrorSite {}

macro_rules! site {
    ($kind:expr, $flags:expr, $exception:expr, $message:expr, $origin:expr) => {
        PtErrorSite {
            kind: $kind,
            flags: $flags,
            exception: pt_str!($exception),
            message: pt_str!($message),
            origin: pt_str!($origin),
        }
    };
}

/// Arguments of a call that don't match the function; the detail says how.
pub static SITE_ARGUMENT: PtErrorSite = site!(
    ERR_ARGUMENT,
    0,
    "ValueError",
    "invalid arguments of the call",
    "call"
);
/// Memory that can't be allocated; the detail says how much.
pub static SITE_ALLOC: PtErrorSite =
    site!(ERR_RUNTIME, 0, "MemoryError", "out of memory", "runtime");
/// A bug or a broken contract, e.g. a panic; the detail says what.
pub static SITE_INTERNAL: PtErrorSite =
    site!(ERR_RUNTIME, 0, "RuntimeError", "internal error", "runtime");
/// Invalid arguments of a Rust kernel; the detail says how.
pub static SITE_KERNEL_VALUE: PtErrorSite = site!(ERR_VALUE, 0, "ValueError", "", "Rust kernel");
/// A linear algebra failure in a Rust kernel; the detail is faer's.
pub static SITE_KERNEL_LINALG: PtErrorSite = site!(
    ERR_LINALG,
    PT_RECOVERABLE,
    "numpy.linalg.LinAlgError",
    "",
    "Rust kernel"
);
/// An exception in a numba implementation, which numba printed.
pub static SITE_NUMBA: PtErrorSite = site!(
    ERR_RUNTIME,
    0,
    "RuntimeError",
    "the numba implementation raised an exception (printed above as unraisable)",
    "numba kernel"
);

/// A level of the path to a failure: the step of that level that failed.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PtErrorFrame {
    pub step: i64,
    /// the iteration of the step's loop that failed (a Scan's iteration, a
    /// Blockwise's batch index), or -1
    pub iteration: i64,
}

/// The error of a context. Its buffers are kept from call to call, so that failing
/// usually doesn't allocate.
#[derive(Debug)]
pub struct ErrorState {
    /// the site that failed; null while there is no error
    pub site: *const PtErrorSite,
    /// text known only at run time, without NUL inside, or empty
    pub detail: String,
    /// the step of each level, innermost first while the error passes up, outermost
    /// first once the call returned (`finish`)
    pub path: Vec<PtErrorFrame>,
    /// the iteration recorded for the frame of the next level, or -1
    iteration: i64,
}

// SAFETY: sites are immutable constants that live as long as the code that reports
// them.
unsafe impl Send for ErrorState {}

impl Default for ErrorState {
    fn default() -> Self {
        ErrorState {
            site: std::ptr::null(),
            detail: String::new(),
            path: Vec::with_capacity(8),
            iteration: -1,
        }
    }
}

impl ErrorState {
    pub fn is_set(&self) -> bool {
        !self.site.is_null()
    }

    /// No error, keeping the buffers.
    pub fn clear(&mut self) {
        self.site = std::ptr::null();
        self.detail.clear();
        self.path.clear();
        self.iteration = -1;
    }

    /// Fail at `site`, with `detail` (NUL is written as `\0`).
    pub fn set(&mut self, site: &PtErrorSite, detail: &str) {
        self.clear();
        self.site = site;
        if detail.contains('\0') {
            self.detail.push_str(&detail.replace('\0', "\\0"));
        } else {
            self.detail.push_str(detail);
        }
    }

    /// The site, if there is an error.
    pub fn site(&self) -> Option<&PtErrorSite> {
        // SAFETY: a site lives as long as the code that reported it, which outlives
        // the error (the function keeps its code alive).
        unsafe { self.site.as_ref() }
    }

    /// The level the error passes through failed at `step`; its frame takes the
    /// iteration recorded inside the step.
    pub fn frame(&mut self, step: i64) {
        self.path.push(PtErrorFrame {
            step,
            iteration: self.iteration,
        });
        self.iteration = -1;
    }

    /// The error passes out of iteration `iteration` of a loop, which the frame of the
    /// next level takes. With `drop_frames`, the frames recorded so far are dropped:
    /// they are steps of a graph that isn't one of the user's (a Blockwise's core).
    pub fn iteration(&mut self, iteration: i64, drop_frames: bool) {
        if drop_frames {
            self.path.clear();
        }
        self.iteration = iteration;
    }

    /// The call returned with this error: put the path outermost first.
    pub fn finish(&mut self) {
        self.path.reverse();
    }

    /// Take over `other`'s error (a parallel chunk's), leaving `other` without one.
    pub fn take_from(&mut self, other: &mut ErrorState) {
        std::mem::swap(self, other);
        other.clear();
    }

    /// The message and the detail, for errors that are shown as one string.
    pub fn describe(&self) -> String {
        match self.site() {
            None => String::new(),
            Some(site) => join(site.message.as_str(), &self.detail),
        }
    }

    /// Everything about the error as one line, for C callers (`last_error`):
    /// "<exception> in <origin>: <message>: <detail> (at step 2, iteration 37 > step 0)",
    /// the path outermost first and left out if empty. Empty if there is no error.
    pub fn report(&self) -> String {
        use std::fmt::Write;
        let Some(site) = self.site() else {
            return String::new();
        };
        let mut s = format!("{} in {}", site.exception.as_str(), site.origin.as_str());
        let text = self.describe();
        if !text.is_empty() {
            let _ = write!(s, ": {text}");
        }
        for (k, frame) in self.path.iter().enumerate() {
            s.push_str(if k == 0 { " (at " } else { " > " });
            let _ = write!(s, "step {}", frame.step);
            if frame.iteration >= 0 {
                let _ = write!(s, ", iteration {}", frame.iteration);
            }
        }
        if !self.path.is_empty() {
            s.push(')');
        }
        s
    }
}

/// "message: detail", or whichever of them isn't empty.
/// Write `message` into the C buffer `error` of `error_len` bytes, NUL-terminated and
/// cut to fit: how functions called from C without a context report failures, such as
/// a kernel's loader or `ptl_function_new`.
///
/// # Safety
/// `error` points to `error_len` writable bytes, or is null.
pub unsafe fn write_message(message: &str, error: *mut c_char, error_len: usize) {
    if !error.is_null() && error_len > 0 {
        let n = message.len().min(error_len - 1);
        // SAFETY: the function's contract; `n + 1 <= error_len`.
        unsafe {
            std::ptr::copy_nonoverlapping(message.as_ptr(), error as *mut u8, n);
            *error.add(n) = 0;
        }
    }
}

pub fn join(message: &str, detail: &str) -> String {
    match (message.is_empty(), detail.is_empty()) {
        (_, true) => message.to_string(),
        (true, false) => detail.to_string(),
        (false, false) => format!("{message}: {detail}"),
    }
}
