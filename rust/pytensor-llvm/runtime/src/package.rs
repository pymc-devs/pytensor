//! Calling an exported package from Rust: a program PyTensor's LLVM backend exported
//! (`pytensor/link/llvm/export.py`) and linked with this crate, which hands out its
//! function through its entry, `ptl_package_<name>`.
//!
//! ```ignore
//! unsafe extern "C" {
//!     fn ptl_package_model(error: *mut c_char, error_len: usize) -> *const c_void;
//! }
//!
//! // SAFETY: the entry of a package linked with this crate.
//! let package = unsafe { Package::new(ptl_package_model) }?;
//! let mut session = package.session();
//! let n = position.len() as i64;
//! let (mut logp, mut gradient) = ([0.0], vec![0.0; position.len()]);
//! session.call(
//!     &[Array::new(&position, &[n]), Array::new(&data, &[data.len() as i64])],
//!     &mut [ArrayMut::new(&mut logp, &[]), ArrayMut::new(&mut gradient, &[n])],
//! )?;
//! ```
//!
//! Arguments are arrays of any of the runtime's dtypes, as slices of the matching Rust
//! type (`Element`): their values in C order and their shape, which must agree with
//! the function's types (`Package::inputs`, `Package::outputs`; a length
//! there is static, or `None` where it is only known when calling). `Session::call`
//! writes the outputs into memory the caller provides, of the shapes it expects;
//! `Session::call_new` returns them as new arrays, for outputs whose shape the caller
//! doesn't know. A C host uses the C API instead (`ptl_function_api`).

use crate::array::{PtArrayMut, PtArrayRef};
use crate::dtype::DType;
use crate::function::capi::Function as CFunction;
use crate::function::{ArgType, Destination, Session as FunctionSession};
use crate::runtime::PT_RECOVERABLE;
use crate::runtime::error::{ErrorState, PtErrorSite, SITE_ARGUMENT, SITE_INTERNAL};
use std::ffi::{c_char, c_void};
use std::marker::PhantomData;
use std::sync::Arc;

/// The Rust type of the elements of a dtype, for the arrays of a call: `f64` for
/// float64, `i64` for int64 (e.g. counts), `bool` for bool, ...
///
/// # Safety
/// `Self` has the size and alignment of an element of `DTYPE`, and every element the
/// runtime writes is a valid `Self`.
pub unsafe trait Element: Copy + 'static {
    const DTYPE: DType;
}

macro_rules! elements {
    ($($t:ty => $dtype:ident),* $(,)?) => {
        // SAFETY: the dtypes' elements are these types; the runtime writes bools as 0
        // or 1.
        $(unsafe impl Element for $t {
            const DTYPE: DType = DType::$dtype;
        })*
    };
}

elements!(
    f64 => Float64, f32 => Float32,
    i64 => Int64, i32 => Int32, i16 => Int16, i8 => Int8,
    u64 => Uint64, u32 => Uint32, u16 => Uint16, u8 => Uint8,
    bool => Bool,
);

/// The entry of a package, `ptl_package_<name>`: a new reference to its function, or
/// NULL with a message in the buffer of the given length.
pub type Entry = unsafe extern "C" fn(*mut c_char, usize) -> *const c_void;

/// A failed call: what failed, from its error site. The same as the C API's error
/// functions (`last_error`, `error_kind`, ...) report.
#[derive(Debug, Clone)]
pub struct CallError {
    /// the kind of failure: `ERR_VALUE`, ..., with `ERR_ARGUMENT` for arguments that
    /// don't fit the function
    pub kind: i32,
    /// May the caller reject the point and go on (`PT_RECOVERABLE`)? For a sampler, a
    /// divergence, as when a parameter leaves its support.
    pub recoverable: bool,
    /// the qualified name of the exception class, e.g.
    /// "pymc.logprob.utils.ParameterValueError", or the builtin's, e.g. "ValueError"
    pub exception: String,
    /// the node that failed, e.g. "Cholesky{lower=True}"; "call" for the arguments
    pub origin: String,
    /// the path to the failure, outermost first: per level, the failing step and the
    /// iteration of its loop that failed (-1 if none). The first level is a step of the
    /// function, each further one a step of the inner graph of the node before.
    /// Empty if the error is outside the function's steps, e.g. in the arguments.
    pub path: Vec<(i64, i64)>,
    /// everything as one line (`ErrorState::report`), e.g.
    /// "ValueError in Add: shape mismatch: ... (at step 0)"
    pub message: String,
}

impl CallError {
    /// The error `error` of a call that failed.
    fn from_state(error: &ErrorState) -> CallError {
        let Some(site) = error.site() else {
            return CallError::from_site(&SITE_INTERNAL, "the call failed and reported nothing");
        };
        CallError {
            kind: site.kind,
            recoverable: site.flags & PT_RECOVERABLE != 0,
            exception: site.exception.as_str().to_string(),
            origin: site.origin.as_str().to_string(),
            path: error.path.iter().map(|f| (f.step, f.iteration)).collect(),
            message: error.report(),
        }
    }

    /// A failure of the wrapper itself, at one of the runtime's static sites.
    fn from_site(site: &PtErrorSite, detail: &str) -> CallError {
        let mut error = ErrorState::default();
        error.set(site, detail);
        CallError::from_state(&error)
    }

    /// Arguments that don't fit the function; `detail` says how.
    fn arguments(detail: String) -> CallError {
        CallError::from_site(&SITE_ARGUMENT, &detail)
    }
}

impl std::fmt::Display for CallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CallError {}

/// An input of a call: values in C order, of the array's `shape`, e.g.
/// `Array::new(&counts, &[n])` for `counts: Vec<i64>`.
#[derive(Clone, Copy)]
pub struct Array<'a> {
    data: *const u8,
    len: usize,
    dtype: DType,
    shape: &'a [i64],
    _values: PhantomData<&'a [u8]>,
}

// SAFETY: a shared borrow of `Element` values, which are plain data.
unsafe impl Send for Array<'_> {}
// SAFETY: as for `Send`.
unsafe impl Sync for Array<'_> {}

impl<'a> Array<'a> {
    pub fn new<T: Element>(values: &'a [T], shape: &'a [i64]) -> Array<'a> {
        Array {
            data: values.as_ptr() as *const u8,
            len: values.len(),
            dtype: T::DTYPE,
            shape,
            _values: PhantomData,
        }
    }
}

/// Memory for an output of a call: the output's values in C order go there; `shape` is
/// the shape the caller expects, checked against the result.
pub struct ArrayMut<'a> {
    data: *mut u8,
    len: usize,
    dtype: DType,
    shape: &'a [i64],
    _values: PhantomData<&'a mut [u8]>,
}

// SAFETY: an exclusive borrow of `Element` values, which are plain data.
unsafe impl Send for ArrayMut<'_> {}
// SAFETY: a shared `ArrayMut` gives no access to the values.
unsafe impl Sync for ArrayMut<'_> {}

impl<'a> ArrayMut<'a> {
    pub fn new<T: Element>(values: &'a mut [T], shape: &'a [i64]) -> ArrayMut<'a> {
        ArrayMut {
            data: values.as_mut_ptr() as *mut u8,
            len: values.len(),
            dtype: T::DTYPE,
            shape,
            _values: PhantomData,
        }
    }
}

/// An output `Session::call_new` returns: its shape, its dtype and its values in C
/// order, which `values` reads as the dtype's Rust type.
#[derive(Clone, Debug)]
pub struct OwnedArray {
    pub shape: Vec<i64>,
    pub dtype: DType,
    /// The values' bytes, in words so that they are aligned for any dtype.
    words: Vec<u64>,
    len: usize,
}

impl OwnedArray {
    /// The values, if `T` is the array's dtype: `array.values::<f64>()`.
    pub fn values<T: Element>(&self) -> Option<&[T]> {
        // SAFETY: `len` elements of the dtype, which `T` has the layout of, aligned.
        (T::DTYPE == self.dtype).then(|| unsafe {
            std::slice::from_raw_parts(self.words.as_ptr() as *const T, self.len)
        })
    }
}

/// Check that `values` values fit `shape`, the shape of argument `k` (`what`: "input"
/// or "output"), and append its C-contiguous strides for elements of `dtype` to
/// `strides`.
fn layout(
    what: &str,
    k: usize,
    values: usize,
    shape: &[i64],
    dtype: DType,
    strides: &mut Vec<i64>,
) -> Result<(), CallError> {
    if shape.iter().any(|&n| n < 0) || values as i64 != shape.iter().product::<i64>() {
        return Err(CallError::arguments(format!(
            "{what} {k}: {values} values for shape {shape:?}"
        )));
    }
    let start = strides.len();
    strides.resize(start + shape.len(), dtype.itemsize() as i64);
    for d in (0..shape.len().saturating_sub(1)).rev() {
        strides[start + d] = strides[start + d + 1] * shape[d + 1];
    }
    Ok(())
}

/// The arrays of `arguments` as the runtime takes them, with their strides from
/// `strides`, one after the other.
///
/// # Safety
/// Each argument's values and shape describe an array in C order, borrowed for `'a`,
/// and `strides` holds its strides (`layout`).
unsafe fn input_arrays<'a>(
    arguments: &'a [Array],
    mut strides: &'a [i64],
) -> impl Iterator<Item = Result<PtArrayRef<'a>, String>> {
    arguments.iter().map(move |a| {
        let (s, rest) = strides.split_at(a.shape.len());
        strides = rest;
        // SAFETY: the function's contract.
        Ok(unsafe { PtArrayRef::new(a.data, a.shape, s, a.dtype) })
    })
}

/// A package's function, set up once and shared by every caller: it is immutable.
pub struct Package {
    function: Arc<CFunction>,
}

impl Package {
    /// Set the package up through its entry; an `Err` says why it can't be used.
    ///
    /// # Safety
    /// `entry` is the entry of a package linked with this crate.
    pub unsafe fn new(entry: Entry) -> Result<Package, String> {
        let mut error = [0 as c_char; 512];
        // SAFETY: the function's contract; a buffer of that many bytes.
        let raw = unsafe { entry(error.as_mut_ptr(), error.len()) } as *const CFunction;
        if raw.is_null() {
            let end = error.iter().position(|&c| c == 0).unwrap_or(error.len());
            let bytes: Vec<u8> = error[..end].iter().map(|&c| c as u8).collect();
            return Err(String::from_utf8_lossy(&bytes).into_owned());
        }
        // SAFETY: the entry handed out a new reference (`Function::into_handle`), which
        // this takes over.
        let function = unsafe { Arc::from_raw(raw) };
        Ok(Package { function })
    }

    /// The types of the function's inputs: their static lengths, `None` where only known
    /// when calling.
    pub fn inputs(&self) -> &[ArgType] {
        &self.function.prog.inputs
    }

    /// The types of the function's outputs.
    pub fn outputs(&self) -> &[ArgType] {
        &self.function.prog.outputs
    }

    /// A session of the function, for one caller (e.g. one chain): the memory of its
    /// calls and their context.
    pub fn session(&self) -> Session {
        Session {
            function: self.function.clone(),
            session: FunctionSession::new(),
            strides: vec![],
        }
    }
}

/// A session of a package's function, used by one caller at a time.
pub struct Session {
    function: Arc<CFunction>,
    session: FunctionSession,
    /// the strides of the arrays of a call, kept so that calls don't allocate
    strides: Vec<i64>,
}

impl Session {
    /// Call the function with `inputs`, writing each output into the caller's memory
    /// (`outputs`), which has the shape the caller expects. Doesn't allocate once the
    /// session has seen calls of these shapes.
    pub fn call(&mut self, inputs: &[Array], outputs: &mut [ArrayMut]) -> Result<(), CallError> {
        self.strides.clear();
        for (k, a) in inputs.iter().enumerate() {
            layout("input", k, a.len, a.shape, a.dtype, &mut self.strides)?;
        }
        let (in_strides, mut out_strides) = {
            let n = self.strides.len();
            for (k, a) in outputs.iter().enumerate() {
                layout("output", k, a.len, a.shape, a.dtype, &mut self.strides)?;
            }
            self.strides.split_at(n)
        };
        // SAFETY: the caller's values, of their shapes (just checked) in C order,
        // borrowed for the call.
        let ins = unsafe { input_arrays(inputs, in_strides) };
        let outs = outputs.iter_mut().map(|a| {
            let (s, rest) = out_strides.split_at(a.shape.len());
            out_strides = rest;
            // SAFETY: as for the inputs, memory the call alone writes.
            Ok(Destination::Into(unsafe {
                PtArrayMut::new(a.data, a.shape, s, a.dtype)
            }))
        });
        if self
            .function
            .prog
            .call(&mut self.session, ins, outs)
            .is_err()
        {
            return Err(self.error());
        }
        Ok(())
    }

    /// Call the function with `inputs`, returning every output as a new array: for
    /// outputs whose shape the caller doesn't know before the call.
    pub fn call_new(&mut self, inputs: &[Array]) -> Result<Vec<OwnedArray>, CallError> {
        self.strides.clear();
        for (k, a) in inputs.iter().enumerate() {
            layout("input", k, a.len, a.shape, a.dtype, &mut self.strides)?;
        }
        // SAFETY: as in `call`.
        let ins = unsafe { input_arrays(inputs, &self.strides) };
        let n_out = self.function.prog.n_outputs();
        let outs = (0..n_out).map(|_| Ok(Destination::New));
        // The new arrays, collected so that the session isn't borrowed any more.
        let results: Option<Vec<_>> = self
            .function
            .prog
            .call(&mut self.session, ins, outs)
            .ok()
            .map(|results| results.map(|(_, array)| array).collect());
        let Some(results) = results else {
            return Err(self.error());
        };
        let mut arrays = Vec::with_capacity(n_out);
        for result in results {
            let (shape, dtype) = (result.shape().to_vec(), result.dtype());
            let len = shape.iter().product::<i64>() as usize;
            let mut words = vec![0u64; (len * dtype.itemsize()).div_ceil(8)];
            let strides = crate::abi::c_strides(&shape, dtype.itemsize() as i64);
            // SAFETY: a new C-contiguous array of the result's shape and dtype, ours.
            let mut copy =
                unsafe { PtArrayMut::new(words.as_mut_ptr() as *mut u8, &shape, &strides, dtype) };
            copy.copy_from(&result.as_ref()).map_err(|e| {
                CallError::from_site(&SITE_INTERNAL, &format!("copying an output: {e}"))
            })?;
            arrays.push(OwnedArray {
                shape,
                dtype,
                words,
                len,
            });
        }
        Ok(arrays)
    }

    /// The error of the call that just failed, from the session's context.
    fn error(&self) -> CallError {
        CallError::from_state(&self.session.ctx.error)
    }
}
