//! The Rust kernels as the runtime exports them: per kernel and dtype, its entry and
//! its loader, under fixed names. Code that calls a kernel only names these symbols, so
//! any linker resolves them: ORC for a program compiled in the process, the system
//! linker or `wasm-ld` for one linked into a binary, which then gets only the kernels it
//! calls.
//!
//! A kernel is made once, in Python (`python::kernels`), for the layouts of its inputs.
//! What it was made as is saved as bytes (`saved`): the kernel itself, with postcard,
//! after a format byte and the inputs the call may overwrite (the config's
//! `writable`). Loading the bytes gives back exactly that kernel, with no choice made
//! again: the code calling it was compiled against the layouts it chose.
//!
//! ```c
//! // the kernel, with the kernel ABI (`abi::KernelFn`)
//! int32_t ptl_kernel_dot_float64(PtCtx *, PtArray *, int32_t, int32_t, const void *config);
//! // its config, from the saved bytes; NULL with a message in `error` (truncated to
//! // `error_len` bytes, with the NUL) if they aren't a kernel of this type
//! const void *ptl_load_dot_float64(const uint8_t *bytes, size_t len,
//!                                  char *error, size_t error_len);
//! // free a config a loader made
//! void ptl_kernel_free(const void *config);
//! ```

use super::linalg::{
    Cholesky, CholeskySolve, Det, Dot, Eigh, LU, LUFactor, MatrixInverse, MatrixPinv,
    PivotToPermutations, Qr, SLogDet, Solve, SolveTriangular, Svd,
};
use super::sort::Sort;
use super::{Config, Kernel};
use crate::abi::PtArray;
use crate::runtime::PtCtx;
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::any::TypeId;
use std::ffi::c_char;

/// Raise when the bytes of saved kernels change in a way postcard doesn't see.
const FORMAT: u8 = 1;

/// The bytes of `kernel` alone (postcard); `saved` makes what a loader takes of them.
pub fn serialized<K: Serialize>(kernel: &K) -> Result<Vec<u8>, String> {
    postcard::to_allocvec(kernel).map_err(|e| e.to_string())
}

/// What a loader takes: the kernel saved as `kernel` (`serialized`), for calls that
/// may overwrite the inputs in `writable` (a bit per argument position).
pub fn saved(kernel: &[u8], writable: u64) -> Vec<u8> {
    let mut bytes = vec![FORMAT];
    bytes.extend(postcard::to_allocvec(&writable).expect("a u64 serializes"));
    bytes.extend_from_slice(kernel);
    bytes
}

/// A kernel and its config, as a loader makes them. Starts with the config, whose
/// address is what a loader returns (and `ptl_kernel_free` takes back).
#[repr(C)]
pub struct Loaded {
    config: Config,
    kernel: Box<dyn Kernel>,
}

impl Loaded {
    pub fn new(kernel: Box<dyn Kernel>, writable: u64) -> Box<Loaded> {
        Box::new(Loaded {
            config: Config {
                kernel: &*kernel as *const dyn Kernel as *const () as usize,
                writable,
            },
            kernel,
        })
    }

    /// The kernel `K` saved in `bytes` (`saved`).
    fn load<K: Kernel + DeserializeOwned>(bytes: &[u8]) -> Result<Box<Loaded>, String> {
        let Some((&format, rest)) = bytes.split_first() else {
            return Err("no bytes".into());
        };
        if format != FORMAT {
            return Err(format!(
                "a kernel saved in format {format}, this runtime reads {FORMAT}"
            ));
        }
        let (writable, rest): (u64, _) =
            postcard::take_from_bytes(rest).map_err(|e| e.to_string())?;
        let (kernel, rest): (K, _) = postcard::take_from_bytes(rest).map_err(|e| e.to_string())?;
        if !rest.is_empty() {
            return Err(format!("{} bytes after the kernel", rest.len()));
        }
        Ok(Loaded::new(Box::new(kernel), writable))
    }

    /// The config to call the kernel with, valid while this lives.
    pub fn config(&self) -> *const Config {
        &self.config
    }

    /// The inputs the kernel may overwrite with this config.
    pub fn writable(&self) -> u64 {
        self.config.writable
    }

    pub fn kernel(&self) -> &dyn Kernel {
        &*self.kernel
    }
}

/// A loader: a config from saved bytes (see the module's documentation).
pub type LoadFn = unsafe extern "C" fn(*const u8, usize, *mut c_char, usize) -> *const Config;

/// A Rust kernel the runtime exports, for one dtype.
pub struct Export {
    /// e.g. "dot"
    pub kernel: &'static str,
    /// e.g. "float64"
    pub dtype: &'static str,
    /// `ptl_kernel_<kernel>_<dtype>`
    pub entry: crate::abi::KernelFn,
    /// `ptl_load_<kernel>_<dtype>`
    pub load: LoadFn,
    /// the loader for Rust
    load_rust: fn(&[u8]) -> Result<Box<Loaded>, String>,
    /// the kernel's type
    type_id: fn() -> TypeId,
}

impl Export {
    pub fn entry_symbol(&self) -> String {
        format!("ptl_kernel_{}_{}", self.kernel, self.dtype)
    }

    pub fn load_symbol(&self) -> String {
        format!("ptl_load_{}_{}", self.kernel, self.dtype)
    }

    /// The kernel saved in `bytes`.
    pub fn load(&self, bytes: &[u8]) -> Result<Box<Loaded>, String> {
        (self.load_rust)(bytes)
    }
}

/// The export of the kernel type `K`, if the runtime exports it.
pub fn of<K: Kernel>() -> Option<&'static Export> {
    EXPORTS.iter().find(|e| (e.type_id)() == TypeId::of::<K>())
}

/// `(name, address)` of every exported function, for the JIT.
pub fn symbols() -> Vec<(String, usize)> {
    let mut out = vec![(
        "ptl_kernel_free".to_string(),
        ptl_kernel_free as *const () as usize,
    )];
    for e in EXPORTS {
        out.push((e.entry_symbol(), e.entry as *const () as usize));
        out.push((e.load_symbol(), e.load as *const () as usize));
    }
    out
}

/// Free a config a loader made (see the module's documentation).
///
/// # Safety
/// `config` is the result of a loader, freed once, and no call uses it any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptl_kernel_free(config: *const Config) {
    if !config.is_null() {
        // SAFETY: the function's contract: the config starts the `Loaded` a loader
        // boxed.
        drop(unsafe { Box::from_raw(config as *mut Loaded) });
    }
}

/// A loader's work for C: the config, or NULL with the message in `error`.
///
/// # Safety
/// `bytes` points to `len` readable bytes; `error` to `error_len` writable ones, or is
/// null.
unsafe fn load_for_c(
    load: fn(&[u8]) -> Result<Box<Loaded>, String>,
    bytes: *const u8,
    len: usize,
    error: *mut c_char,
    error_len: usize,
) -> *const Config {
    // SAFETY: the function's contract.
    let bytes = unsafe { std::slice::from_raw_parts(bytes, len) };
    match load(bytes) {
        Ok(loaded) => Box::into_raw(loaded) as *const Config,
        Err(message) => {
            if !error.is_null() && error_len > 0 {
                let n = message.len().min(error_len - 1);
                // SAFETY: the function's contract; `n + 1 <= error_len`.
                unsafe {
                    std::ptr::copy_nonoverlapping(message.as_ptr(), error as *mut u8, n);
                    *error.add(n) = 0;
                }
            }
            std::ptr::null()
        }
    }
}

/// Per kernel: its name, its type (generic over the element type) and its dtypes
/// (numpy's name and the element type). Defines `ptl_kernel_*`, `ptl_load_*` and
/// `EXPORTS`.
macro_rules! exports {
    ($($name:ident: $k:ident [$($dt:ident => $t:ty),*];)*) => {
        $(mod $name {$(
            pub mod $dt {
                use super::super::*;

                /// The kernel, with the kernel ABI.
                ///
                /// # Safety
                /// The kernel contract (`kernels::entry`), with a config of this
                /// kernel's loader.
                #[unsafe(export_name = concat!("ptl_kernel_", stringify!($name), "_", stringify!($dt)))]
                pub unsafe extern "C" fn entry(
                    ctx: *mut PtCtx,
                    args: *mut PtArray,
                    n_inputs: i32,
                    n_outputs: i32,
                    config: *const u8,
                ) -> i32 {
                    // SAFETY: the function's contract.
                    unsafe { crate::kernels::entry::<$k<$t>>(ctx, args, n_inputs, n_outputs, config) }
                }

                pub fn load_rust(bytes: &[u8]) -> Result<Box<Loaded>, String> {
                    Loaded::load::<$k<$t>>(bytes)
                }

                pub fn type_id() -> TypeId {
                    TypeId::of::<$k<$t>>()
                }

                /// The kernel's loader (see the module's documentation).
                ///
                /// # Safety
                /// `bytes` points to `len` readable bytes; `error` to `error_len`
                /// writable ones, or is null.
                #[unsafe(export_name = concat!("ptl_load_", stringify!($name), "_", stringify!($dt)))]
                pub unsafe extern "C" fn load(
                    bytes: *const u8,
                    len: usize,
                    error: *mut c_char,
                    error_len: usize,
                ) -> *const Config {
                    // SAFETY: the function's contract.
                    unsafe { load_for_c(load_rust, bytes, len, error, error_len) }
                }
            }
        )*})*

        const EXPORTS: &[Export] = &[$($(Export {
            kernel: stringify!($name),
            dtype: stringify!($dt),
            entry: $name::$dt::entry,
            load: $name::$dt::load,
            load_rust: $name::$dt::load_rust,
            type_id: $name::$dt::type_id,
        },)*)*];
    };
}

exports! {
    dot: Dot [float64 => f64, float32 => f32];
    sort: Sort [float64 => f64, float32 => f32, int64 => i64];
    cholesky: Cholesky [float64 => f64, float32 => f32];
    solve_triangular: SolveTriangular [float64 => f64, float32 => f32];
    solve: Solve [float64 => f64, float32 => f32];
    cholesky_solve: CholeskySolve [float64 => f64, float32 => f32];
    matrix_inverse: MatrixInverse [float64 => f64, float32 => f32];
    det: Det [float64 => f64, float32 => f32];
    slogdet: SLogDet [float64 => f64, float32 => f32];
    lu_factor: LUFactor [float64 => f64, float32 => f32];
    lu: LU [float64 => f64, float32 => f32];
    pivot_to_permutations: PivotToPermutations [int32 => i32, int64 => i64];
    eigh: Eigh [float64 => f64, float32 => f32];
    svd: Svd [float64 => f64, float32 => f32];
    qr: Qr [float64 => f64, float32 => f32];
    matrix_pinv: MatrixPinv [float64 => f64, float32 => f32];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{Layout, Stride};
    use std::marker::PhantomData;

    fn cholesky() -> Cholesky<f64> {
        Cholesky {
            parallel: false,
            layouts: vec![Layout {
                order: vec![1, 0],
                strides: vec![Stride::Packed, Stride::Static(-8)],
            }],
            lower: true,
            element: PhantomData,
        }
    }

    /// The C loader of `e`, for `bytes`: the config, or the message (in a buffer of
    /// `n`).
    fn load_c(e: &Export, bytes: &[u8], n: usize) -> Result<*const Config, String> {
        let mut error = vec![0 as c_char; n];
        // SAFETY: valid bytes and error buffer.
        let config = unsafe { (e.load)(bytes.as_ptr(), bytes.len(), error.as_mut_ptr(), n) };
        if config.is_null() {
            // SAFETY: the loader wrote a NUL-terminated message.
            Err(unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .into_owned())
        } else {
            Ok(config)
        }
    }

    #[test]
    fn loaders_give_back_the_saved_kernel() {
        let e = of::<Cholesky<f64>>().unwrap();
        assert_eq!(e.entry_symbol(), "ptl_kernel_cholesky_float64");
        assert!(of::<Cholesky<f32>>().is_some_and(|e| e.dtype == "float32"));

        let bytes = saved(&serialized(&cholesky()).unwrap(), 0b10);
        let loaded = e.load(&bytes).unwrap();
        assert_eq!(loaded.writable(), 0b10);
        assert_eq!(loaded.kernel().output_layouts(), cholesky().layouts);

        let config = load_c(e, &bytes, 64).unwrap();
        // SAFETY: a config the loader made, freed once.
        unsafe { ptl_kernel_free(config) };

        assert!(load_c(e, &bytes[..bytes.len() - 1], 64).is_err());
        let mut longer = bytes.clone();
        longer.push(0);
        assert_eq!(
            load_c(e, &longer, 64).unwrap_err(),
            "1 bytes after the kernel"
        );
        // truncated to the buffer, with the NUL
        assert_eq!(load_c(e, &[9], 16).unwrap_err(), "a kernel saved ");
    }

    #[test]
    fn every_symbol_is_unique() {
        let mut names: Vec<String> = symbols().into_iter().map(|(n, _)| n).collect();
        let n = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n);
    }
}
