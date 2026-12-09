//! Runs the exported package `model` (`pytensor/link/llvm/export.py`), linked with the
//! runtime, through the C API, as a program without Python would.
//!
//! The function's inputs are read from stdin: their values, whitespace separated, input
//! after input, each in C order, as many as its static shape holds (float64 inputs
//! with static shapes only). Each output is printed on a line of its own, its values
//! in C order. A failed call prints the error and exits with 1.

use pytensor_llvm_runtime::abi::PtArray;
use pytensor_llvm_runtime::function::capi::{Function, PtTypeInfo, ptl_function_api};
use std::ffi::{CStr, c_char, c_void};
use std::io::Read;

unsafe extern "C" {
    /// The function, a `PtFunction*`, which C sees as opaque.
    fn ptl_package_model(error: *mut c_char, error_len: usize) -> *const c_void;
}

/// The static lengths of a type from `input_type` or `output_type`.
fn shape_of(info: &PtTypeInfo) -> Vec<i64> {
    // SAFETY: the API hands out `ndim` lengths, valid while the function lives.
    (0..info.ndim as usize)
        .map(|d| unsafe { *info.static_shape.add(d) })
        .collect()
}

fn main() {
    let mut error = [0 as c_char; 512];
    // SAFETY: a buffer of that many bytes.
    let f = unsafe { ptl_package_model(error.as_mut_ptr(), error.len()) } as *const Function;
    if f.is_null() {
        // SAFETY: the entry wrote a NUL-terminated message.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) };
        eprintln!("the package can't be set up: {}", message.to_string_lossy());
        std::process::exit(1);
    }
    // SAFETY: the runtime's static table.
    let api = unsafe { &*ptl_function_api() };
    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .expect("inputs on stdin");
    let mut values = text
        .split_whitespace()
        .map(|v| v.parse::<f64>().expect("inputs are numbers"));

    // SAFETY (the API calls below): `f` is a live function, the indices are in range,
    // and the arrays describe memory that lives until the call returns.
    let n_in = unsafe { (api.n_inputs)(f) };
    let mut data: Vec<(Vec<f64>, Vec<i64>, Vec<i64>)> = vec![];
    for i in 0..n_in {
        let mut info = PtTypeInfo {
            dtype: 0,
            ndim: 0,
            static_shape: std::ptr::null(),
        };
        assert_eq!(unsafe { (api.input_type)(f, i, &mut info) }, 0);
        assert_eq!(info.dtype, 0, "input {i}: only float64 inputs");
        let shape = shape_of(&info);
        assert!(
            shape.iter().all(|&n| n >= 0),
            "input {i}: only static shapes"
        );
        let n = shape.iter().product::<i64>() as usize;
        let input: Vec<f64> = values.by_ref().take(n).collect();
        assert_eq!(input.len(), n, "input {i}: {n} values are needed");
        let mut strides = vec![8i64; shape.len()];
        for d in (0..shape.len().saturating_sub(1)).rev() {
            strides[d] = strides[d + 1] * shape[d + 1];
        }
        data.push((input, shape, strides));
    }
    let inputs: Vec<PtArray> = data
        .iter_mut()
        .map(|(input, shape, strides)| PtArray {
            data: input.as_mut_ptr() as *mut u8,
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            owner: std::ptr::null_mut(),
            ndim: shape.len() as i32,
            dtype: 0,
            flags: 0,
        })
        .collect();
    // Outputs in memory the runtime allocates: it fills in their shapes and strides.
    let n_out = unsafe { (api.n_outputs)(f) };
    let mut headers: Vec<(Vec<i64>, Vec<i64>)> = vec![];
    let mut dtypes = vec![];
    for o in 0..n_out {
        let mut info = PtTypeInfo {
            dtype: 0,
            ndim: 0,
            static_shape: std::ptr::null(),
        };
        assert_eq!(unsafe { (api.output_type)(f, o, &mut info) }, 0);
        let n = (info.ndim as usize).max(1);
        headers.push((vec![0; n], vec![0; n]));
        dtypes.push((info.dtype, info.ndim));
    }
    let mut outputs: Vec<PtArray> = headers
        .iter_mut()
        .zip(&dtypes)
        .map(|((shape, strides), &(dtype, ndim))| PtArray {
            data: std::ptr::null_mut(),
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            owner: std::ptr::null_mut(),
            ndim,
            dtype,
            flags: 0,
        })
        .collect();

    let session = unsafe { (api.session_new)(f) };
    let rc = unsafe { (api.call)(session, inputs.as_ptr(), outputs.as_mut_ptr()) };
    if rc != 0 {
        // SAFETY: the error of the failed call, valid until the next one.
        let e = unsafe { &*(api.last_error)(session) };
        let text = |s: &pytensor_llvm_runtime::runtime::error::PtStr| {
            // SAFETY: the API's strings are NUL-terminated.
            unsafe { CStr::from_ptr(s.data) }
                .to_string_lossy()
                .into_owned()
        };
        // SAFETY: a failed call's error has a site.
        let site = unsafe { &*e.site };
        eprintln!(
            "{} in {}: {} {}",
            text(&site.exception),
            text(&site.origin),
            text(&site.message),
            text(&e.detail)
        );
        std::process::exit(1);
    }
    for (o, out) in outputs.iter().enumerate() {
        assert_eq!(
            dtypes[o].0, 0,
            "output {o}: only float64 outputs are printed"
        );
        let ndim = out.ndim as usize;
        // SAFETY: the call filled in `ndim` lengths and strides.
        let (shape, strides) = unsafe {
            (
                std::slice::from_raw_parts(out.shape, ndim),
                std::slice::from_raw_parts(out.strides, ndim),
            )
        };
        let n = shape.iter().product::<i64>();
        let mut line = vec![];
        for flat in 0..n {
            let (mut rest, mut offset) = (flat, 0);
            for d in (0..ndim).rev() {
                offset += (rest % shape[d]) * strides[d];
                rest /= shape[d];
            }
            // SAFETY: an element of the output, by its strides.
            line.push(unsafe { *(out.data.offset(offset as isize) as *const f64) });
        }
        let line: Vec<String> = line.iter().map(|v| format!("{v:.17e}")).collect();
        println!("{}", line.join(" "));
        unsafe { (api.buffer_decref)(out.owner) };
    }
    unsafe {
        (api.session_free)(session);
        (api.function_decref)(f);
    }
}
