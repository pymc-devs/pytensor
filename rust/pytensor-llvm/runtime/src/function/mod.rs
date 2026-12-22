//! A compiled function: the generated kernel of a whole graph (Python's `driver.py`),
//! with the types of its arguments.
//!
//! The kernel has the kernel ABI. Every graph input is an input; every graph output is
//! an output, provided (static shapes: C-contiguous memory the caller gives) or returned
//! (the kernel hands over one reference to a buffer, never a view). Everything else
//! (which kernels run, where values live, when they are released) is in the generated
//! code.
//!
//! This is where calls from outside (Python, the C API) meet it: their arrays are
//! checked against the types here, and outputs land where the caller wants them: in
//! memory it provides (written directly when the kernel can, else copied there) or in
//! new buffers. Calls run in a `Session`, which keeps what they need between them, so
//! that calling a function with static shapes allocates nothing.

pub mod capi;

use crate::abi::{
    KernelFn, OwnedBuf, PT_OWNED, PT_PROVIDED, PtArray, c_strides, checked_nbytes, overlaps,
};
use crate::array::{OwnedArray, PtArrayMut, PtArrayRef};
use crate::dtype::DType;
use crate::runtime::error::{PtErrorSite, SITE_ALLOC, SITE_ARGUMENT, SITE_INTERNAL};
use crate::runtime::parallel::CallerWaits;
use crate::runtime::{PtCtx, runtime};
use serde::{Deserialize, Serialize};
use std::sync::atomic::Ordering;

pub type R<T> = Result<T, String>;

/// A failed call. What failed is the error of the session's context,
/// `session.ctx.error`, its path outermost first.
#[derive(Debug)]
pub struct CallFailed;

/// The type of an argument: dtype and static lengths (None where only known at run
/// time).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArgType {
    pub dtype: DType,
    pub shape: Vec<Option<u64>>,
}

impl ArgType {
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn static_shape(&self) -> Option<Vec<i64>> {
        self.shape.iter().map(|s| s.map(|n| n as i64)).collect()
    }

    /// Static lengths, -1 where only known at run time.
    pub fn shape_or_unknown(&self) -> Vec<i64> {
        self.shape
            .iter()
            .map(|s| s.map_or(-1, |n| n as i64))
            .collect()
    }

    fn check(&self, shape: &[i64]) -> R<()> {
        if shape.len() != self.ndim() {
            return Err(format!(
                "expected {} axes, got {}",
                self.ndim(),
                shape.len()
            ));
        }
        for (a, (&n, s)) in shape.iter().zip(&self.shape).enumerate() {
            if n < 0 {
                return Err(format!("negative length on axis {a}"));
            }
            if let Some(s) = s
                && n as u64 != *s
            {
                return Err(format!("length {n} on axis {a}, the type says {s}"));
            }
        }
        Ok(())
    }
}

/// What a compiled function takes and returns, and how it runs: everything the runtime
/// needs besides the kernel to make a `Function` of it. The extension saves it from
/// what the compiled program knows (`save`), and every function is made from those
/// bytes (`load`, `Function::new`): in Python, and in a program exported to run
/// without Python (`capi::ptl_function_new`), which holds them as a constant.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionSignature {
    pub inputs: Vec<ArgType>,
    /// per input: does the generated code assume C-contiguous memory?
    pub contiguous_inputs: Vec<bool>,
    pub outputs: Vec<ArgType>,
    /// per output: does the kernel write it into memory the caller provides (static
    /// shapes only), else return a buffer?
    pub provided: Vec<bool>,
    /// may the kernel run work on the runtime's thread pool?
    pub uses_pool: bool,
}

impl FunctionSignature {
    /// The signature as bytes (postcard), for `load`.
    pub fn save(&self) -> Vec<u8> {
        postcard::to_allocvec(self).expect("a function signature always serializes")
    }

    /// The signature `save` made the bytes `bytes` of.
    pub fn load(bytes: &[u8]) -> R<FunctionSignature> {
        postcard::from_bytes(bytes).map_err(|e| format!("invalid function signature: {e}"))
    }
}

/// Where the caller wants an output.
pub enum Destination<'c> {
    /// in a new buffer
    New,
    /// in this memory
    Into(PtArrayMut<'c>),
}

pub struct Function {
    kernel: KernelFn,
    config: *const u8,
    pub inputs: Vec<ArgType>,
    /// inputs the generated code assumes C-contiguous (Python calls copy other arrays,
    /// the C API rejects them)
    pub contiguous_inputs: Vec<bool>,
    pub outputs: Vec<ArgType>,
    /// per output: the kernel writes it into provided memory (else returns a buffer)
    provided: Vec<bool>,
    /// per provided output: its static shape, then its C-contiguous strides (what the
    /// kernel gets as its shape and strides; empty for returned outputs)
    provided_shapes_and_strides: Vec<Vec<i64>>,
    /// per provided output: its size in bytes
    provided_bytes: Vec<usize>,
    /// how many i64s the shapes and strides of the returned outputs take
    returned_shapes_and_strides_len: usize,
    /// may the kernel run work on the runtime's thread pool (`runs_on_pool`)?
    uses_pool: bool,
    /// check after every successful call that the kernel released all memory it took
    /// but the outputs it returns (`set_check_memory`)
    check_memory: std::sync::atomic::AtomicBool,
}

// SAFETY: the kernel and its config are usable from any thread (`Function::new`'s
// contract); the rest is plain data.
unsafe impl Send for Function {}
// SAFETY: as above.
unsafe impl Sync for Function {}

impl Function {
    /// Check after every successful call that it released all memory it took but its
    /// returned outputs (a test of the generated code: a leak is an error).
    pub fn set_check_memory(&self, on: bool) {
        self.check_memory.store(on, Ordering::Relaxed);
    }

    /// # Safety
    /// `address` is a function with the kernel ABI and `config` the config it expects,
    /// both valid as long as the function is used, from any thread. It computes
    /// outputs of the types `signature.outputs` from inputs of the types
    /// `signature.inputs`, writing the `provided` ones into the C-contiguous memory it
    /// gets and returning a buffer reference for the others (the kernel contract).
    pub unsafe fn new(address: usize, config: usize, signature: FunctionSignature) -> R<Function> {
        let FunctionSignature {
            inputs,
            contiguous_inputs,
            outputs,
            provided,
            uses_pool,
        } = signature;
        // SAFETY: a null or a function pointer of this type (the function's contract).
        let kernel = unsafe { std::mem::transmute::<usize, Option<KernelFn>>(address) }
            .ok_or("null function")?;
        if contiguous_inputs.len() != inputs.len() || provided.len() != outputs.len() {
            return Err("one flag per argument".into());
        }
        let mut provided_shapes_and_strides = vec![];
        let mut provided_bytes = vec![];
        let mut returned_shapes_and_strides_len = 0;
        for (o, t) in outputs.iter().enumerate() {
            if !provided[o] {
                provided_shapes_and_strides.push(vec![]);
                provided_bytes.push(0);
                returned_shapes_and_strides_len += 2 * t.ndim();
                continue;
            }
            let Some(shape) = t.static_shape() else {
                return Err(format!("output {o}: provided, but its shape isn't static"));
            };
            let itemsize = t.dtype.itemsize();
            provided_bytes.push(
                checked_nbytes(&shape, itemsize)
                    .ok_or_else(|| crate::abi::bad_size("output", &shape))?,
            );
            let strides = c_strides(&shape, itemsize as i64);
            provided_shapes_and_strides.push([shape, strides].concat());
        }
        Ok(Function {
            kernel,
            config: config as *const u8,
            inputs,
            contiguous_inputs,
            outputs,
            provided,
            provided_shapes_and_strides,
            provided_bytes,
            returned_shapes_and_strides_len,
            uses_pool,
            check_memory: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Does a call in a session with the context `ctx` run on the runtime's thread
    /// pool? It does when the function may use the pool, and the session allows
    /// parallelism. The whole call then runs on one of the pool's threads, so that its
    /// parallel parts start there and only what other threads steal leaves it, instead
    /// of each of them hopping over to the pool and back (rayon runs work on the
    /// calling thread only when that is one of its own).
    pub fn runs_on_pool(&self, ctx: &PtCtx) -> bool {
        self.uses_pool && ctx.parallel && runtime().threads() > 1
    }

    pub fn n_inputs(&self) -> usize {
        self.inputs.len()
    }

    pub fn n_outputs(&self) -> usize {
        self.outputs.len()
    }

    /// Check input `k`: its dtype, its shape against the type, and that it is
    /// C-contiguous if the function was compiled for that.
    pub fn check_input(&self, k: usize, a: &PtArrayRef) -> R<()> {
        let t = &self.inputs[k];
        if a.dtype() != t.dtype {
            return Err(format!(
                "input {k}: an array of {} is expected, got one of {}",
                t.dtype.numpy_name(),
                a.dtype().numpy_name()
            ));
        }
        t.check(a.shape()).map_err(|m| format!("input {k}: {m}"))?;
        if self.contiguous_inputs[k] && !a.is_c_contiguous() {
            return Err(format!(
                "input {k}: must be C-contiguous (the function was compiled for C-contiguous inputs)"
            ));
        }
        Ok(())
    }

    /// Run the function in `session`, with `inputs` and the destinations of the
    /// outputs (`outputs`, one per output). Inputs are checked against their types
    /// (`check_input`), memory for outputs against the output types and against
    /// overlapping the inputs and each other.
    ///
    /// Returns the outputs whose destination is `Destination::New`: (output, array),
    /// in output order. Those the caller doesn't take are released. On an error,
    /// nothing is returned (and nothing is kept).
    pub fn call<'s, 'c>(
        &self,
        session: &'s mut Session,
        inputs: impl IntoIterator<Item = R<PtArrayRef<'c>>>,
        outputs: impl IntoIterator<Item = R<Destination<'c>>>,
    ) -> Result<std::vec::Drain<'s, (usize, OwnedArray)>, CallFailed> {
        let s = session;
        s.ctx.error.clear();
        if let Err(message) = self.prepare(s, inputs, outputs) {
            s.ctx.error.set(&SITE_ARGUMENT, &message);
            return Err(CallFailed);
        }
        // SAFETY: the arguments of this call, checked by `prepare`; the arrays they
        // describe are borrowed for `'c`, which lasts until we return.
        let result = unsafe { self.run(s) };
        if result.is_err() {
            s.ctx.error.finish();
        }
        result?;
        Ok(s.results.drain(..))
    }

    /// Check the arguments of a call and put them into `s`.
    fn prepare<'c>(
        &self,
        s: &mut Session,
        inputs: impl IntoIterator<Item = R<PtArrayRef<'c>>>,
        outputs: impl IntoIterator<Item = R<Destination<'c>>>,
    ) -> R<()> {
        s.args.clear();
        s.targets.clear();
        s.in_ranges.clear();
        s.out_ranges.clear();
        s.results.clear();
        for a in inputs {
            let k = s.args.len();
            if k == self.n_inputs() {
                return Err(format!("expected {} inputs", self.n_inputs()));
            }
            let a = a?;
            self.check_input(k, &a)?;
            s.in_ranges.push(a.extent());
            s.args.push(a.to_abi());
        }
        for d in outputs {
            let o = s.targets.len();
            if s.args.len() != self.n_inputs() || o == self.n_outputs() {
                return Err(format!(
                    "expected {} inputs and {} outputs",
                    self.n_inputs(),
                    self.n_outputs()
                ));
            }
            let target = self.target(s, o, d?)?;
            s.targets.push(target);
        }
        if s.args.len() != self.n_inputs() || s.targets.len() != self.n_outputs() {
            return Err(format!(
                "expected {} inputs and {} outputs, got {} and {}",
                self.n_inputs(),
                self.n_outputs(),
                s.args.len(),
                s.targets.len()
            ));
        }
        Ok(())
    }

    /// Where output `o` goes, for `destination`.
    fn target(&self, s: &mut Session, o: usize, destination: Destination) -> R<Target> {
        let t = &self.outputs[o];
        let Destination::Into(m) = destination else {
            return Ok(Target {
                array: PtArray {
                    data: std::ptr::null_mut(),
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    owner: std::ptr::null_mut(),
                    ndim: t.ndim() as i32,
                    dtype: t.dtype.code(),
                    flags: 0,
                },
                direct: false,
            });
        };
        if m.dtype() != t.dtype {
            return Err(format!(
                "provided output {o}: an array of {} is expected, got one of {}",
                t.dtype.numpy_name(),
                m.dtype().numpy_name()
            ));
        }
        t.check(m.shape())
            .map_err(|e| format!("provided output {o}: {e}"))?;
        let r = m.extent();
        if let Some(i) = s.in_ranges.iter().position(|&x| overlaps(x, r)) {
            return Err(format!(
                "provided output {o} overlaps the memory of input {i}"
            ));
        }
        if s.out_ranges.iter().any(|&x| overlaps(x, r)) {
            return Err(format!(
                "provided output {o} overlaps another provided output"
            ));
        }
        s.out_ranges.push(r);
        Ok(Target {
            direct: self.provided[o] && m.is_c_contiguous(),
            array: m.into_abi(),
        })
    }

    /// Run the kernel with the inputs in `s.args` and the outputs `s.targets`, and put
    /// the new arrays into `s.results`.
    ///
    /// # Safety
    /// `s.args` holds the inputs and `s.targets` the outputs of a call (`call`), all of
    /// them checked, and the arrays they describe are borrowed until we return.
    unsafe fn run(&self, s: &mut Session) -> Result<(), CallFailed> {
        let (n_in, n_out) = (self.n_inputs(), self.n_outputs());
        s.shapes_and_strides.clear();
        s.shapes_and_strides
            .resize(self.returned_shapes_and_strides_len, 0);
        let returned_storage = s.shapes_and_strides.as_mut_ptr();
        let mut at = 0;
        s.staged.clear();
        for (o, t) in self.outputs.iter().enumerate() {
            let nd = t.ndim();
            let mut arg = PtArray {
                data: std::ptr::null_mut(),
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                owner: std::ptr::null_mut(),
                ndim: nd as i32,
                dtype: t.dtype.code(),
                flags: 0,
            };
            let mut staged = None;
            if self.provided[o] {
                // (kernels don't write the shapes and strides of provided outputs)
                let storage = self.provided_shapes_and_strides[o].as_ptr() as *mut i64;
                arg.shape = storage;
                // SAFETY: the storage has 2 * nd entries.
                arg.strides = unsafe { storage.add(nd) };
                arg.flags = PT_PROVIDED;
                let target = &s.targets[o];
                arg.data = if target.direct {
                    target.array.data
                } else {
                    let n = self.provided_bytes[o];
                    let Some(buf) = s.ctx.alloc(n) else {
                        s.ctx
                            .error
                            .set(&SITE_ALLOC, &format!("could not allocate {n} bytes"));
                        return Err(CallFailed);
                    };
                    let data = buf.data();
                    staged = Some(buf);
                    data
                };
            } else {
                // SAFETY: `returned_storage` has `returned_shapes_and_strides_len`
                // entries, 2 * nd of them this output's.
                unsafe {
                    arg.shape = returned_storage.add(at);
                    arg.strides = returned_storage.add(at + nd);
                }
                at += 2 * nd;
            }
            s.staged.push(staged);
            s.args.push(arg);
        }
        let ctx = &mut s.ctx;
        let mark = ctx.scratch_mark();
        let buffers = ctx.buffers;
        let (kernel, config, args) = (self.kernel, self.config, s.args.as_mut_ptr());
        // SAFETY: the kernel contract (`new`): `ctx` is ours for the call; the inputs
        // are valid arrays of their types, borrowed until we return; provided outputs
        // are C-contiguous memory of their static shapes (allocated here, or the
        // caller's) that overlaps no input; returned outputs have no data and storage
        // for their shapes (this function's contract).
        let run = |ctx: &mut PtCtx| unsafe { kernel(ctx, args, n_in as i32, n_out as i32, config) };
        let rc = if self.runs_on_pool(ctx) {
            // (we wait for the pool, and nobody else uses the context and arguments
            // meanwhile)
            let call = CallerWaits((&mut *ctx, run));
            runtime().install(move || {
                let (ctx, run) = call.into_inner();
                run(ctx)
            })
        } else {
            run(ctx)
        };
        let leaked = if rc == 0 && self.check_memory.load(Ordering::Relaxed) {
            // what the kernel took and didn't give up: scratch pieces, and buffer
            // references but those of the outputs it returns
            let returned = (0..n_out)
                .filter(|&o| !self.provided[o] && s.args[n_in + o].flags & PT_OWNED != 0)
                .count() as i64;
            let scratch = s.ctx.scratch_taken_since(mark);
            let held = s.ctx.buffers - buffers - returned;
            (scratch > 0 || held != 0).then(|| {
                format!(
                    "memory check: the call left {scratch} pieces of scratch memory and \
                     {held} buffer references it didn't release"
                )
            })
        } else {
            None
        };
        let ctx = &mut s.ctx;
        ctx.scratch_release(mark);
        // What failed, as a site and its detail. A failure the kernel reported is
        // already the context's error.
        let kernel_failed = rc != 0 && ctx.error.is_set();
        let mut result: Result<(), (&PtErrorSite, String)> = match (rc, leaked) {
            (0, None) => Ok(()),
            (0, Some(message)) => Err((&SITE_INTERNAL, message)),
            _ => Err((&SITE_INTERNAL, format!("error {rc} without a message"))),
        };
        // every output: what it is in (also on failure, to release it)
        for (o, t) in self.outputs.iter().enumerate() {
            let raw = s.args[n_in + o];
            let target = s.targets[o];
            let buf = if self.provided[o] {
                s.staged[o].take()
            } else {
                // SAFETY: a returned output's owner is one reference handed to us.
                (raw.flags & PT_OWNED != 0).then(|| unsafe { OwnedBuf::from_raw(raw.owner) })
            };
            if result.is_err() || target.direct {
                continue;
            }
            let internal = |e: String| (&SITE_INTERNAL, format!("output {o}: {e}"));
            result = (|| {
                let buf = buf
                    .ok_or("the function returned no buffer".to_string())
                    .map_err(internal)?;
                let nd = t.ndim();
                // SAFETY: the output's shape and strides storage: nd lengths and nd
                // strides, which the kernel wrote (returned) or we did (provided).
                let (shape, strides) = unsafe {
                    (
                        std::slice::from_raw_parts(raw.shape, nd).to_vec(),
                        std::slice::from_raw_parts(raw.strides, nd).to_vec(),
                    )
                };
                let array = OwnedArray::in_buffer(buf, raw.data, shape, strides, t.dtype)
                    .map_err(internal)?;
                if !self.provided[o] {
                    t.check(array.shape()).map_err(internal)?;
                }
                if target.array.data.is_null() {
                    s.results.push((o, array));
                    return Ok(());
                }
                // SAFETY: the caller's memory, checked as an array to write and
                // borrowed until we return (this function's contract).
                let mut into = unsafe { PtArrayMut::from_raw(&target.array) }.map_err(internal)?;
                if array.shape() != into.shape() {
                    // The caller's memory doesn't fit the result: an argument error,
                    // found only now that the result's shape is known.
                    return Err((
                        &SITE_ARGUMENT,
                        format!(
                            "provided output {o}: shape mismatch: the result has shape \
                             {:?}, got {:?}",
                            array.shape(),
                            into.shape()
                        ),
                    ));
                }
                into.copy_from(&array.as_ref()).map_err(internal)
            })();
        }
        let Err((site, detail)) = result else {
            return Ok(());
        };
        s.results.clear();
        if !kernel_failed {
            s.ctx.error.set(site, &detail);
        }
        Err(CallFailed)
    }
}

/// Where calls of functions run: their context (scratch memory, errors, the random
/// state), and what calls keep between them, so that calling a function with static
/// shapes allocates nothing. One call at a time; any function can use it.
#[derive(Default)]
pub struct Session {
    pub ctx: PtCtx,
    /// inputs ++ outputs, as the kernel gets them
    args: Vec<PtArray>,
    /// per output: where the caller wants it
    targets: Vec<Target>,
    /// per output: a buffer we allocated for a provided output whose destination the
    /// kernel can't write directly
    staged: Vec<Option<OwnedBuf>>,
    /// the shapes and strides of the returned outputs (the kernel writes them)
    shapes_and_strides: Vec<i64>,
    /// byte ranges of the inputs and of the memory for outputs of the call
    in_ranges: Vec<(usize, usize)>,
    out_ranges: Vec<(usize, usize)>,
    /// the new arrays of the call (`call` hands them out)
    results: Vec<(usize, OwnedArray)>,
}

// SAFETY: the context is Send; between calls the pointers kept are never used again
// (`call` clears them first), and the rest are buffer references, which are Send.
unsafe impl Send for Session {}

impl Session {
    pub fn new() -> Session {
        Session::default()
    }
}

#[derive(Clone, Copy)]
struct Target {
    /// the caller's memory (an array to write, borrowed for the call); null data: a new
    /// array
    array: PtArray,
    /// the kernel writes the caller's memory itself
    direct: bool,
}
