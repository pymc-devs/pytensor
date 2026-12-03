//! Writing Rust kernels.
//!
//! A kernel is a type that holds its parameters and implements `Kernel`: a safe
//! function from the inputs to the outputs. `entry::<K>` is its function with the
//! kernel ABI (`abi::KernelFn`), and a `K` is its config:
//!
//! ```ignore
//! pub struct Negate<T> { mode: OutputMode, layouts: Vec<Layout>, _t: PhantomData<T> }
//!
//! impl<T: Element + Neg<Output = T>> Kernel for Negate<T> {
//!     fn arity(&self) -> (usize, usize) { (1, 1) }
//!     fn output_layouts(&self) -> &[Layout] { &self.layouts }
//!     fn run(&self, ctx: &mut PtCtx, mut args: Args) -> KernelResult {
//!         let x = args.inputs.array::<T>(0)?;
//!         let mut out = args.outputs.array::<T>(ctx, 0, self.mode, x.shape())?;
//!         zip_lanes(&x, &mut out, 0, |x, mut out| { ... })
//!     }
//! }
//! ```
//!
//! A kernel is made for the layouts of its inputs (what is known when the program is
//! planned), and chooses the layouts of its outputs then (`Kernel::output_layouts`,
//! packed). The outputs it gets from `Args` have them: what it allocates is allocated
//! in them, and memory provided for an output is provided in them. Whether an output
//! is provided or allocated (its `OutputMode`) is the planner's choice, made with the
//! kernel.
//!
//! Writing a kernel needs no `unsafe`. `Args` hands out the arguments of the call as
//! the views of `crate::array`, and as typed arrays (`Array<T>`, `ArrayMut<T>`) on top
//! of those. What a kernel asks for is checked against what it was called with: the
//! number of inputs and outputs, the dtype of every array it wants as an array of `T`,
//! the number of axes and whether an output is provided or to be produced. A kernel
//! that was planned for other arguments than it gets fails with an error.
//!
//! What can't be checked is that the memory the arguments describe is there. That is
//! the contract of the call, which `entry` takes on (see there); it is the one place
//! that turns the raw arguments into `Args`.
//!
//! A kernel may write an output in place of an input where its op destroys the input
//! and the caller lets it (the planner decides, per call: `Config::writable`). It
//! produces the output with `Outputs::from_input`, which gives it the output holding
//! the input's values: the input itself, put into the output's slot, if it may take
//! it, else new memory with a copy. A kernel that doesn't take its inputs allocates:
//! slower, but just as right. An input the kernel took can't be read as an input any
//! more (`Inputs::get` refuses it), nor taken once it was.

pub mod linalg;
pub mod sort;

use crate::abi::{OutputMode, PtArray};
use crate::array::{OutSlot, PtArrayMut, PtArrayRef};
use crate::dtype::DType;
use crate::layout::Layout;
use crate::runtime::PtCtx;
use crate::runtime::error::{
    PtErrorSite, SITE_INTERNAL, SITE_KERNEL_LINALG, SITE_KERNEL_VALUE, SITE_NUMBA,
};
use faer::{MatMut, MatRef};
use std::cell::Cell;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use zerocopy::{FromBytes, Immutable, IntoBytes};

/// The element types of arrays.
///
/// Elements are plain data: zerocopy checks that every bit pattern of the type is a
/// value and that it has no padding (`FromBytes`, `IntoBytes`), so array memory can be
/// read and written as elements. `bool` isn't one: only 0 and 1 are bools.
///
/// # Safety
/// `DTYPE` is the dtype whose elements have exactly this type's representation (its
/// size is checked where the impls are made).
pub unsafe trait Element:
    FromBytes + IntoBytes + Immutable + Copy + Send + Sync + 'static
{
    const DTYPE: DType;
}

macro_rules! element {
    ($($t:ty => $d:ident),*) => {$(
        // SAFETY: the numpy dtype of this primitive type.
        unsafe impl Element for $t {
            const DTYPE: DType = DType::$d;
        }
        const _: () = assert!(size_of::<$t>() == DType::$d.itemsize());
    )*};
}
element!(f64 => Float64, f32 => Float32, i64 => Int64, i32 => Int32, i16 => Int16, i8 => Int8, u8 => Uint8, u16 => Uint16, u32 => Uint32, u64 => Uint64);

/// A failed kernel call: the site, whose kind decides the exception Python raises, and
/// the message, which becomes the error's detail. From a `String` or `&str`: invalid
/// arguments (`ERR_VALUE`), so that `?` and `.into()` work on the errors of the array
/// views.
#[derive(Debug)]
pub struct KernelError {
    pub site: &'static PtErrorSite,
    pub message: String,
}

impl KernelError {
    /// A linear algebra failure (LinAlgError): a singular matrix, no convergence.
    pub fn linalg(message: impl Into<String>) -> Self {
        KernelError {
            site: &SITE_KERNEL_LINALG,
            message: message.into(),
        }
    }

    /// An internal error (RuntimeError): a bug, or a broken contract.
    pub fn runtime(message: impl Into<String>) -> Self {
        KernelError {
            site: &SITE_INTERNAL,
            message: message.into(),
        }
    }
}

impl From<String> for KernelError {
    fn from(message: String) -> Self {
        KernelError {
            site: &SITE_KERNEL_VALUE,
            message,
        }
    }
}

impl From<&str> for KernelError {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

/// What a kernel's `run` returns.
pub type KernelResult = Result<(), KernelError>;

/// A Rust kernel: its parameters, and what it computes.
pub trait Kernel: Send + Sync + 'static {
    /// (number of inputs, number of outputs)
    fn arity(&self) -> (usize, usize);

    /// The layouts of its outputs (packed), chosen when it was made, from the layouts
    /// of its inputs. `Outputs` allocates the outputs in them.
    fn output_layouts(&self) -> &[Layout];

    fn run(&self, ctx: &mut PtCtx, args: Args) -> KernelResult;

    /// May it run work on the runtime's thread pool? (A compiled function that calls
    /// such a kernel runs on the pool: `function::Function`.)
    fn uses_pool(&self) -> bool {
        false
    }
}

/// The config of a call of a Rust kernel (`const void* config` of the kernel ABI):
/// the kernel, and the inputs the call lets it overwrite (bit i: input i), which the
/// planner decided for the call. One kernel has a config per set of writable inputs
/// it is called with (`python::kernels::RustKernel::config_for`).
pub struct Config {
    /// the address of the kernel, a `K`
    pub kernel: usize,
    pub writable: u64,
}

impl Config {
    pub fn new<K: Kernel>(kernel: &K, writable: u64) -> Config {
        Config {
            kernel: kernel as *const K as usize,
            writable,
        }
    }
}

/// The kernel `K` with the kernel ABI (`abi::KernelFn`).
///
/// # Safety
/// The kernel contract: `ctx` is the live context of the call, used by nobody else
/// during it, `config` points to a `Config` of a `K`, and `args` holds `n_inputs`
/// arrays, then `n_outputs` outputs (see `Args::from_raw`, with the config's
/// writable inputs).
///
/// A panic in the kernel is caught and reported as an error: it must not unwind into
/// the generated code that called the kernel.
pub unsafe extern "C" fn entry<K: Kernel>(
    ctx: *mut PtCtx,
    args: *mut PtArray,
    n_inputs: i32,
    n_outputs: i32,
    config: *const u8,
) -> i32 {
    // SAFETY: the function's contract.
    let (config, ctx) = unsafe { (&*(config as *const Config), &mut *ctx) };
    // SAFETY: the function's contract.
    let kernel = unsafe { &*(config.kernel as *const K) };
    let run = |ctx: &mut PtCtx| {
        // SAFETY: the function's contract.
        let args = unsafe {
            Args::from_raw(
                args,
                n_inputs,
                n_outputs,
                kernel.output_layouts(),
                config.writable,
            )
        }
        .map_err(KernelError::runtime)?;
        let arity = (args.inputs.len(), args.outputs.len());
        if arity != kernel.arity() {
            return Err(KernelError::runtime(format!(
                "the kernel takes {} inputs and {} outputs, but was called with {} and {}",
                kernel.arity().0,
                kernel.arity().1,
                arity.0,
                arity.1
            )));
        }
        kernel.run(ctx, args)
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(ctx)))
        .unwrap_or_else(|p| {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(KernelError::runtime(format!(
                "internal error (panic): {}",
                msg.unwrap_or_default()
            )))
        });
    match result {
        Ok(()) => 0,
        Err(e) => ctx.fail(e.site, &e.message),
    }
}

/// The address of `entry::<K>`, for a task.
pub fn address<K: Kernel>() -> usize {
    entry::<K> as *const () as usize
}

/// A numba kernel as the kernel of a task: `config` is the address of the numba
/// cfunc, which has the kernel ABI but returns 1 when it succeeds. numba's cfunc
/// wrapper prints an exception as "unraisable" and returns 0, which must not pass for
/// success.
///
/// # Safety
/// The kernel contract, with `config` the address of such a cfunc.
pub unsafe extern "C" fn numba_entry(
    ctx: *mut PtCtx,
    args: *mut PtArray,
    n_inputs: i32,
    n_outputs: i32,
    config: *const u8,
) -> i32 {
    type NumbaFn = unsafe extern "C" fn(*mut PtCtx, *mut PtArray, i32, i32, *const u8) -> i32;
    // SAFETY: the function's contract: `config` is such a cfunc, which gets the call's
    // arguments (and no config).
    let rc = unsafe {
        let f: NumbaFn = std::mem::transmute(config);
        f(ctx, args, n_inputs, n_outputs, std::ptr::null())
    };
    // SAFETY: the function's contract.
    let ctx = unsafe { &mut *ctx };
    if rc == 1 {
        0
    } else {
        ctx.fail(&SITE_NUMBA, "")
    }
}

/// The arguments of one call.
///
/// Taking the arguments apart is on the way of every kernel call, so its steps are
/// `#[inline(always)]`: as separate functions, each returning a `Result` through
/// memory, they cost more than the checks they make. A 2 x 2 Dot called through
/// `entry` took about 120 ns that way, against 30 ns for faer's own product.
pub struct Args<'a> {
    pub inputs: Inputs<'a>,
    pub outputs: Outputs<'a>,
}

impl<'a> Args<'a> {
    /// The arguments of a call with the kernel ABI, to a kernel whose outputs have
    /// `layouts`.
    ///
    /// # Safety
    /// `args` points to `n_inputs + n_outputs` `PtArray`s (if that is more than
    /// none), ours alone during `'a`:
    /// * the first `n_inputs` are arrays to read (`PtArrayRef::from_raw`); those in
    ///   `writable` (bit i: input i) are arrays to write too (`PtArrayMut`), whose
    ///   memory no other argument overlaps,
    /// * the others are outputs to produce (`OutSlot::from_raw`), and memory that is
    ///   provided for an output overlaps no input and no other output.
    #[inline(always)]
    pub unsafe fn from_raw(
        args: *mut PtArray,
        n_inputs: i32,
        n_outputs: i32,
        layouts: &'a [Layout],
        writable: u64,
    ) -> Result<Args<'a>, String> {
        if n_inputs < 0 || n_outputs < 0 {
            return Err(format!(
                "a call with {n_inputs} inputs and {n_outputs} outputs"
            ));
        }
        let (n_inputs, n_outputs) = (n_inputs as usize, n_outputs as usize);
        let arrays: &mut [PtArray] = if n_inputs + n_outputs == 0 {
            &mut []
        } else if args.is_null() {
            return Err("the arguments of the call are NULL".into());
        } else {
            // SAFETY: the function's contract.
            unsafe { std::slice::from_raw_parts_mut(args, n_inputs + n_outputs) }
        };
        let (inputs, outputs) = arrays.split_at_mut(n_inputs);
        Ok(Args {
            inputs: Inputs {
                arrays: inputs,
                writable,
                read: Cell::new(0),
                taken: 0,
            },
            outputs: Outputs {
                arrays: outputs,
                layouts,
            },
        })
    }
}

/// The inputs of a call. (Invariant: every one is an array as `Args::from_raw` asks.)
/// A writable input is either read (`get`) or taken as an output's memory
/// (`Outputs::from_input`), never both.
pub struct Inputs<'a> {
    arrays: &'a [PtArray],
    /// bit i: the call lets the kernel overwrite input i
    writable: u64,
    /// bit i: input i was handed out to read, so it can't be taken
    read: Cell<u64>,
    /// bit i: input i was taken as an output's memory, so it can't be read
    taken: u64,
}

impl<'a> Inputs<'a> {
    pub fn len(&self) -> usize {
        self.arrays.len()
    }

    pub fn is_empty(&self) -> bool {
        self.arrays.is_empty()
    }

    /// Input `i`, whatever its elements are. Not one the kernel took as an output's
    /// memory (`Outputs::from_input`).
    #[inline(always)]
    pub fn get(&self, i: usize) -> Result<PtArrayRef<'a>, String> {
        let bit = Self::bit(i);
        if self.taken & bit != 0 {
            return Err(taken_input(i));
        }
        self.read.set(self.read.get() | bit);
        self.raw(i)
    }

    /// The bit of input `i` in `writable`, `read` and `taken` (none past 64 inputs:
    /// those are never writable).
    #[inline(always)]
    fn bit(i: usize) -> u64 {
        if i < 64 { 1 << i } else { 0 }
    }

    /// May the kernel take input `i` as an output's memory? If the call lets it
    /// overwrite the input, and it wasn't handed out to read.
    fn may_take(&self, i: usize) -> bool {
        let bit = Self::bit(i);
        self.writable & bit != 0 && (self.read.get() | self.taken) & bit == 0
    }

    /// Input `i`, without marking it read.
    #[inline(always)]
    fn raw(&self, i: usize) -> Result<PtArrayRef<'a>, String> {
        let Some(raw) = self.arrays.get(i) else {
            return Err(no_argument("input", i, self.arrays.len()));
        };
        // SAFETY: the type's invariant.
        match unsafe { PtArrayRef::from_raw(raw) } {
            Ok(array) => Ok(array),
            Err(e) => Err(argument_error("input", i, e)),
        }
    }

    /// Input `i`, an array of `T`.
    #[inline(always)]
    pub fn array<T: Element>(&self, i: usize) -> Result<Array<'a, T>, String> {
        match Array::new(self.get(i)?) {
            Ok(array) => Ok(array),
            Err(e) => Err(argument_error("input", i, e)),
        }
    }
}

// (Errors are rare, and what leads to them is on the way of every kernel call: they
// are made apart.)

#[cold]
#[inline(never)]
fn no_argument(what: &str, i: usize, n: usize) -> String {
    format!("no {what} {i}: the call has {n}")
}

#[cold]
#[inline(never)]
fn argument_error(what: &str, i: usize, e: String) -> String {
    format!("{what} {i}: {e}")
}

#[cold]
#[inline(never)]
fn taken_input(i: usize) -> String {
    format!("input {i}: the kernel took it as an output's memory, it can't read it")
}

fn output_error(o: usize, e: String) -> String {
    argument_error("output", o, e)
}

/// The outputs of a call. (Invariant: every one is an output as `Args::from_raw`
/// asks, until it is produced.)
pub struct Outputs<'a> {
    arrays: &'a mut [PtArray],
    /// the layout of each output
    layouts: &'a [Layout],
}

impl<'a> Outputs<'a> {
    pub fn len(&self) -> usize {
        self.arrays.len()
    }

    pub fn is_empty(&self) -> bool {
        self.arrays.is_empty()
    }

    /// Output `o`, to produce.
    #[inline(always)]
    pub fn slot(&mut self, o: usize) -> Result<OutSlot<'_>, String> {
        let n = self.arrays.len();
        let Some(raw) = self.arrays.get_mut(o) else {
            return Err(no_argument("output", o, n));
        };
        // SAFETY: the type's invariant.
        match unsafe { OutSlot::from_raw(raw) } {
            Ok(slot) => Ok(slot),
            Err(e) => Err(output_error(o, e)),
        }
    }

    /// All outputs, to produce, in order.
    pub fn into_slots(self) -> impl Iterator<Item = Result<OutSlot<'a>, String>> {
        self.arrays.iter_mut().enumerate().map(|(o, raw)| {
            // SAFETY: the type's invariant.
            unsafe { OutSlot::from_raw(raw) }.map_err(|e| output_error(o, e))
        })
    }

    /// Memory for output `o`, an array of `dtype` and `shape`: the provided memory
    /// (whose shape must match), or a new buffer in the output's layout.
    #[inline(always)]
    pub fn untyped(
        &mut self,
        ctx: &mut PtCtx,
        o: usize,
        mode: OutputMode,
        dtype: DType,
        shape: &[i64],
    ) -> Result<PtArrayMut<'_>, String> {
        let layout = self.layout(o)?;
        let slot = self.slot(o)?;
        produce(slot, o, ctx, mode, layout, dtype, shape)
    }

    /// Memory for output `o`, an array of `T` and `shape`.
    #[inline(always)]
    pub fn array<T: Element>(
        &mut self,
        ctx: &mut PtCtx,
        o: usize,
        mode: OutputMode,
        shape: &[i64],
    ) -> Result<ArrayMut<'_, T>, String> {
        Ok(ArrayMut {
            raw: self.untyped(ctx, o, mode, T::DTYPE, shape)?,
            _t: PhantomData,
        })
    }

    /// Output `o`, an array of `T` holding the values of input `i`, for kernels that
    /// compute in place of an input, as a solve does in place of its right-hand side:
    ///
    /// ```ignore
    /// let mut x = args.outputs.from_input::<T>(ctx, 0, self.mode, &mut args.inputs, 1)?;
    /// ```
    ///
    /// The input itself, put into the output's slot, if the call lets the kernel
    /// overwrite it (and it wasn't read), else the output's memory (provided or new)
    /// with a copy of the input.
    pub fn from_input<T: Element>(
        &mut self,
        ctx: &mut PtCtx,
        o: usize,
        mode: OutputMode,
        inputs: &mut Inputs<'a>,
        i: usize,
    ) -> Result<ArrayMut<'_, T>, String> {
        let source = Array::<T>::new(inputs.raw(i)?).map_err(|e| argument_error("input", i, e))?;
        if mode == OutputMode::Allocated && inputs.may_take(i) {
            inputs.taken |= Inputs::bit(i);
            let slot = self.slot(o)?;
            // SAFETY: input `i` is writable and wasn't handed out to read, and now
            // can't be (`taken`): its memory is ours to write during 'a, which the
            // view in the output's slot is (`Args::from_raw`).
            let array = unsafe { slot.take_input(&source.raw) }.map_err(|e| output_error(o, e))?;
            return ArrayMut::new(array).map_err(|e| output_error(o, e));
        }
        inputs.read.set(inputs.read.get() | Inputs::bit(i));
        let mut out = self.array::<T>(ctx, o, mode, source.shape())?;
        out.copy_from(&source)?;
        Ok(out)
    }

    /// The layout of output `o` (`Kernel::output_layouts`).
    #[inline(always)]
    fn layout(&self, o: usize) -> Result<&'a Layout, String> {
        self.layouts
            .get(o)
            .ok_or_else(|| no_argument("output layout", o, self.layouts.len()))
    }

    /// Outputs `indices` (distinct), to produce and hold together (`array` lends one
    /// at a time).
    pub fn slots<const N: usize>(
        &mut self,
        indices: [usize; N],
    ) -> Result<[Output<'_>; N], String> {
        let n = self.arrays.len();
        let layouts = self.layouts;
        let raws = self.arrays.get_disjoint_mut(indices).map_err(|_| {
            format!("outputs {indices:?} of a call with {n}: not distinct, or out of range")
        })?;
        let mut k = 0;
        let slots = raws.map(|raw| {
            let index = indices[k];
            k += 1;
            // SAFETY: the type's invariant.
            match unsafe { OutSlot::from_raw(raw) } {
                Ok(slot) => match layouts.get(index) {
                    Some(layout) => Ok(Output {
                        slot,
                        index,
                        layout,
                    }),
                    None => Err(no_argument("output layout", index, layouts.len())),
                },
                Err(e) => Err(output_error(index, e)),
            }
        });
        if let Some(Err(e)) = slots.iter().find(|slot| slot.is_err()) {
            return Err(e.clone());
        }
        Ok(slots.map(|slot| slot.unwrap_or_else(|_| unreachable!())))
    }
}

/// One output of a call, to produce (from `Outputs::slots`).
pub struct Output<'s> {
    slot: OutSlot<'s>,
    index: usize,
    layout: &'s Layout,
}

impl<'s> Output<'s> {
    /// Memory for the output, an array of `T` and `shape`.
    pub fn array<T: Element>(
        self,
        ctx: &mut PtCtx,
        mode: OutputMode,
        shape: &[i64],
    ) -> Result<ArrayMut<'s, T>, String> {
        Ok(ArrayMut {
            raw: produce(
                self.slot,
                self.index,
                ctx,
                mode,
                self.layout,
                T::DTYPE,
                shape,
            )?,
            _t: PhantomData,
        })
    }
}

/// Memory for output `o` from its slot: the provided memory (whose shape must match),
/// or a new buffer in `layout`.
#[inline(always)]
fn produce<'s>(
    slot: OutSlot<'s>,
    o: usize,
    ctx: &mut PtCtx,
    mode: OutputMode,
    layout: &Layout,
    dtype: DType,
    shape: &[i64],
) -> Result<PtArrayMut<'s>, String> {
    if slot.dtype() != dtype {
        return Err(output_error(
            o,
            format!(
                "it is an array of {}, the kernel writes one of {}",
                slot.dtype().numpy_name(),
                dtype.numpy_name()
            ),
        ));
    }
    match mode {
        OutputMode::Provided => match slot.provided() {
            Ok(array) if array.shape() == shape => Ok(array),
            Ok(array) => Err(output_error(
                o,
                format!("it has shape {:?}, expected {shape:?}", array.shape()),
            )),
            Err(e) => Err(output_error(o, e)),
        },
        OutputMode::Allocated => slot
            .alloc(ctx, shape, layout)
            .map_err(|e| output_error(o, e)),
        OutputMode::View => Err(output_error(
            o,
            "this kernel writes its outputs, it can't return a view".into(),
        )),
    }
}

// ------------------------------------------------------------------ typed arrays

/// An array of `T` to read. (Invariant: the dtype of `raw` is `T`'s.)
#[derive(Clone, Copy)]
pub struct Array<'a, T> {
    raw: PtArrayRef<'a>,
    _t: PhantomData<&'a T>,
}

/// An array of `T` to write. (Invariant: the dtype of `raw` is `T`'s.)
pub struct ArrayMut<'a, T> {
    raw: PtArrayMut<'a>,
    _t: PhantomData<&'a mut T>,
}

#[inline]
fn check_dtype<T: Element>(dtype: DType) -> Result<(), String> {
    if dtype != T::DTYPE {
        return Err(other_dtype(T::DTYPE, dtype));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn other_dtype(expected: DType, dtype: DType) -> String {
    format!(
        "an array of {} is expected, got one of {}",
        expected.numpy_name(),
        dtype.numpy_name()
    )
}

/// (rows, columns, row stride, column stride) of a vector or matrix, strides in
/// elements. A vector is a column, or a row if `as_row`; a scalar is 1 x 1.
/// (Inlined: `itemsize` is a constant where this is used, and dividing by it a shift.)
#[inline(always)]
fn matrix_parts(
    shape: &[i64],
    strides: &[i64],
    itemsize: usize,
    as_row: bool,
) -> (usize, usize, isize, isize) {
    let isz = itemsize as i64;
    match (shape.len(), as_row) {
        (2, _) => (
            shape[0] as usize,
            shape[1] as usize,
            (strides[0] / isz) as isize,
            (strides[1] / isz) as isize,
        ),
        (1, true) => (1, shape[0] as usize, 0, (strides[0] / isz) as isize),
        (1, false) => (shape[0] as usize, 1, (strides[0] / isz) as isize, 0),
        (0, _) => (1, 1, 0, 0),
        (n, _) => panic!("a vector or a matrix is expected, got an array with {n} axes"),
    }
}

impl<'a, T: Element> Array<'a, T> {
    /// `raw` as an array of `T`, if that is what it is.
    #[inline(always)]
    pub fn new(raw: PtArrayRef<'a>) -> Result<Array<'a, T>, String> {
        check_dtype::<T>(raw.dtype())?;
        Ok(Array {
            raw,
            _t: PhantomData,
        })
    }

    pub fn shape(&self) -> &'a [i64] {
        self.raw.shape()
    }

    pub fn ndim(&self) -> usize {
        self.raw.ndim()
    }

    /// The array, whatever its elements are.
    pub fn raw(&self) -> &PtArrayRef<'a> {
        &self.raw
    }

    /// A vector or matrix as a faer matrix. A vector is a column, or a row if `as_row`.
    #[inline]
    pub fn matrix(&self, as_row: bool) -> MatRef<'a, T> {
        let (rows, cols, row_stride, col_stride) =
            matrix_parts(self.raw.shape(), self.raw.strides(), size_of::<T>(), as_row);
        // SAFETY: valid, aligned memory of `T` for this shape and these strides, not
        // written while 'a lasts (the invariants of `PtArrayRef` and of this type).
        unsafe {
            MatRef::from_raw_parts(
                self.raw.as_ptr() as *const T,
                rows,
                cols,
                row_stride,
                col_stride,
            )
        }
    }

    /// The elements of a vector whose elements are adjacent in memory, else None.
    pub fn as_slice(&self) -> Option<&'a [T]> {
        match (self.raw.shape(), self.raw.strides()) {
            (&[n], &[stride]) if n <= 1 || stride == size_of::<T>() as i64 => {
                Some(if n == 0 {
                    &[]
                } else {
                    // SAFETY: n adjacent, aligned, valid `T`s, not written while 'a
                    // lasts (the invariants of `PtArrayRef` and of this type).
                    unsafe { std::slice::from_raw_parts(self.raw.as_ptr() as *const T, n as usize) }
                })
            }
            _ => None,
        }
    }
}

impl<'a, T: Element> ArrayMut<'a, T> {
    /// `raw` as an array of `T`, if that is what it is.
    pub fn new(raw: PtArrayMut<'a>) -> Result<ArrayMut<'a, T>, String> {
        check_dtype::<T>(raw.dtype())?;
        Ok(ArrayMut {
            raw,
            _t: PhantomData,
        })
    }

    pub fn shape(&self) -> &[i64] {
        self.raw.shape()
    }

    pub fn ndim(&self) -> usize {
        self.raw.shape().len()
    }

    pub fn copy_from(&mut self, source: &Array<T>) -> Result<(), String> {
        self.raw.copy_from(&source.raw)
    }

    /// A vector or matrix as a faer matrix. A vector is a column, or a row if `as_row`.
    #[inline]
    pub fn matrix_mut(&mut self, as_row: bool) -> MatMut<'_, T> {
        let (rows, cols, row_stride, col_stride) =
            matrix_parts(self.raw.shape(), self.raw.strides(), size_of::<T>(), as_row);
        // SAFETY: valid, aligned memory of `T` for this shape and these strides that
        // nothing else uses while `self` is borrowed (the invariants of `PtArrayMut`
        // and of this type).
        unsafe {
            MatMut::from_raw_parts_mut(
                self.raw.as_mut_ptr() as *mut T,
                rows,
                cols,
                row_stride,
                col_stride,
            )
        }
    }
}

// ------------------------------------------------------------------ lanes

/// The elements of an array along one axis, the other indices fixed.
pub struct Lane<'a, T> {
    first: *const T,
    len: usize,
    stride: isize,
    _t: PhantomData<&'a T>,
}

pub struct LaneMut<'a, T> {
    first: *mut T,
    len: usize,
    stride: isize,
    _t: PhantomData<&'a mut T>,
}

impl<T: Element> Lane<'_, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Replace the contents of `values` by the lane's elements.
    pub fn read_into(&self, values: &mut Vec<T>) {
        values.clear();
        // SAFETY: the lane's `len` elements, `stride` bytes apart, are valid `T`s.
        values.extend(
            (0..self.len as isize).map(|i| unsafe { *self.first.byte_offset(i * self.stride) }),
        );
    }
}

impl<T: Element> LaneMut<'_, T> {
    /// Set the lane's elements; `values` has one for each.
    pub fn write(&mut self, values: &[T]) {
        assert_eq!(
            values.len(),
            self.len,
            "a lane of {} elements can't take {}",
            self.len,
            values.len()
        );
        for (i, value) in values.iter().enumerate() {
            // SAFETY: the lane's `len` elements, `stride` bytes apart, are ours to write.
            unsafe { *self.first.byte_offset(i as isize * self.stride) = *value };
        }
    }
}

/// Call `f` with every lane of `source` along `axis` and the same lane of `target`,
/// an array of the same shape.
pub fn zip_lanes<T: Element>(
    source: &Array<T>,
    target: &mut ArrayMut<T>,
    axis: usize,
    mut f: impl FnMut(Lane<T>, LaneMut<T>),
) -> Result<(), String> {
    let shape = source.raw.shape();
    if shape != target.raw.shape() {
        return Err(format!(
            "arrays of shape {:?} and {:?} don't have the same lanes",
            shape,
            target.raw.shape()
        ));
    }
    if axis >= shape.len() {
        return Err(format!("axis {axis} of an array with {} axes", shape.len()));
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let (s, t) = (source.raw.strides(), target.raw.strides());
    let (source_data, target_data) = (source.raw.as_ptr(), target.raw.as_mut_ptr());
    let len = shape[axis] as usize;
    let mut index = vec![0i64; shape.len()];
    let (mut source_offset, mut target_offset) = (0isize, 0isize);
    loop {
        // SAFETY: the offsets are those of an index inside both arrays (kept below),
        // so the lanes are elements of the arrays; each target lane is handed out
        // once, and for the duration of `f` only.
        let (lane, lane_mut) = unsafe {
            (
                Lane {
                    first: source_data.offset(source_offset) as *const T,
                    len,
                    stride: s[axis] as isize,
                    _t: PhantomData,
                },
                LaneMut {
                    first: target_data.offset(target_offset) as *mut T,
                    len,
                    stride: t[axis] as isize,
                    _t: PhantomData,
                },
            )
        };
        f(lane, lane_mut);
        // the next index, leaving `axis` at 0
        let mut d = shape.len();
        loop {
            if d == 0 {
                return Ok(());
            }
            d -= 1;
            if d == axis {
                continue;
            }
            index[d] += 1;
            source_offset += s[d] as isize;
            target_offset += t[d] as isize;
            if index[d] < shape[d] {
                break;
            }
            source_offset -= (s[d] * shape[d]) as isize;
            target_offset -= (t[d] * shape[d]) as isize;
            index[d] = 0;
        }
    }
}

// ------------------------------------------------------------------ temporary memory

/// Temporary memory for `n` values of `T`, valid until the task ends.
pub fn scratch<T: Element>(ctx: &mut PtCtx, n: usize) -> &mut [MaybeUninit<T>] {
    ctx.scratch(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::OwnedBuf;

    /// Doubles a vector of f64.
    struct Double(OutputMode, Vec<Layout>);

    impl Kernel for Double {
        fn arity(&self) -> (usize, usize) {
            (1, 1)
        }

        fn output_layouts(&self) -> &[Layout] {
            &self.1
        }

        fn run(&self, ctx: &mut PtCtx, mut args: Args) -> KernelResult {
            let x = args.inputs.array::<f64>(0)?;
            let values = x.as_slice().ok_or("a contiguous vector is expected")?;
            let mut out = args.outputs.array::<f64>(ctx, 0, self.0, x.shape())?;
            let mut out = out.matrix_mut(false);
            for (i, value) in values.iter().enumerate() {
                out[(i, 0)] = 2.0 * value;
            }
            Ok(())
        }
    }

    /// Negates a vector of f64, in place of its input where the call lets it.
    struct Negate(Vec<Layout>);

    impl Kernel for Negate {
        fn arity(&self) -> (usize, usize) {
            (1, 1)
        }

        fn output_layouts(&self) -> &[Layout] {
            &self.0
        }

        fn run(&self, ctx: &mut PtCtx, mut args: Args) -> KernelResult {
            let mode = OutputMode::Allocated;
            let mut out = args
                .outputs
                .from_input::<f64>(ctx, 0, mode, &mut args.inputs, 0)?;
            let n = out.shape()[0] as usize;
            let mut out = out.matrix_mut(false);
            for i in 0..n {
                out[(i, 0)] = -out[(i, 0)];
            }
            Ok(())
        }
    }

    #[test]
    fn a_kernel_takes_an_input_the_call_lets_it_overwrite() {
        let kernel = Negate(vec![Layout::c(1)]);
        for writable in [1, 0] {
            let mut values = [1.0, 2.0, 3.0];
            let (mut shape, mut strides) = ([3i64], [8i64]);
            let (mut out_shape, mut out_strides) = ([0i64], [0i64]);
            let array = |data: *mut u8, shape: *mut i64, strides: *mut i64| PtArray {
                data,
                shape,
                strides,
                owner: std::ptr::null_mut(),
                ndim: 1,
                dtype: DType::Float64.code(),
                flags: 0,
            };
            let input = values.as_mut_ptr() as *mut u8;
            let mut args = [
                array(input, shape.as_mut_ptr(), strides.as_mut_ptr()),
                array(
                    std::ptr::null_mut(),
                    out_shape.as_mut_ptr(),
                    out_strides.as_mut_ptr(),
                ),
            ];
            let mut ctx = PtCtx::new();
            // SAFETY: a live context, a config of the kernel, an input of three f64
            // that is ours to write, and an output slot to fill.
            let code = unsafe {
                entry::<Negate>(
                    &mut ctx,
                    args.as_mut_ptr(),
                    1,
                    1,
                    &Config::new(&kernel, writable) as *const Config as *const u8,
                )
            };
            assert_eq!(code, 0);
            let out = args[1];
            if writable == 1 {
                // the input, as a view with its owner (none here)
                assert!(out.data == input && out.owner.is_null());
                assert_eq!(values, [-1.0, -2.0, -3.0]);
                continue;
            }
            assert_eq!(values, [1.0, 2.0, 3.0]);
            // SAFETY: the kernel allocated three f64s and handed over its reference.
            let (result, _buf) = unsafe {
                (
                    std::slice::from_raw_parts(out.data as *const f64, 3),
                    OwnedBuf::from_raw(out.owner),
                )
            };
            assert_eq!(result, [-1.0, -2.0, -3.0]);
        }
    }

    struct Call {
        values: [f64; 3],
        // (room for two axes, for the call that claims two)
        shapes: [[i64; 2]; 2],
        strides: [[i64; 2]; 2],
        result: [f64; 3],
        ctx: PtCtx,
    }

    impl Call {
        fn new() -> Call {
            Call {
                values: [1.0, 2.0, 3.0],
                shapes: [[3, 1], [3, 1]],
                strides: [[8, 8], [8, 8]],
                result: [0.0; 3],
                ctx: PtCtx::new(),
            }
        }

        /// Call `Double(mode)` with the input and one output, changed by `change`.
        fn run(
            &mut self,
            mode: OutputMode,
            n: (i32, i32),
            change: fn(&mut [PtArray; 2]),
        ) -> Result<PtArray, String> {
            let [in_shape, out_shape] = &mut self.shapes;
            let [in_strides, out_strides] = &mut self.strides;
            let array = |data: *mut f64, shape: &mut [i64; 2], strides: &mut [i64; 2]| PtArray {
                data: data as *mut u8,
                shape: shape.as_mut_ptr(),
                strides: strides.as_mut_ptr(),
                owner: std::ptr::null_mut(),
                ndim: 1,
                dtype: DType::Float64.code(),
                flags: 0,
            };
            let provided = match mode {
                OutputMode::Provided => self.result.as_mut_ptr(),
                _ => std::ptr::null_mut(),
            };
            let mut args = [
                array(self.values.as_mut_ptr(), in_shape, in_strides),
                array(provided, out_shape, out_strides),
            ];
            change(&mut args);
            let kernel = Double(mode, vec![Layout::c(1)]);
            // SAFETY: a live context, the kernel as its config, and a valid input and
            // output of f64 that don't overlap (`change` only makes changes that the
            // kernel's checks reject before it uses any memory).
            let code = unsafe {
                entry::<Double>(
                    &mut self.ctx,
                    args.as_mut_ptr(),
                    n.0,
                    n.1,
                    &Config::new(&kernel, 0) as *const Config as *const u8,
                )
            };
            match code {
                0 => Ok(args[1]),
                _ => Err(self.ctx.error.describe()),
            }
        }
    }

    #[test]
    fn a_kernel_writes_provided_and_allocated_outputs() {
        let mut call = Call::new();
        call.run(OutputMode::Provided, (1, 1), |_| ()).unwrap();
        assert_eq!(call.result, [2.0, 4.0, 6.0]);

        let out = call.run(OutputMode::Allocated, (1, 1), |_| ()).unwrap();
        // SAFETY: the kernel allocated three f64s and handed over its reference.
        let (values, buf) = unsafe {
            (
                std::slice::from_raw_parts(out.data as *const f64, 3),
                OwnedBuf::from_raw(out.owner),
            )
        };
        assert_eq!(values, [2.0, 4.0, 6.0]);
        assert!(buf.is_unique());
    }

    #[test]
    fn a_kernel_called_with_other_arguments_than_it_asks_for_fails() {
        let mut call = Call::new();
        let mut fails = |mode, n, change, message: &str| {
            let error = call.run(mode, n, change).err().unwrap();
            assert!(error.contains(message), "{error}");
        };
        let p = OutputMode::Provided;
        fails(p, (2, 0), |_| (), "takes 1 inputs and 1 outputs");
        fails(p, (-1, 1), |_| (), "-1 inputs");
        fails(
            p,
            (1, 1),
            |a| a[0].dtype = DType::Float32.code(),
            "input 0: an array of float64",
        );
        fails(
            p,
            (1, 1),
            |a| a[0].dtype = 77,
            "input 0: unknown dtype code 77",
        );
        fails(
            p,
            (1, 1),
            |a| a[1].dtype = DType::Int64.code(),
            "output 0: it is an array of int64",
        );
        fails(
            p,
            (1, 1),
            |a| a[1].ndim = 2,
            "output 0: it has shape [3, 1]",
        );
        fails(
            p,
            (1, 1),
            |a| a[1].data = std::ptr::null_mut(),
            "provides no memory",
        );
        fails(
            OutputMode::Allocated,
            (1, 1),
            |a| a[1].data = a[0].data,
            "provides memory",
        );
        fails(OutputMode::View, (1, 1), |_| (), "can't return a view");
        assert_eq!(call.result, [0.0; 3]);
    }

    /// Writes 1.0 and 2.0 into the outputs at its two indices, holding both.
    /// Produces outputs `self.0` together: the first one an allocated vector of f64,
    /// the second a provided vector of int32.
    struct Pair([usize; 2], Vec<Layout>);

    fn pair(indices: [usize; 2]) -> Pair {
        Pair(indices, vec![Layout::c(1); 2])
    }

    impl Kernel for Pair {
        fn arity(&self) -> (usize, usize) {
            (0, 2)
        }

        fn output_layouts(&self) -> &[Layout] {
            &self.1
        }

        fn run(&self, ctx: &mut PtCtx, mut args: Args) -> KernelResult {
            let [first, second] = args.outputs.slots(self.0)?;
            let mut first = first.array::<f64>(ctx, OutputMode::Allocated, &[1])?;
            let mut second = second.array::<i32>(ctx, OutputMode::Provided, &[2])?;
            first.matrix_mut(false)[(0, 0)] = 1.0;
            let mut second = second.matrix_mut(false);
            (second[(0, 0)], second[(1, 0)]) = (2, 2);
            Ok(())
        }
    }

    #[test]
    fn outputs_are_held_together_in_any_order() {
        use crate::testing::{Out, call};

        let outputs = vec![Out::provided::<i32>(&[2]), Out::allocated::<f64>(1)];
        let r = call(&pair([1, 0]), &[], outputs.clone()).unwrap();
        assert_eq!(
            (r[0].values::<i32>(), r[1].values::<f64>()),
            (vec![2, 2], vec![1.0])
        );
        for indices in [[0, 0], [1, 2]] {
            let error = call(&pair(indices), &[], outputs.clone()).unwrap_err();
            assert!(error.contains("not distinct, or out of range"), "{error}");
        }
        // a slot asked for with another dtype than it has
        let error = call(&pair([0, 1]), &[], outputs).unwrap_err();
        assert!(
            error.contains("output 0: it is an array of int32"),
            "{error}"
        );
    }
}
