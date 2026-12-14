(libdoc_link_llvm)=
# The LLVM backend

:::{warning}
The LLVM backend is **experimental**. It may compute wrong results, crash, or change
incompatibly without notice, and it is not ready for real work. PyTensor warns the
first time a function is compiled with it.
:::

(libdoc_link_llvm_getting_started)=
## Getting started

LLVM is an opt-in CPU backend. It uses a separate package, `pytensor-llvm`, which
provides the `pytensor_llvm` Python extension. Install it in the same environment as
PyTensor to use `mode="LLVM"`. Use a Python version supported by your PyTensor checkout.

### Set up an environment with pixi

The simplest setup uses [pixi](https://pixi.sh) with conda-forge, which provides the
LLVM 23.1 development files, a Rust toolchain, and native compilers, so nothing has to
be installed system-wide. From the repository root, create a `pixi.toml` for your
platform, add the build and test dependencies, and then add PyTensor and `pytensor-llvm`
as editable packages:

```bash
pixi init --format pixi
pixi add "python>=3.12,<3.15" pip compilers "rust>=1.85" "maturin>=1.5" \
    "llvmdev=23.1" libllvm23 zlib zstd libffi libxml2-devel ncurses \
    numba pytest pytest-mock pytest-benchmark
pixi add --pypi pytensor --path . --editable
pixi add --pypi pytensor-llvm --path rust/pytensor-llvm --editable
```

On Windows, leave out `ncurses`. The last command builds `pytensor-llvm` against the
conda-forge LLVM. Prefix commands with `pixi run`, or enter the environment with
`pixi shell`.

```bash
pixi run python -c "import pytensor_llvm"
```

### Without pixi

CI builds `llvm-wheel-*` artifacts for Linux x86-64, Linux AArch64, macOS arm64, and
Windows x86-64 in the
[LLVM backend CI workflow](https://github.com/pymc-devs/pytensor/actions/workflows/llvm.yml).
Download the one for your platform from a run that matches your PyTensor checkout and
install it next to PyTensor:

```bash
python -m pip install -e ".[numba]" /path/to/pytensor_llvm.whl
```

To build from source with your own toolchain, you need a stable Rust toolchain, a native
compiler and linker, and LLVM 23.1 development files at the patch version pinned in
`rust/pytensor-llvm/llvm-version.txt`. Point `LLVM_SYS_231_PREFIX` at the LLVM prefix
containing `bin/llvm-config` and install with pip, which builds through Maturin.
On Windows, do this in a Visual Studio Developer PowerShell. The CI script
`rust/pytensor-llvm/ci/build-llvm.sh` can build the pinned LLVM from source.

```bash
export LLVM_SYS_231_PREFIX=/path/to/llvm
python -m pip install -e ".[numba]" ./rust/pytensor-llvm
```

### Compile a function

```python
import numpy as np
import pytensor
import pytensor.tensor as pt

x = pt.dvector("x")
f = pytensor.function([x], 2 * x + 1, mode="LLVM")
np.testing.assert_array_equal(f(np.array([1.0, 2.0])), [3.0, 5.0])
```

The backend supports dense booleans, integers, `float32`, and `float64`. Compile graphs
that use `float16`, complex dtypes, sparse tensors, or typed lists with another mode.
LLVM can call existing Numba implementations for some ops that lack a native lowering.
When testing a new LLVM emitter, disable that fallback with
`get_mode("LLVM").clone(link_kwargs={"numba_fallback": False})`.

LLVM keeps random state on the compiled program. To seed its draws, call
`f.maker.linker.program.seed(123)` on the function that draws them.

### Run the backend tests

From the repository root:

```bash
pixi run python -m pytest tests/link/llvm
```

Without pixi, install `pytest`, `pytest-mock`, and `pytest-benchmark` and run
`python -m pytest tests/link/llvm` in the environment that has the extension.

## Backend design

The graph stays in PyTensor. Code is generated from Python: a dispatch function per Op
emits LLVM IR through a small wrapper around LLVM (`pytensor_llvm.ir`), using the real
node — its types, constants, `view_map`/`destroy_map`, `infer_shape`. Rust provides the
wrapper, the compiler (optimization, machine code, JIT), the runtime
(memory, buffers, the C API) and Rust kernels for the hard ops. A compiled graph is one
generated function, which calls the code of its parts.

{doc}`/extending/creating_an_llvm_op` shows how to implement an op.

How much is compiled together is decided in the graph: the program compiles each of its
nodes in a module of its own, an `OpFromGraph` all of its nodes in one (a unit), and the `llvm_units` rewrite splits the
graph into units.

## Glossary

*Compile time*

* **graph, node, variable**: PyTensor's.
* **planner** (`planning/planner.py`): decides how every node of a graph runs. It names
  values by **value ids** (`ValueId`), and turns each node into a **step** (`Step`: the
  node and the signature that follows from the layouts the code running it gives its
  outputs, `registry.node_layouts`). The result is a **planned graph**
  (`PlannedGraph`, in `planning/plan.py`). An OpFromGraph runs its inner graph, planned
  the same way (a **unit**: an OpFromGraph whose nodes are compiled in one module).
  Every step of the program is compiled in a module of its own (`Step.own_module`).
* **emitter**: the code generation of one op (`llvm_emit`), working with a `Codegen`
  (the builder and the parameters of the kernel being generated). A node no emitter
  supports runs the **fallback emitter** (`dispatch/fallback.py`; codegen/call.py calls the kernel), whose code calls its
  Rust or numba kernel.
* **node function**: the LLVM function generated for one node, inlined into kernels.
* **kernel wrapper**: the function with the kernel ABI generated around a node or unit
  function (its symbol is `kernel`).
* **passing** (`Passing`): how a tensor output is passed (section 3): into a caller
  buffer, or through a callee slot (new memory, or a view of an input it may alias);
  scalar outputs go through a pointer, values without data aren't passed.
* **stages** (section 8): decide how each node runs, generate the program's function,
  compile and link.

*Run time*

* **program**: a compiled graph: one generated function, which runs its steps as a
  graph (like a unit's inner graph) and calls a **kernel** per step.
* **kernel**: anything with the kernel ABI (section 6): a **generated kernel** (LLVM: a
  node, a unit, a program's function), a **Rust kernel**, or a **numba kernel**.
  Each has a **config**: its read-only data, made when planning (a Rust kernel: the
  kernel itself; a numba kernel: its cfunc). Generated kernels have none: what they
  link to is in their module.
* **link table**: the pointers a generated module's code loads that aren't part of
  the IR: the address and cfunc of the numba kernels it calls, and the configs of
  the Rust kernels it calls (section 2a).
* **session**: everything one caller (e.g. one sampler chain) needs to run a program:
  its context (C: `PtSession`).
* **function** (`function/`, Python `pytensor_llvm.runtime.Function`, C
  `PtFunction`): a program's function with the types of its arguments, where calls from
  Python and C come in, together with the objects that keep its machine code alive.
* **context** (`PtCtx`): a session's errors, scratch memory and random state; everything
  a call runs uses it.
* **runtime** (`runtime/`): the process-wide part: the runtime functions (`ctx->rt`,
  `ptl_rt_*`), the JIT, the thread pool.

*Memory*

* **buffer**: one piece of memory of a planned graph, with one lifetime: created by a
  step, it holds the value it is created for and the values that may be views of it,
  and is free after the last step that reads any of them (`planning/memory.py`).
* **frames**: where the buffers of a fixed size of a unit (or a program) live: a
  stack frame for small ones, on the stack if it fits, and a scratch frame for the
  others. Buffers that are never needed at the same time share space in them
  (`planning/memory.py`).
* **temporary**: memory a kernel needs only while it runs (section 4): stack memory if
  it is small and of static size, else scratch.
* **scratch**: temporary memory from the context, freed piece by piece by generated
  code; the mark of the program's call releases what an error left behind.
* **buffer**: refcounted memory (`PtBuffer`): what outputs handed to the caller are in.
* **output slot**: the struct a returned output comes back through.
* **owner and flags**: who frees what is in a slot or a kernel ABI array (section 3):
  nothing for a view, else a buffer reference (`PT_OWNED`) or a scratch piece
  (`PT_SCRATCH`).

*Scan*

* **iteration**: one run of the **loop body** (Scan's inner graph). PyTensor's own
  names (`n_steps`, sit-sot states, ...) keep their meaning.

## 1. Values: one LLVM representation per PyTensor type

A representation carries only what the type doesn't fix; static information becomes
constants in the code. `repr_of` (`types.py`) gives the representation of a type,
`ir_type` (`codegen/types.py`) its LLVM type.

| PyTensor type | LLVM representation |
|---|---|
| `ScalarType(dtype)` | the scalar by value: `double`, `float`, `i64`, `i32`, `i16`, `i8`; `i1` for bool |
| `TensorType`, ndim 0 | `ptr` (address of the element) |
| `TensorType`, ndim ≥ 1 | `{ ptr data, [d x i64] lengths, [s x i64] strides }` |
| `NoneTypeT` | no argument |

* `d` is the number of axes whose length isn't static, in axis order.
* Strides are in bytes. `s` is the number of axes whose stride the value's layout
  (section 1a) doesn't fix; the others are computed in the called function.
* In memory, bool is a byte (`i8`); by value it is `i1`.
* Other types (slices, random generators, ...) have no representation yet; nodes using
  them can't be generated (`supported_types`, the default of `llvm_supports`).

## 1a. Layouts

A `Layout` (layout.py) is what is known before running about a value's strides. Each
axis is `PACKED`, a static number of bytes, or `DYNAMIC`, and an axis order says how
axes nest in memory. Packed axes are the innermost block of that order: a packed axis's
stride is the itemsize times the lengths of the axes inside it. Axes of static length 1
don't matter and are always packed. C-contiguous is "all packed, identity order";
`x.T` of a C array is `[P0, P1]`, `x[:, :k]` is `[?, P0]`, `s[:, ::2]` of a static
`(4, 5, 6)` array is `[240, 96, P0]`.

Layouts are claims the code relies on (packed strides aren't passed, they're computed),
so they come only from how a value is produced:

* new memory has the layout the op's `llvm_layout` declares (default C-contiguous;
  Elemwise follows its inputs); for an op with a Rust kernel that is the layout the
  kernel chose (the faer kernels: column-major; Sort: its input's order where known;
  Dot: what its generated code writes, `dot_layout`),
  Scan allocates C-contiguous, graph outputs the caller provides are C-contiguous,
  constants are stored in their own memory order (packed, else C);
* a view's layout follows from its input's, as the op's `llvm_layout` declares it
  (DimShuffle, Subtensor, Split, Reshape, SpecifyShape, ...; the rules in
  layout.py); a view nothing is declared for is DYNAMIC;
* an output that may overwrite an input (section 3) has that input's layout, where new
  memory can have it too (packed, or implied by C-contiguous), else DYNAMIC: whether it
  does overwrite it is decided when planning;
* an OpFromGraph's outputs have the layouts its inner graph gives them; a compiled
  unit's only where new memory can have them too (the unit copies an output that isn't
  one of its inputs' memory into it), else DYNAMIC;
* graph inputs are DYNAMIC. With `input_layout="c"` they are C-contiguous: Python calls
  copy other arrays, the C API rejects them.

These layouts follow from what runs each node, and nothing decides them before: the
planner records each value's layout as it decides how the node making it runs, in the
order of the graph (`Planner.program`, `Planner.graph`; values inside inlined
OpFromGraphs alike). A compiled unit's outputs get theirs from its inner graph, planned
for the unit's input layouts, the same plan its code is then generated from; a unit
returns an output that lies in an input's memory as a view (its declared layout is
one the view's implies). The
planner specializes every generated kernel for its inputs' layouts, and compiled units do
the same for the values inside them. A Scan's loop body gets the layouts of what the loop
passes it (rows of the sequences and of its buffers, the non-sequences).
`program.dump()` shows the layouts a step's kernel is specialized for, e.g.
`Sum{axis=0} {[P0, P1]}`.

**In generated code.** An `Array` carries its `Layout` (unpacked from the signature,
kept through views, also inside compiled units where views are read back from their
slots). The shared loop builder uses it:

* loops follow memory order: the order most operands share (`loop_order`);
* a flat loop when every operand is packed in that order;
* the layouts decide this at compile time; only operands whose layout leaves it open are
  checked at run time, and then there is one extra variant (flat or nest), not one per
  combination: an elementwise op with six C inputs and one unknown has one check.

Elemwise, CAReduce, FusedElemwise and advanced indexing are all the same loop
(`dispatch/fused.py`, `emit_loop`): an Elemwise without indices, a CAReduce an identity
Elemwise whose output is reduced, a gather an identity Elemwise reading through index
arrays, a scatter one writing through them. A reduction loops in its input's memory
order (accumulators don't vote on it) and accumulates the innermost memory axis in a
register (summing `x.T` over axis 0 reads rows contiguously), with a version of that
loop for unit strides when they are only known at run time; a full reduction of an
array contiguous in any order is one flat loop. The loop runs in parallel over the
axes no output reduces, unless an output is written through indices. The Rust kernels
don't follow the layout yet.

Code adapts to the layout, not the other way around: nothing copies an array to give
it a better layout (a strided pass is usually cheaper than a copy and a contiguous
pass; where a copy pays, e.g. data reused many times, the kernel decides at run time
with the real sizes).

`check_layouts=True` (or `PYTENSOR_LLVM_CHECK_LAYOUTS=1`) makes every generated kernel
verify the layouts it was specialized for, to test the inference.

## 2. Generated functions

The LLVM function of a node (or of a compiled unit) has one argument per input and
output:

```text
define internal i32 @f(ptr %ctx, <inputs>, <outputs>)
```

* `ctx`: the context (section 5a): runtime functions, errors, scratch memory, the
  random state.
* Inputs: by value, in their representation.
* Outputs: as their passing says (see 3).
* Returns 0 on success, nonzero on failure with the message set on `ctx`.

Generated functions call each other with this signature. The output slots are allocas
in the caller and disappear after inlining.

### 2a. Calls between kernels

Every kernel has the kernel ABI (section 6), and generated code calls Rust kernels,
numba kernels and code compiled on its own the same way
(`codegen/call.py`): it
packs `PtArray`s (with the number of axes and the dtype of each), calls the kernel, and copies what it wrote for allocated and view
outputs (owner and flags included) into the node's output slots. Every node has an emitter, its
op's or the fallback emitter, and a node function like any other
(`node.node_function`), whose body the emitter writes: a kernel call for the fallback,
so units and generated loops can contain every kind of node. The called kernel's
scratch is released after the call; an error returns its code (the kernel set the
message); the results it hands back stay (section 4).

What a module's code links to is named, not addressed, wherever it can be, so that a
module needs nothing from the process that generated it:

* A **Rust kernel** is called by its symbol in the runtime
  (`ptl_kernel_<kernel>_<dtype>`). Its config is an entry of the module's **link
  table** (`LinkTable`), a global of the module, which the module's setup function
  loads from the kernel's saved bytes (`ptl_load_<kernel>_<dtype>`) when it is linked;
  its release function frees it before the code goes.
* **Code of another module** (a step's own module) is called by its symbol
  (`Module.symbol`, `Module.external`).
* **Array constants** are constants of the module (`Builder.const_bytes`, packed in
  their memory order; equal ones share one).
* A **numba kernel** only exists in this process: its address and cfunc are entries of
  the link table that Python writes once the module is linked (exported globals,
  looked up by name).
* The **profile counters** are a global of the program module (`PROFILE`), which
  Python reads at its address.

Everything generated into one module (`codegen/kernel_module.py`: `KernelModule`, with
the options and the link table its code shares) becomes one kernel. The modules of a
program are compiled and linked together as one package (`link`): their symbols
resolve within it, each module is set up (`setup`), and Python writes its entries;
nothing is patched later.

Every node is planned and generated the same way, wherever it is: its op's emitter runs
it if it supports the node (decided by `can_generate`, nothing is generated to find
out), else the fallback emitter, which calls its Rust kernel, else its numba
implementation, through the kernel ABI. A `FinalizedOpFromGraph` (a FusedElemwise, a
Blockwise with its core shapes) has the fallback as its emitter where it has none of its
own: its graph is how it is implemented, not code to run. Dot and BatchedDot are generated
(`dispatch/dot.py`): the generated code calls faer for products large enough for it,
deciding when the code is generated where the lengths are static, else at run time. An
OpFromGraph runs its inner graph, planned for it (dispatch/ofg.py), and is never inlined: a
rewrite does that where it is wanted. A unit (and a program) releases what the nodes it
runs return for values inside it after their last reader (section 4).

### Aliasing

Which memory may overlap is the op's statement, not the implementation's:

* `view_map[o]` lists the inputs output `o` *may* be a view of (one, or several:
  `{0: [0, 1]}`). An output with no entry is new memory, distinct from everything the
  kernel is given.
* `destroy_map[o]` lists the inputs the op invalidates. By itself it says nothing about
  the output; an implementation is free to ignore it and write new memory.

So the memory a kernel writes never overlaps what it reads, with one exception it is
told about: an output that overwrites an input (section 3). The frames never place an
output over a value live during the step that writes it, temporaries are distinct
memory (stack slots, or scratch, whose pointers are declared `noalias`), and the C API
requires (and checks) that provided outputs don't overlap the inputs or each other.
Memory reached through a view is only written by a step that overwrites it.

Node functions tell LLVM exactly that: `Builder.alias_domain(name)` starts a scope
domain and a TBAA root for the function, and `Builder.mark_array(ptr, scope, noalias)`
marks the data pointer of each input (`i<pos>`) and of each written output (`o<j>`).
A written output doesn't alias the inputs or the other outputs, and neither does an
input the node may overwrite (`writable`: one its op destroys); inputs that are only read may overlap each
other freely. Pointers derived from a
marked one (GEPs, captures into parallel bodies) inherit the marks; loads and stores
through them get `!alias.scope`, `!noalias` and a `!tbaa` tag of the accessed type.
Accesses through anything else (slots, shapes, pointers through phis or selects) get
none, which is always safe.

Domains and TBAA roots are per node function, so claims never cross nodes: after
inlining into a unit, memory may be reused for values of other dtypes (tags of different
roots may alias). This lets LLVM hoist loads of index arrays out of loops that store
into outputs (gathers, scatters, fused indexed reads), and drop run-time overlap checks
before vectorized loops.

## 3. Outputs

What the backend needs to know about an output mostly comes from the op itself: its
`view_map` (the inputs the output may be a view of) and its `destroy_map` (the input it
may overwrite). The only addition is its layout, declared by a dispatch per op:
`llvm_layout(op, node, input_layouts, ctx) -> [Layout | None]` (`registry.py`; `ctx`
has `plan_graph`, with which the OpFromGraph emitter plans its graph to know them, and
the options). `node_outputs` (`planning/signature.py`) combines them, in one place:

* the layout is the declared one: every tensor output has one (the base dispatch
  gives the default, C for new memory, DYNAMIC for a view). New memory is packed: in
  the declared layout, or in a packed one that implies it (`Layout.allocation`), for an
  output that may be a view or overwrite an input but is a copy. An output that may
  overwrite an input declares that input's layout where a copy can have it too
  (`overwritten_layout`), so it is the same whether the input is overwritten or not;
* the output may alias the inputs its `view_map` lists, and the input its op destroys
  for it (`writable`), where that input's layout implies the output's.

A Rust kernel is made for the layouts of its inputs and chooses the layouts of its
outputs then, in Rust, next to the kernel (`Kernel::output_layouts`); the fallback
emitter's `llvm_layout` says what it chose (`kernels/rust.py`). A numba kernel's outputs
are C-contiguous: it writes one of a static shape into the memory it is given, and
allocates one of a shape only known when it runs into the output's slot.

How an output is passed (`Passing`) follows:

| output | passing |
|---|---|
| may alias an input | callee slot, may alias those inputs |
| new memory, shape known at run time only | callee slot, aliases nothing |
| new memory, static shape | caller buffer |
| a ScalarType | (by pointer) |
| no data (a random generator) | (no argument) |

Layouts are binding:

* caller buffer: whoever provides the memory provides it in the declared layout. Frame
  memory can have any packed order. A unit's (or program's) provided output has its
  own layout (C-contiguous for a graph output); one declared otherwise is written to a
  temporary and copied. A graph output handed over in a buffer is handed over in
  any layout;
* callee slot: `allocate` gives memory in the declared layout; a view gets the
  declared layout. It is an error while generating if the view's own layout
  contradicts it, and `check_layouts` (off by default) verifies at run time that a
  view's strides match it.

| passing | argument | the caller | the called function |
|---|---|---|---|
| caller buffer | the representation, like an input | owns the memory, chooses lengths and strides | writes the elements |
| callee slot | `ptr` to an output slot | presets the slot's flags: the kind of memory it wants | allocates with `rt_alloc_result` and fills the slot, or fills data, lengths and strides of a view of an input it may alias and sets no out-bit |
| (scalar) | `ptr` to the value | | stores the value |
| (no data) | none | | (a value without data: a random generator) |

An output slot is `{ ptr data, ptr owner, i32 flags, [ndim x i64] lengths, [ndim x
i64] strides }` (all lengths: the caller needs them). Representations don't carry
owners.

**Owner and flags.** A slot's `owner` and `flags` say what its reader frees when done,
as the same fields of a kernel ABI array do (section 6, design note
`pytensor/link/llvm/notes/2026-12-02-ownership-and-release.md`). The flags have one bit
the caller sets and two the producer sets:

* `PT_WANT_SCRATCH` (in): the caller asks for scratch memory for a value that can't reach
  a graph output (`Slot.want_scratch`); otherwise new memory is a buffer;
* `PT_OWNED` (out): the reader holds one reference to `owner`;
* `PT_SCRATCH` (out): `data` is the start of a piece of scratch the reader frees.

A view sets no out-bit: there is nothing to free. One runtime function frees any
output, `rt_release(ctx, data, owner, flags)` (`Slot.release`). The producer allocates
with `rt_alloc_result(ctx, bytes, align, &flags, &owner)`, which reads `PT_WANT_SCRATCH`
and sets the out-bit of what it allocated; a destination's `allocate`, Rust kernels
(`OutSlot::alloc`) and numba kernels (`allocated_output`) all do. Where the call is
inlined the request is a constant LLVM folds; a step compiled in its own module needs
no compile-time knowledge of it. Outputs handed to the caller of the program are always
buffers.

In the kernel ABI, `owner` keeps its C meaning: the buffer the data is in, which keeps
it alive; whether the caller holds a reference to it is the `PT_OWNED` bit. For an output
in a slot that may alias exactly one input, the wrapper sets a view's owner to that
input's, borrowed. One that may alias
several comes back without an owner: the program keeps all the candidates alive as long
as the output, and copies it if it leaves. Inside an inner graph (`emit_call`), a value
a node returns that may be a view of one input of the graph carries that input
(`Array.base`) and whether it really is a view (`Array.base_if`: the slot's flags have
no out-bit); an output of the graph is handed on as a view only then, else copied.

**What emitters do** (`codegen/interface.py`). An emitter gets an `Array` per tensor
input, read-only unless its op destroys it (`writable`), and per
output a `TensorOutput`: `allocate(shape)`, `set_view(array)` (for an output the
`view_map` lists), and for one the `destroy_map` lists `may_overwrite(x)` (decided by
the signature, known while generating) and `overwrite(x)`. A ScalarType output gets a
`ScalarOutput` (`set(value)`). Ops that run an inner graph (Scan, Blockwise, compiled
units) hand their handles on to it. A Scan builds its outputs up over a loop with a
few more methods of their destinations (`output.destination`): `allocate_once(shape)`
(the first iteration that gets there allocates, the others get the same memory),
`current()` (the memory as it is at that point), `reallocate(shape)` (new memory if
the shape changed; the old memory stays readable until the scope ends) and
`truncate(length)` (shorten the first axis). A
result that goes somewhere of the op's own (a row of a Scan's buffer) gets a subclass
of `OutputDestination` (`codegen/destination.py`), and one the op keeps for itself (a
while-loop's condition) a `Captured`. Index loops are `cg.for_range(n, body,
parallel_cost=...)`, which also keeps the code inside serial when the loop is parallel.

Mistakes that are cheap to see are errors when the code is generated (storing into an
input that isn't writable, a view whose layout contradicts the declared one, a view of
an output the `view_map` doesn't list, an output never produced). Beyond that implementations are trusted:
an emitter that writes to an input through a raw pointer is a bug nothing catches.

**In place.** A node may overwrite the inputs its op destroys (`destroy_map`). The
DestroyHandler validated that when the graph was built (nothing reads them after the
node, in the graph's order, and they aren't the caller's arrays), so the planner doesn't
check it again; the order of the nodes is the graph's own. A graph that destroys inputs
without saying so is wrong: an OpFromGraph that overwrites an input declares it in its
`destroy_map` (the units rewrite declares what its nodes overwrite, by the output
holding the memory).

The emitter asks `may_overwrite` and then writes over them: Elemwise (every
element is read before it is written), IncSubtensor, AdvancedIncSubtensor and Scan (its
state buffers) do; an emitter that calls `allocate` instead produces new memory, which
is always correct. A Rust kernel writes an output into the input it overwrites where the
signature lets it (it is made with that output in a slot). A numba kernel does what
PyTensor's numba implementation does, which overwrites destroyed inputs; where it may
not, the fallback passes it copies (of the inputs that aren't writable).

An output that may be the input's memory is a returned output that may alias it, as a
view: its buffer stays alive until the last reader of either (`planning/memory.py`).

**Layout.** Nothing is contiguous unless the signature says so (section 1a). Every
output's layout is part of the signature, as declared (above); a provided output can
be declared with any strides (e.g. to write into a slice of a larger array), but the
default is C-contiguous. Code reading an array checks contiguity at run time only where
its layout doesn't settle it.

## 4. Temporary memory

A kernel has no memory of its own besides its outputs. What it needs while it runs is a
temporary (`Codegen.temp_memory`, `Codegen.temporary` for an array):

* **Stack memory**, for a static size of at most 1 KiB (`STACK_TEMPORARY_BYTES`; at most
  16 KiB per generated function): an `alloca` in the entry block, 64-byte aligned. LLVM
  sees all of it and often keeps it in registers or removes it. Node functions are
  always inlined, so these are slots of the kernel's own stack frame. Inside a
  parallel region the memory is the chunk's own.
* **Scratch memory** of the context, for everything else:
  * `ptl_rt_scratch(ctx, bytes) -> ptr`: 64-byte aligned, or null with the error set.
    Declared like `malloc`: a `noalias` result, `allockind("alloc,uninitialized")`,
    `allocsize(1)`, and touching no memory LLVM sees (`memory(inaccessiblemem:
    readwrite)`).
  * `ptl_rt_scratch_free(ctx, p)`: gives `p` back (anything that isn't a live piece of
    scratch, null included, is ignored). It may touch `p`'s memory (`memory(argmem:
    readwrite, inaccessiblemem: readwrite)`), so nothing using `p` moves past it.
  * `ptl_rt_alloc_result(ctx, bytes, align, &flags, &owner) -> ptr` and
    `ptl_rt_release(ctx, data, owner, flags)`: memory for a result in a slot, and
    freeing it (section 3): scratch if the slot's flags ask for it, else a buffer.
  * `ptl_rt_scratch_mark(ctx) -> mark`, `ptl_rt_scratch_release(ctx, mark)`: release
    everything taken since the mark but the results handed back (`rt_alloc_result`).
    Generated code marks around every call of a Rust or numba kernel (their work
    space), and the function around a call of the program, so nested calls never
    release their caller's scratch and what an error left behind is freed. Generated
    functions take no mark of their own: what they take they free, what they return is
    their caller's.

  Scratch is an arena of the context that keeps its largest size: after the first call
  a request is a bump of a pointer. Pieces may be freed in any order; the arena moves
  back once the pieces on top are all free, never below an outstanding mark.

Generated code frees every piece it takes, so LLVM sees where each one ends (a release
would free memory behind its back: it can't tell which pieces a mark covers). A
`Codegen.scratch_scope` frees what was taken inside it at its end: one around every
function body, every Blockwise and Scan iteration, and every branch that takes scratch.
Scratch of a static size is taken in the entry block of the function being generated
(of a parallel body: per chunk), like stack memory, and freed when the function ends:
a loop asking for it in every iteration gets the same memory, with no calls in the
loop. Other scratch is held only until its scope ends. On errors, nothing is freed: the
mark of the program's call releases it.

Node functions are inlined where they are called, entry block included, so their own
static scratch (above the stack limit) is taken per call: inside a Blockwise or Scan
loop, per iteration. The values passed between the nodes of a loop body are the loop
function's own temporaries, taken once.

A result a node returns in a slot outlives the node: it is never stack memory, and
what it is decides the graph around it (section 3). Every graph, the program and each
unit alike, places its values by one rule:

| value | memory | freed |
|---|---|---|
| a graph input or constant | not the graph's | never by the graph |
| static size, can't reach a graph output | the graph's frame (below) | with the frame |
| dynamic size, can't reach a graph output | scratch (a slot marked temporary) | after its last reader |
| can reach a graph output | where the caller says: given memory, or a slot it reads | by the caller |
| a view | none of its own | its base's memory covers it |

Where the values passed between the steps of a graph (a program, a unit, a loop body)
live is part of its plan (`PlannedGraph.memory`, `planning/memory.py`). Each value is
in a buffer: memory with one lifetime, which also holds the values that may be views
of it, and is free after the last step that reads any of them. The provided outputs
of a fixed size that aren't graph outputs are the graph's temporaries. They are placed
in two frames, where buffers that are never needed at the same time share space: the
stack frame holds those of up to `STACK_TEMPORARY_BYTES` and goes on the stack if the
function's stack budget allows, where LLVM may keep them in registers
(`Codegen.frame`); the scratch frame is always scratch memory, taken at entry and freed
once. What the steps return in slots is released (`rt_release`) right after the last
step that may read it; what a graph output may be in, when the function returns.

A graph of static shapes whose values are all in frames, given memory or views that
can't be copies has no slots: no allocation and no release, only freeing a
scratch frame if it is too large for the stack. Today an output that may be a view
(`view_map`) or that is written in place (`destroy_map`) is still passed in a slot,
since PyTensor can't say "always a view".

**Checking it** (`check_memory`, or `PYTENSOR_LLVM_CHECK_MEMORY=1`; on in the LLVM
tests): after every successful call, the function checks that no scratch piece taken
since its mark is left and that the buffer references the call took (the context counts
`alloc`, `incref` and `decref`) are those of the outputs it hands over; a leak is an
error. After a failed call leftovers are expected, and the mark frees the scratch.

`program.dump()` shows all of this. In the values table, a temporary's memory is
`stack +offset` or `scratch +offset`. The frames table lists every place in a frame,
with the values whose buffers use it one after the other and the steps each is alive,
from the step that creates it to the last one that needs it. In the steps section,
"done" lists the buffers a step is the last to need: their frame space is free for
later buffers, and memory kernels allocated is released there.

There is no memory planned per kernel. An earlier design passed every kernel a
fixed-size block of the program's memory for its static temporaries. It
bought little over the stack for small temporaries and nothing over scratch for large
ones, and cost an argument in the kernel ABI, a second ABI for numba kernels and a kind
of interval in the planner.

## 5. Errors

On failure a function returns nonzero after reporting the error site it failed at
(`ptl_rt_fail(ctx, site, detail, len)`): a constant of its module that names the kind of
error, the exception class, the message and the node (`codegen/errors.py`). As the error
passes up, each graph records its failing step in the error's path
(`ptl_rt_error_frame`), and a Scan or Blockwise loop the iteration
(`ptl_rt_error_iteration`). Python raises the site's class, and `raise_with_op` names the
node the path leads to (`Program.path_nodes`). It does not clean up its scratch: the mark of the
program's call releases it. The caller frees what the output slots of the steps run so
far hold (they may hold buffers; `ReleaseTable`), so a function fills a slot's owner and
flags as soon as it allocates (`rt_alloc_result` does).

## 5a. Runtime, session, context

The runtime is a crate of its own, `pytensor-llvm-runtime` (`rust/pytensor-llvm/runtime`):
everything a compiled program needs to run, without Python or LLVM, so a program can
run in a host that has neither. The extension (`rust/pytensor-llvm/src`) adds the IR
builder, the JIT and the Python bindings, and re-exports the runtime's modules.

Three levels of state:

* **The runtime**, one per process (`runtime::runtime()`): the table of runtime functions
  and the process-wide state behind it (the thread pool; later e.g. device contexts). The
  functions are defined once (`runtime_functions!`): the C table kernels reach through
  `ctx->rt` (numba kernels, Rust kernels) and the JIT symbols `ptl_rt_<name>`
  generated code links against come from the same list.
* **The session**, one per function per caller, owned by the caller: the C API's
  `PtSession` (e.g. one per sampler chain), one per compiled Python function (calls
  from several threads take turns). It holds the context.
* **The context** (`PtCtx`), part of the session: errors, scratch memory and the
  random state. Everything a call runs uses it.

**Random numbers.** A session has one random state (Xoshiro256++), advanced by
every draw, in order: a seeded state gives reproducible draws (`program.seed(n)` in
Python, `api->seed(session, n)` in C); unseeded states start from process entropy.
PyTensor's random generator values are tokens without data here (like `NoneTypeT`): no
argument, no value, a generator output is passed back as the generator it came from,
and two random variables never share draws. The runtime functions `ptl_rt_rng_*` draw
uniform, normal (also many at once, into scratch memory), gamma, beta, poisson and
binomial numbers (`b.rng(ir.Rng.X, ctx, args)`); random variables built from uniform or
normal numbers draw them all at once and transform them in a vectorizable loop
(dispatch/random.py). Draws differ from numpy's.

## 5b. Parallel loops and work estimates

`analysis/work.py`: `llvm_work(op, node) -> Work` estimates a node's work as a number of elements
(lengths, some known only at run time) times a cost per element, in units of one simple
float operation (`scalar_cost`: an add is 1, an `exp` 20, `gammaln` 60; Composite: its
inner graph). Rough on purpose: it separates microseconds from milliseconds.

Generated loops may run in parallel. The builder's `with b.parallel(ctx, n, grain) as
r:` puts the code of the block into an outlined body function, called per chunk
`[r.start, r.end)` by the runtime's `parallel_for` on the runtime's rayon pool (the
process-wide `Runtime`; `pytensor_llvm.set_threads`, `PYTENSOR_LLVM_THREADS`).
Values of the enclosing function used inside are captured automatically (stored in an
environment, loaded in the body), and the enclosing `ctx` stands for the chunk's own
context there: emitters don't change. The loop builder (`Codegen.for_each` and `Codegen.loop_nest`, given a `parallel_cost`)
uses a region for its flat loop or its outermost loop when the cost estimate says it's
worth it (statically when the shapes are; otherwise the runtime runs a single chunk
directly), with chunks of about `CHUNK_COST`. So far: Elemwise, copies and partial
reductions over a non-reduced outermost axis; FusedElemwise, full reductions and the
Rust kernels don't run in parallel yet.

Chunks only depend on `n` and `grain`; each runs with a child context (its own scratch,
errors: the first failing chunk's is reported; a random state derived from one draw of
the caller's and the chunk index). Results, random draws included, are therefore the
same whatever the number of threads, and whether a session allows parallelism:
`program.set_parallel(False)`, `api->set_parallel(session, 0)` (C API version 3) run the
chunks one after the other, e.g. for samplers already running a chain per core.

## 6. The kernel ABI

Every kernel (generated, Rust, numba) is called as

```c
typedef struct {
    char *data;
    int64_t *shape, *strides;   /* ndim entries each; strides in bytes */
    PtBuffer *owner;            /* the buffer data is in, or NULL */
    int32_t ndim;
    int32_t dtype;              /* a dtype code */
    int32_t flags;              /* WANT_SCRATCH (in); OWNED or SCRATCH (out) */
} PtArray;                      /* 48 bytes */

int32_t kernel(PtCtx *ctx, PtArray *args /* inputs, then outputs */,
               int32_t n_inputs, int32_t n_outputs, const void *config);
```

A wrapper is generated from the LLVM function when needed: it unpacks each `PtArray`
into its representation (loading only dynamic lengths and non-fixed strides), calls the
function (inlined), and copies output slots back into their `PtArray`s, also on
failure.

`ScalarType` values never cross the kernel ABI: functions with scalar inputs or outputs have
no wrapper (generated code calls them directly). The program's own inputs and outputs
are boxed (scalar arguments arrive as 0-d arrays, scalar results leave as 0-d arrays),
and a kernel is passed a scalar as a 0-d array.

**What a call says about itself.** The caller fills in `ndim`, `dtype` and the `shape`
and `strides` pointers of every argument, outputs included, and passes the number of
inputs and outputs. Kernels never write these. The caller sets `PT_PROVIDED` in an
output's `flags` if it provides the memory (`data` may then be NULL for an empty
array: the flag says it, not `data`); otherwise `data` is NULL and the kernel is to
return the output (allocated, or a view), and its `flags` say what memory the caller
wants (section 3), which the kernel passes to `alloc_result` if it allocates. So a
kernel can tell whether it is called with the arguments it was made for, and the
caller chooses per call whether it provides an output's memory.
Generated kernels know their arguments from their signature and don't look (with
`check_layouts`, or `PYTENSOR_LLVM_CHECK_LAYOUTS=1`, the wrapper does, on every call:
the counts, every `ndim` and `dtype`, and the layouts the signature claims). Rust
kernels always look.

**Contract.** The caller guarantees what can't be looked at: valid memory for what
the arguments describe, the layouts the types promise, and that provided outputs
overlap no input and no other output (unless the kernel works in place, which only
generated kernels do). The function checks what types don't promise (equal dynamic
lengths for broadcasting, index bounds).

**In Rust**, a `PtArray` is only the layout (`runtime/src/abi.rs`): it has no methods. Code
works with the types of `runtime/src/array.rs`, each of which has an invariant, an `unsafe`
constructor that takes the invariant on trust (or checks the part of it that can be
checked), and safe methods:

| type | what it is | made by |
|---|---|---|
| `PtArrayRef<'a>` | an array to read: valid, aligned memory of its dtype that nothing writes during `'a` | `from_raw`; `from_raw_checked` / `checked` for arrays from outside (the C API, numpy) |
| `PtArrayMut<'a>` | an array to write, that nothing else uses during `'a` | `from_raw_checked`; an `OutSlot` |
| `OutSlot<'a>` | an output still to produce: `provided()` memory, `alloc(ctx, shape)`, `set(owned_array)` or a view | `from_raw` |
| `OwnedArray` | an array in a buffer we hold a reference to (`OwnedBuf`); writable while nobody else holds the buffer | safe constructors (`zeros`, `copy_of`, `in_buffer`, which checks that the array lies in the buffer) |

The constructor calls are where something is taken on trust, and there are few of
them: the kernel entry (`kernel::entry`, for the arguments of the call), the C API and
the numpy boundary (arrays from outside, checked), and the function (the arguments it
builds for a call of the program, from the types it was made with). Buffers are
`OwnedBuf`s (one
reference each, released when dropped); raw `PtBuffer*`s only exist in `PtArray`s and
at the C and numpy boundaries.

**Rust kernels** are written with `runtime/src/kernels/mod.rs`: a kernel is a type holding its
parameters that implements `Kernel` (`arity`, `output_layouts`, and `run(ctx, args)`),
and `entry::<K>` is its function with the ABI above, with a `K` as its config. Writing
one needs no `unsafe`. A kernel is made for the layouts of its inputs (and the number
of axes of its outputs), and chooses the layouts of its outputs then
(`output_layouts`, packed); the caller chooses per call whether each output is provided
or allocated (`PT_PROVIDED`). `Args` hands out the inputs as `PtArrayRef`s and the outputs as
`OutSlot`s, and typed arrays on top (`Array<T>`, `ArrayMut<T>`: also as faer
matrices, or lane by lane along an axis). Asking for input `i` as an array of `T`
checks its dtype; asking for an output checks its dtype and number of axes, and the
shape of provided memory, or allocates it in its layout; `entry` checks the number of arguments. A kernel
called with other arguments than it was made for fails with an error, and a panic is
caught and reported as one: kernels are called from generated code, whose frames
can't be unwound. One kernel keeps raw pointers of its own: the hand-vectorized
matrix-vector loop in `kernels/linalg.rs`.

A kernel is made once, in Python, and **saved** as bytes: the kernel itself with
postcard (its parameters and the output layouts it chose), after a format byte and the
inputs the call may overwrite. The runtime exports each kernel per dtype under fixed
names (`kernels/exports.rs`): its entry `ptl_kernel_<kernel>_<dtype>` and its loader
`ptl_load_<kernel>_<dtype>(bytes, len, error, error_len)`, which returns the config
or NULL with a message; `ptl_kernel_free` frees a config. They are JIT symbols like
the runtime functions. Loading gives back exactly the kernel that was made, with no
choice made again: the code calling it was compiled against its layouts.
`RustKernel.serialized(writable)`, `entry_symbol` and `load_symbol` give what
generated code needs to load the kernel itself.

**The function** (`runtime/src/function/`) calls a program: it checks the inputs against
their types, provides memory for the outputs the program writes (the caller's, if it
is C-contiguous, else new memory that is copied where the caller wants it), calls the
program's function and takes over the buffers of the outputs it hands over (copying
them into memory the caller provides, if it does). The program's address and config
are vouched for once, when the function is made.

## 7. `pytensor_llvm.ir`

A small LLVM wrapper (`rust/pytensor-llvm/src/ir`) on top of `llvm-sys`:

* `Module` owns an LLVM context; `Function`, `Value` and `Builder` refer to it.
* Every builder method checks its operands (types, module, terminated blocks) before
  calling LLVM, and raises a Python exception otherwise: with assertions off, LLVM's
  behavior on malformed IR is undefined.
* Operands may be Python literals: `b.add(i, 1)`, `b.select(c, x, 0.0)`, `b.loop(4)`.
  A literal takes the type of the other operand, or the one the method asks for.
  `b.i64(v)`, `b.f64(v)`, ... make constants.
* Integer arithmetic simplifies what it sees: constants fold, and so do `x + 0`,
  `x * 1`, `x * 0`, `x & 0`, a select on a constant condition, `b.smin`/`b.smax` of
  constants. A static shape therefore stays a constant (`value.const_int`) through the
  arithmetic of an emitter without the emitter doing anything for it.
* Comparisons are `b.slt(a, b)`, `b.eq(a, b)`, ... (and `b.icmp(ir.ICmp.SLT, a, b)`).
* Control flow comes as `with b.loop(n) as i:`, `with b.if_(cond):` followed by
  `with b.else_():`, and closures for values that flow out: `b.fold(n, init, body)`,
  `b.if_else(cond, then, else_)`.
* `value.named("n")` names a value in the IR text, for reading dumps.
* Things that need care are Rust methods: libm calls with vector variants,
  intrinsics, runtime calls.
* SIMD vectors, for code that keeps values in registers itself (LLVM vectorizes loops
  on its own, but doesn't block a matrix product into registers):
  `ir.Type.vector(ir.f64, 4)`, float arithmetic and intrinsics on vectors (a literal
  operand becomes a vector of it), `b.splat`, `b.extract_element`,
  `b.insert_element`, `b.reduce_fadd`, and `ir.Intrinsic.FmulAdd`, which fuses where the
  target can. Vector loads and stores need only their element's alignment.
  `module.target.simd` is the width and number of the target's registers, to size
  tiles with (`dispatch/dot.py`).
* Every module is generated for a target, `ir.Target`: the triple, CPU and features
  LLVM compiles for, and what the IR depends on (pointer width, SIMD registers, the
  libmvec variants calls may be vectorized to). The default is the host
  (`ir.Target.host()`); the linker's `target` option chooses another, e.g.
  `ir.Target(cpu="x86-64-v3")`.
* `Module.compile()` verifies, optimizes, generates machine code and adds it to the JIT;
  `compile_many` does it for several modules, linked together as one package.
  The module's target must run in this process (`Target.runs_here`).
* The package ships type stubs (`ir.pyi`, ... next to its `__init__.py`, with
  `py.typed`), so editors and type checkers know the builder.

On top of it, in Python (`codegen/`):

* `types.ir` is the module itself, imported on first use: emitters write `ir.i64`.
* Element types are PyTensor's own `ScalarType`s throughout the code generation
  (`Array.scalar_type`, `TensorRepr.scalar_type`, `Num`); `types.element_type(t)`
  turns a PyTensor type or a dtype string into one, and refuses dtypes the backend
  doesn't support. Dtype strings only remain where values leave the backend (numpy, the
  kernel ABI's dtype codes).
* `num.Num` is a value with its type, PyTensor's `ScalarType`. LLVM integers have no
  sign and floats have their own instructions, so code that depends on the type (the
  scalar ops) is written with operators, which pick the instruction: `x + y`, `x // y`,
  `x < y`, `x.astype(ps.float64)`, `cond.select(a, b)`, `x.maximum(y)`. They follow
  numpy for the type. Operands must have the same type; `==` stays identity (`x.eq(y)` compares) and a `Num` can't be a
  Python condition. Index arithmetic, which is always i64, uses the builder directly.
* `array.Array` is an array in generated code: data pointer, lengths, byte strides and
  its `Layout`. Besides elements (`a.load(b, i, j)`, `a.store(b, v, i, j)`, `a.at(b, i)`)
  it has what code does with arrays: `Array.c(...)`, `Array.packed(b, ...)`,
  `Array.unpack(b, representation, value)` and `a.pack(b, representation)` to build and
  convert, `a.view(...)` with `a.view_layout(...)` for views, `a.loop_view(b, shape)`
  and `a.is_contiguous(b, shape)` for loops, `a.check_strides(cg, layout, what)` and
  `dst.copy_from(cg, src)`.
* `context.Codegen` is the context emitters get (`cg`): the builder `cg.b`, the module,
  checks (`cg.check(ok, message)`, `cg.checked_index(i, n, message)`), temporaries
  (`cg.temporary(scalar_type, shape)`) and loops (`cg.for_each(shape, arrays, body)`,
  `cg.loop_nest(shape, arrays, body, order)`).
* `array.Slot` is an output slot, the struct a node fills with its result
  (`{data, owner, flags, lengths, strides}`; a view sets no out-bit in the flags):
  `Slot.alloca(b, ndim)`, `slot.want_scratch(b)`, `slot.read(b, scalar_type, shape,
  layout) -> Array`, `slot.write(...)`, `slot.owns(b)`, `slot.release(b, ctx)`.
  `types.ptarray_field(b, p, name)` points to a field of the kernel ABI's array. Its
  layout and the bits of its flags come from the runtime (`pytensor_llvm.runtime`:
  `PTARRAY_SIZE`, `PTARRAY_OFFSETS`, `PT_OWNED`, ...), so Python doesn't repeat them.

## 8. Programs

`program.py` turns a FunctionGraph into a program: one generated function (with the
kernel ABI) that calls a kernel per step, in order (`compile_program`).

How every node runs is decided by the `Planner` (`planning/planner.py`), the same way for
the program's graph (`Planner.program`) and for inner graphs (`Planner.graph`: a unit's,
a Scan's loop body, a Blockwise's core, planned when what runs them asks): each node in
order, given the layouts of its inputs, gets the layouts its emitter (or the fallback)
gives its outputs; an OpFromGraph's are those of its planned inner graph. Where a
graph's nodes are compiled is the graph's property: the program compiles each node in a
module of its own, which it calls (`Step.own_module`), every other graph all of its
nodes in its module. ScalarType values go from step to step
like any other value (node functions take them); only the function's own boundary, the
kernel ABI, boxes them.

Then:

1. **The program's function** (`program._build`): the planned steps run as a graph
   (`build_graph_function`: `GraphFunction.emit_call`, as a unit's inner graph, in a
   function built like a node's, `node.function_of`, with the function's outputs as
   `OutputDestination`s): values flow between the steps in the
   function, temporaries are in its frames (`planning/memory.py`),
   graph outputs are produced in the caller's memory or allocated straight into their
   slots (`OutputDestination.slot_for_new_memory`; copied where they can't be), and array constants are
   constants of its module.
2. **Compile and link**: all generated modules, the program's function included, in
   one parallel batch (`kernel_module.link`).

**Packages and shared node modules** (`cache.py`). Each program is linked as a
package of its own: its modules go into a JITDylib of their own (`jit::Jit::link`),
which sees the runtime's functions and the process's symbols, and whose symbols nothing
else sees. Two programs may hold the same code; dropping a program drops its code.
Within a program, the steps compiled on their own that have the same key share one
module. The key (`cache.module_key`) is the op's key, the node's input and output types
and constant inputs, the step's signature, the options of code generation (with the
target) and the optimization level.

The op's key comes from `llvm_cache_key(op, node)`, a dispatcher next to `llvm_emit`
(the emitter writes code and returns nothing, and the key is needed before it runs). Its
default is the op's type and `__props__`, with ops and inner graphs among them replaced
by their keys (`op_cache_key`, `fgraph_cache_key`, which ignores names), so an Elemwise
of a Composite built again gets the same key. OpFromGraph, Scan and the scalar ops
register their own; a node whose op has no `__props__` has no key and shares nothing.
An emitter whose code depends on anything else (global config, the environment) has to
put it into its key.
A module is generated for its key alone, with its own planner, statistics and exception
classes, which the program adds to its own (`Stats.add`, `ExceptionClasses.update`), so
it is right for every step with its key. `stats.n_shared` counts the steps that call
another step's module.

**The disk cache** (`cache.py`). A module with a key is stored on disk once linked, and
later processes load its object file instead of generating and compiling it again
(`stats.n_cached` counts them). Its symbols are named from the hash of its key
(`pt_<hash>_<name>`), the sha256 of `str(key)`, so they are the same in every process.
Entries are zip files (the object, its metadata, its IR for introspection) under
`base_compiledir/llvm/<code version>`, where the code version is PyTensor's version,
the extension's, LLVM's and `cache.EMITTER_VERSION`, which is bumped for changes not
yet committed. They are written to a temporary file and renamed into place, so
concurrent processes need no lock. Modules that call numba kernels aren't stored.
The linker option `cache` turns it off or on (e.g.
`mode.clone(link_kwargs={"cache": False})`); by default `PYTENSOR_LLVM_CACHE` decides,
and the cache is on if it isn't set. `cache_verify` (by default
`PYTENSOR_LLVM_CACHE_VERIFY`, off if unset) generates the modules found anyway and
fails if their IR differs from the stored one: a key that misses something the code
depends on. `PYTENSOR_LLVM_CACHE_DIR` moves the cache.
`cache.clear()` removes every entry.

**Export** (`export.py`). `export(f, "model", directory)` writes a compiled function as
a package for a program without Python: `model.o` and `model.h`. The program's modules
are generated again for the target (by default a baseline CPU of the host's
architecture, without libmvec), linked into one LLVM module with one entry function,
`ptl_package_model`, and compiled once. The entry sets the modules up and makes the
function from the program's kernel and its saved `FunctionSignature`
(`ptl_function_new`). The host links the object with the `pytensor-llvm-runtime` crate
and calls the function through the C API (`ptl_function_api()`);
`rust/pytensor-llvm/run-package` is such a host. Nodes run with numba can't be
exported. With `target=ir.Target.wasm32()`, the package is a WebAssembly object, linked
with the runtime built for wasm32 without its thread pool (`--no-default-features`).

`program.dump()` prints a program as tables: every value with its type, its memory
(`input 0`, `constant`, `stack +64` or `scratch +0` in a frame, `output 0` for a value
produced straight into an output, `view` for a value that is always a view of its
input, `scratch/view` for one that may be either, else `scratch`, or `stack` for a
small temporary of its own), its layout and the
values it may be a view of; then the frames, with the steps each value uses its place
for; and a block for every step: what it runs (its op, and the input layouts its code
is made for), its kind (an `LLVM module` of its own or `LLVM, inlined`), the values it
reads and
makes, and those it is the last to need ("done"). Runs of consecutive values are
written as ranges, like `%4-%9`. The plan itself stays available after compiling, as
`program.planned`.

**Inner graphs.** An emitter whose node runs an inner graph gets it from
`cg.graph_function(inputs, outputs, in_layouts)` (`codegen/graph.py`): the graph's
nodes planned for the layouts of the values it will pass (`Planner.graph`, cached),
its constants bound. Its values get their layouts as the program's do: from what makes
them.

`GraphFunction.emit_call(cg, inputs, outputs)` emits code running it: values for the
inputs, and per output an output handle or an `OutputDestination`. An output a node of
the graph writes into provided memory is `allocate`d before the graph runs (and
written there if its layout allows it, else copied there afterwards); one a node
allocates goes straight into the output's slot where the output takes it
(`slot_for_new_memory`: an output slot of the function, not a unit's temporary, whose
layout the new memory's implies); the others are `assign`ed or `set` afterwards.
Every output is then `finish`ed, after all were produced: until then the graph's
inputs may still be read. Nodes we generate are inlined, the others called. What the
nodes return in slots is released after its last reader.

Scan is generated (`dispatch/scan.py`): one kernel holds the loop, the buffers and the
loop body, its inner graph run by every iteration. The buffer conventions are
PyTensor's: traced outputs (mit-mot, mit-sot, sit-sot) are circular buffers whose first
rows hold the initial taps, read at `(i + lookback + tap) % len`; after the loop short
buffers are rotated, while-loops truncated, unused rows zeroed. Each body output has an
`OutputDestination` saying where it goes. Body outputs are produced straight into their rows
when the row can't be one the same iteration reads (a static buffer length decides),
else aside and copied there when the iteration is done, so nothing the iteration
reads is overwritten before; nit-sot buffers whose rows have no static shape are
allocated by the first iteration (`allocate_once`); untraced states are read in every
iteration (`current`), and the next value replaces them when the iteration is done
(`reallocate`: in new memory when its shape changes). Buffers of
called kernels and the body's scratch are freed after every iteration.

Blockwise is generated the same way (`dispatch/blockwise.py`): a loop over the batch
whose body is the core graph (the core op's node and what its `make_node` adds), run
for the inputs at one batch index. It reaches the backend as `BlockwiseWithCoreShape`
(the required `introduce_explicit_core_shape_blockwise` rewrite): the graph computes
the lengths of the outputs' core axes, so the outputs are allocated before the loop in
the batch and core shape, and core outputs are produced straight into their rows. The
iterations are independent and the loop may run in parallel (estimated by the core's
`llvm_work`). A Blockwise whose core shapes the rewrite can't infer (its core op has no
`infer_shape`, or they depend on values that differ along the batch) isn't generated:
numba runs it. Random variables use the same batch loop (`batch_loop`, as
`RandomVariableWithCoreShape`).

`ScalarLoop` (inside Elemwise or FusedElemwise) is generated like Composite: the loop
is a `b.fold(n, init, body, until=...)` whose body is the inner scalar graph emitted
inline, so LLVM sees one loop with no calls. A while loop stops after the first
iteration whose until flag is set and returns the flag as its last output.

## 9. Calling from C

`program.c_function()` returns a new `PtFunction*` reference and
`pytensor_llvm.runtime.c_api_table()` (also `program.c_api_table()`) the matching
`PtFunctionApi`; the header is `pytensor_llvm.c_header()` (a `PtSession` per caller, provided or runtime-allocated
outputs, `last_error`, no GIL; `seed(session, n)` since API version 2). Since API
version 5 a failed `call` returns 1, and the session's error functions say what failed:
`last_error` everything as one line (exception, node, message, a detail known only at
run time, and the path of failing steps), and `error_kind` (`PT_ERR_*`, with
`PT_ERR_ARGUMENT` for arguments that don't match the function), `error_flags`
(`PT_RECOVERABLE`), `error_exception`, `error_origin`, `error_path_len` and
`error_frame` its parts (`program.path_nodes` maps a path to the nodes). The error's
structs stay internal to the runtime. A sampler rejects the point after a recoverable
error and stops after the others.
The arguments are the function's in `program.input_positions` /
`program.output_positions` (positions in the graph's inputs and outputs: random
generators aren't arguments). The handle holds the function and the objects that own
its machine code, so it outlives the Python function. Memory provided for an output is
written directly by the producing step when the output has a static shape, the step
writes provided memory and the caller's strides are C-contiguous; otherwise the result
is copied there.

## 10. Profiling

`program.set_profiling(True)` times every step of the program's function (two clock
reads per step). `program.profile()` returns rows `(description, calls, seconds)`, `program.profile_report()` a table,
slowest first; `reset_profile()` clears the counters. The counters are an array whose
address is in the program's link table, added to atomically (`ptl_rt_counter_add`), so calls from
several threads (or through the C API) add up.

With `PYTENSOR_LLVM_PERF=1` generated functions keep frame pointers and every linked object is written to `/tmp/perf-<pid>.map`. The planner labels
each module with its step (`ptl:<step description>`, the program's function
`ptl:program[<steps>]`), and functions appear as `ptl:<step>::<function> [<module
id>]`, e.g.
`ptl:FusedElemwise{Exp, reduce[add@(0,)]}::kernel [42]`.

The same functions, with their machine code, go to a jitdump, `jit-<pid>.dump` in
`PYTENSOR_LLVM_JITDUMP_DIR` (default: the temporary directory, `$TMPDIR` or `/tmp`),
for `perf annotate`. With debug
information (section 10a) each function also gets its source lines: a jitdump holds one
file:line per address, so of the Python call stack in the debug information, the line
of the innermost frame outside the generic helpers (`array.py`, `context.py`, `interface.py`, `num.py`,
`types.py`), usually the op's emitter. The line tables are read from the object's DWARF
(`gimli`, relocations applied, `addr2line` for the inlined frames). Usage:

```
PYTENSOR_LLVM_PERF=1 PYTENSOR_LLVM_DEBUG_INFO=1 perf record -k 1 -g python script.py
perf inject --jit -i perf.data -o perf.jit.data
perf report -i perf.jit.data        # perf annotate -i perf.jit.data: the Python lines
```

## 10a. Reading the generated code

* `linker.ir()` is the IR as generated, `linker.ir(optimized=True)` after the
  optimization pipeline (recomputed from the IR, per module also
  `stats.modules[k].optimized_ir()`).
* `remarks=True` starts each module with LLVM's optimization remarks (what the loop
  vectorizer did or why not, inlining, unrolling...), each under the instruction of
  the unoptimized IR it is about. The C API passes on remarks of every pass, unlabeled;
  they need LLVM's process-wide `-pass-remarks*` options, which are switched on only
  while one module is optimized for them, with other compilations held off.
* The `debug_info` option (or `PYTENSOR_LLVM_DEBUG_INFO=1`) gives the generated code
  debug information (`ir/debug.rs`): every function a subprogram named after its node
  (unit, parallel body), every instruction the Python call stack that emitted it, as
  Python functions inlined into each other, up to the `build_*_function` that built
  the LLVM function. Node functions are inlined, and LLVM keeps the chain, so in the
  optimized code every instruction still knows its Python code and its node.
  `locations=True` prints that as a comment above the instructions (`with_locations`);
  the remarks show it too. It is part of the IR.

## 11. History

An earlier version of this backend described the graph to Rust as an op specification
and generated and interpreted the code there, so the supported ops were fixed in Rust.
This design replaced it: ops are registered in Python, Rust only provides the compiler,
the runtime and the Rust kernels. The earlier version is in the git history.

Programs were then run by an interpreter in Rust: a list of tasks, each a kernel call,
with the values' memory (an arena, fresh output buffers, releases after the last use)
planned in Python. Generating the program's function like a unit's replaced it, and
with it a second implementation of what units already do (calls, ownership of
returned buffers, views of outputs, cleanup on errors), and the Rust Scan kernel,
which ran the loop body as a subprogram. Buffers kernels return are now released when
the function returns rather than after their last use.
