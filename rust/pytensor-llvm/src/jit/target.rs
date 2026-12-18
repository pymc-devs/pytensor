//! LLVM setup shared by the JIT and the compiler: target initialization, the target
//! code is generated for (`Target`) and its target machine, the vector math library.

use inkwell::OptimizationLevel;
use inkwell::targets::{
    CodeModel, InitializationConfig, RelocMode, Target as LlvmTarget, TargetMachine, TargetTriple,
};
use std::sync::{Arc, Once, OnceLock};

static INIT: Once = Once::new();

/// The WebAssembly features of `Target::wasm32`.
pub const WASM32_FEATURES: &str =
    "+simd128,+bulk-memory,+mutable-globals,+sign-ext,+nontrapping-fptoint";
static VECLIB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn init_llvm() {
    INIT.call_once(|| {
        LlvmTarget::initialize_native(&InitializationConfig::default())
            .expect("init native target");
        // Process-global, so decided once. Whether libmvec variants are advertised to the
        // vectorizer (`vector-function-abi-variant` on libm calls, see `Builder::libm`).
        let veclib = std::env::var("PYTENSOR_LLVM_NO_VECLIB").is_err();
        if veclib {
            VECLIB.store(true, std::sync::atomic::Ordering::Release);
        }
    });
}

pub fn veclib_enabled() -> bool {
    init_llvm();
    VECLIB.load(std::sync::atomic::Ordering::Acquire)
}

/// Load glibc's vector math library into the process, once. False where there is none
/// (macOS, Windows, musl).
fn libmvec_loaded() -> bool {
    if !cfg!(target_os = "linux") {
        return false;
    }
    static LOADED: OnceLock<bool> = OnceLock::new();
    // SAFETY: a NUL-terminated library name; LLVM keeps the library loaded.
    *LOADED.get_or_init(|| unsafe {
        llvm_sys::support::LLVMLoadLibraryPermanently(c"libmvec.so.1".as_ptr()) == 0
    })
}

/// Whether the process (including libmvec) exports `name`. Which functions libmvec has
/// depends on the glibc version.
pub fn has_symbol(name: &str) -> bool {
    let Ok(name) = std::ffi::CString::new(name) else {
        return false;
    };
    // SAFETY: a NUL-terminated symbol name; only the address is checked.
    unsafe { !llvm_sys::support::LLVMSearchForAddressOfSymbol(name.as_ptr()).is_null() }
}

/// What code is generated for: the triple, CPU and features LLVM compiles for, and
/// what the IR itself depends on, because emitters choose their code by it: the
/// pointer width, the SIMD registers (Dot's microkernels size their tiles with them)
/// and the libmvec variants the vectorizer may call.
///
/// Every module is generated for one (`ir.Module(..., target=...)`); the default is
/// the host (`Target::host`). A module can only be linked into this process's JIT if
/// its target `runs_here`; a target that doesn't is for exporting code.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Target {
    pub triple: String,
    pub cpu: String,
    pub features: String,
    pub pointer_bits: u32,
    /// (width in bits, number of registers), see `simd_of`
    pub simd: (u32, u32),
    /// libmvec ISA variants calls may be vectorized to, as (VFABI ISA letter, f64
    /// lanes): x86-64 SSE ('b') and AVX2 ('d'), aarch64 AdvSIMD ('n')
    pub vector_variants: Vec<(char, u32)>,
    /// may code for it run in this process: the host's triple, and no feature the host
    /// lacks (what the CPU name implies isn't checked)
    pub runs_here: bool,
}

impl Target {
    /// The host: its triple, CPU and features, the default target.
    pub fn host() -> &'static Arc<Target> {
        static HOST: OnceLock<Arc<Target>> = OnceLock::new();
        HOST.get_or_init(|| Arc::new(Target::new(None, None, None, None).expect("host target")))
    }

    /// A target for `triple` (default the host's) and `cpu` and `features` (default the
    /// host's for the host's triple, else "generic" and none). `vector_variants`
    /// default: libmvec's variants for the architecture and features if the target
    /// runs here and the process has libmvec, else none.
    ///
    /// Fails if LLVM can't generate code for it: the minimal LLVM build only has the
    /// host's backend and WebAssembly.
    pub fn new(
        triple: Option<&str>,
        cpu: Option<&str>,
        features: Option<&str>,
        vector_variants: Option<Vec<(char, u32)>>,
    ) -> Result<Target, String> {
        init_llvm();
        let text = |t: &TargetTriple| t.as_str().to_string_lossy().into_owned();
        let host_triple = text(&TargetMachine::get_default_triple());
        let triple = match triple {
            Some(t) => text(&TargetMachine::normalize_triple(&TargetTriple::create(t))),
            None => host_triple.clone(),
        };
        let same_triple = triple == host_triple;
        if triple.starts_with("wasm") {
            static WASM: Once = Once::new();
            WASM.call_once(|| LlvmTarget::initialize_webassembly(&InitializationConfig::default()));
        }
        let host_cpu = TargetMachine::get_host_cpu_name().to_string();
        let host_features = TargetMachine::get_host_cpu_features().to_string();
        let cpu = match cpu {
            Some(c) => c.to_string(),
            None if same_triple => host_cpu.clone(),
            None => "generic".to_string(),
        };
        let features = match features {
            Some(f) => f.to_string(),
            None if same_triple && cpu == host_cpu => host_features.clone(),
            None => String::new(),
        };
        let plus = |fs: &str| -> Vec<String> {
            fs.split(',')
                .filter(|f| f.starts_with('+'))
                .map(str::to_string)
                .collect()
        };
        let host_plus = plus(&host_features);
        let runs_here = same_triple && plus(&features).iter().all(|f| host_plus.contains(f));
        let arch = triple.split('-').next().unwrap_or("").to_string();
        let has = |f: &str| features.split(',').any(|x| x == f);
        let vector_variants = vector_variants.unwrap_or_else(|| {
            if !runs_here || !veclib_enabled() || !libmvec_loaded() {
                return vec![];
            }
            match arch.as_str() {
                "x86_64" if has("+avx2") => vec![('b', 2), ('d', 4)],
                "x86_64" => vec![('b', 2)],
                "aarch64" | "arm64" => vec![('n', 2)],
                _ => vec![],
            }
        });
        let mut target = Target {
            triple,
            cpu,
            features: features.clone(),
            pointer_bits: 0,
            simd: simd_of(&arch, &features),
            vector_variants,
            runs_here,
        };
        target.pointer_bits = 8 * target
            .machine(0)?
            .get_target_data()
            .get_pointer_byte_size(None);
        Ok(target)
    }

    /// WebAssembly with 32-bit pointers, for packages that run in a browser: SIMD and
    /// the features every current engine has (`wasm-ld` rejects objects whose features
    /// disagree, so the runtime is built with the same ones).
    pub fn wasm32() -> Result<Target, String> {
        Target::new(
            Some("wasm32-unknown-unknown"),
            Some("generic"),
            Some(WASM32_FEATURES),
            Some(vec![]),
        )
    }

    /// The layout of the kernel ABI's array (`abi::PtArray`) for this target: the byte
    /// offset of each field, and its size. Four pointers, then three i32s, rounded up
    /// to the pointer size: 48 bytes with 64-bit pointers, 28 with 32-bit ones.
    pub fn ptarray_layout(&self) -> (Vec<(&'static str, u64)>, u64) {
        let p = u64::from(self.pointer_bits / 8);
        let offsets = vec![
            ("data", 0),
            ("shape", p),
            ("strides", 2 * p),
            ("owner", 3 * p),
            ("ndim", 4 * p),
            ("dtype", 4 * p + 4),
            ("flags", 4 * p + 8),
        ];
        (offsets, (4 * p + 12).next_multiple_of(p))
    }

    /// A target machine generating code for it at `opt` (0-3).
    pub fn machine(&self, opt: u32) -> Result<TargetMachine, String> {
        let triple = TargetTriple::create(&self.triple);
        let target = LlvmTarget::from_triple(&triple).map_err(|e| {
            format!(
                "no LLVM backend for {} ({}): this build only has the host's",
                self.triple, e
            )
        })?;
        let level = match opt {
            0 => OptimizationLevel::None,
            1 => OptimizationLevel::Less,
            2 => OptimizationLevel::Default,
            _ => OptimizationLevel::Aggressive,
        };
        // LLJIT links COFF objects with RuntimeDyld, which makes no stubs for far calls: with
        // the small code model, calls into DLLs and the Rust functions more than 2 GiB away
        // from the JIT'd code overflow their 32-bit displacements. JITLink (ELF, Mach-O)
        // makes stubs, so elsewhere the small model is fine.
        let code_model = if self.triple.starts_with("x86_64") && self.triple.contains("windows") {
            CodeModel::Large
        } else {
            CodeModel::Default
        };
        // WebAssembly packages are linked statically into a module (side modules, which
        // would need position-independent code, are for later).
        let reloc = if self.triple.starts_with("wasm") {
            RelocMode::Static
        } else {
            RelocMode::PIC
        };
        target
            .create_target_machine(&triple, &self.cpu, &self.features, level, reloc, code_model)
            .ok_or_else(|| format!("could not create a target machine for {}", self.triple))
    }
}

/// The SIMD registers code for a target should be written for: (width in bits, number
/// of registers). Emitters that keep tiles of a computation in registers, like Dot's
/// microkernels, size them with it.
///
/// x86-64: AVX-512's 32 registers of 512 bits, AVX's 16 of 256, else SSE's 16 of 128.
/// aarch64: NEON's 32 registers of 128 bits.
fn simd_of(arch: &str, features: &str) -> (u32, u32) {
    let has = |f: &str| features.split(',').any(|x| x == f);
    match arch {
        "x86_64" if has("+avx512f") => (512, 32),
        "x86_64" if has("+avx") => (256, 16),
        "aarch64" | "arm64" => (128, 32),
        _ => (128, 16),
    }
}
