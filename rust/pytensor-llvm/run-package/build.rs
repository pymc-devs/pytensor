//! Links the exported package `model` whose object file `PTL_PACKAGE_OBJECT` names
//! (`pytensor/link/llvm/export.py`).
//!
//! It is linked as a library of this crate, which the linker sees before the runtime's
//! code, so that the runtime functions the package calls are found there.

use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=PTL_PACKAGE_OBJECT");
    let Ok(object) = std::env::var("PTL_PACKAGE_OBJECT") else {
        return;
    };
    println!("cargo:rerun-if-changed={object}");
    let object = Path::new(&object);
    let directory = object.parent().expect("the object's directory");
    let file = object.file_name().expect("the object's file name");
    println!("cargo:rustc-link-search=native={}", directory.display());
    println!(
        "cargo:rustc-link-lib=static:+verbatim={}",
        file.to_string_lossy()
    );
}
