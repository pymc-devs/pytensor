#!/bin/sh
# Build the extension and install it into the current Python environment.
# Requires LLVM 23.1 development files, a Rust toolchain, and Maturin.
# Set LLVM_SYS_231_PREFIX to the LLVM installation prefix if needed.
set -e
cd "$(dirname "$0")"
rm -rf target/wheels
maturin build --release --auditwheel skip
pip install --force-reinstall --no-deps target/wheels/*.whl "$@"
