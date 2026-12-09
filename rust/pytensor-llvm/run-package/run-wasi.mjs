// Runs the WebAssembly build of run-package (target wasm32-wasip1) with Node's WASI:
// stdin, stdout and stderr are the process's, and its exit code is the program's.
//
//     node run-wasi.mjs pytensor-llvm-run-package.wasm < inputs.txt
import { readFile } from "node:fs/promises";
import { argv, exit } from "node:process";
import { WASI } from "node:wasi";

const wasi = new WASI({ version: "preview1", args: [argv[2]], returnOnExit: true });
const module = await WebAssembly.compile(await readFile(argv[2]));
const instance = await WebAssembly.instantiate(module, wasi.getImportObject());
exit(wasi.start(instance));
