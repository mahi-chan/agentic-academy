---
name: WebAssembly/binaryen
kind: repo
url: 'https://github.com/WebAssembly/binaryen'
area: CSE
addedOn: '2026-12-26'
description: Optimizer and compiler/toolchain library for WebAssembly
tags:
  - c-plus-plus
  - compilers
  - emscripten
  - hacktoberfest
  - webassembly
whyUseful: |
  **8.7k stars** on GitHub, written mostly in WebAssembly, Apache-2.0 license, last updated 2026-12-23.

  Topics: `c-plus-plus`, `compilers`, `emscripten`, `hacktoberfest`, `webassembly`.

  Picked from the most-starred, recently active repositories in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  git clone https://github.com/WebAssembly/binaryen
  ```

  Then follow the install steps in the [README](https://github.com/WebAssembly/binaryen#readme).
usage: |
  **wasm-opt**
  Run

  ```bash
  bin/wasm-opt [.wasm or .wat file] [options] [passes, see --help] [--help]
  ```

  The wasm optimizer receives WebAssembly as input, and can run transformation
  passes on it, as well as print it (before and/or after the transformations). For
  example, try

  ```bash
  bin/wasm-opt test/lit/passes/name-types.wast -all -S -o -
  ```

  That will output one of the test cases in the test suite. To run a
  transformation pass on it, try

  ```bash
  bin/wasm-opt test/lit/passes/name-types.wast --name-types -all -S -o -
  ```

  The `name-types` pass ensures each type has a name and renames exceptionally long type names. You can see
  the change the transformation causes by comparing the output of the two commands.

  It's easy to add your own transformation passes to the shell, just add `.cpp`
  files into `src/passes`, and rebuild the shell. For example code, take a look at
  the [`name-types` pass](https://github.com/WebAssembly/binaryen/blob/main/src/passes/NameTypes.cpp).

  Some more notes:

   * See `bin/wasm-opt --help` for the full list of options and passes.
   * Passing `--debug` will emit some debugging info. Individual debug channels
     (defined in the source code via `#define DEBUG_TYPE xxx`) can be enabled by
     passing them as list of comma-separated strings. For example: `bin/wasm-opt
     --debug=binary`. These debug channels can also be enabled via the
     `BINARYEN_DEBUG` environment variable.

  **wasm2js**
---
