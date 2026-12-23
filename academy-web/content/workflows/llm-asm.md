---
name: alesha-pro/llm.asm
kind: repo
url: 'https://github.com/alesha-pro/llm.asm'
area: AI
addedOn: '2026-12-22'
description: 'Beyond Linux, CUDA, and the OS: bare-metal UEFI Ring-0 self-evolving AI OS running Qwen4-35B-A3B on a single RTX 3090 in pure x86-64 NASM & SM86 SASS (150 tok/s, 64K ctx in 22 GB VRAM, Tiny C + hot-reload).'
tags:
  - assembly
  - avx2
  - bare-metal
  - gpu
  - llm
whyUseful: |
  **9.4k stars** on GitHub, written mostly in Assembly, last updated 2026-12-23.

  Topics: `assembly`, `avx2`, `bare-metal`, `gpu`, `llm`, `machine-learning`, `nasm`, `nvidia`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  **1. Build the Zero-Linux Bare-Metal AI OS (UEFI ISO for RTX 30xx / Ampere)**
  ```bash
  **Build host dependencies (no gcc, clang, libc, or CUDA toolkit needed)**
  sudo apt-get install nasm binutils dosfstools mtools xorriso python3

  git clone https://github.com/alesha-pro/llm.asm.git && cd llm.asm

  **Qwen4-35B-A3B (primary GGUF + 11 GiB PLE N-gram shard) -> bootable UEFI ISO:**
  make -C 00-engine/baremetal iso \
    GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS.gguf \
    PLE_GGUF=/path/to/Qwen4-35B-A3B-PLE.gguf \
    TARGET=nvidia-ga10x \
    ISO_OUT=llm-asm-qwen4.iso

  **Single-GGUF models (e.g. Qwen3.5-35B-A3B):**
  make -C 00-engine iso MODEL=/path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf TARGET=nvidia-ga10x OUT=llm-asm-35b.iso
  ```

  Write the resulting ISO to a USB drive or attach it as a UEFI CD-ROM (`q35`, `OVMF`, VFIO GPU passthrough, system RAM as in the table below, standard VGA/GOP `1280x800` + optional COM1 serial). Supported Intel `e1000`/`e1000e` NICs (`8086:100E`, `10D3`, `100F`, `1004`) and Realtek RTL8168H/RTL8111H (`10EC:8168`, MAC XID `0x541`, [PHY caveat](https://github.com/alesha-pro/llm.asm/blob/main/00-engine/README.md#option-1-build--boot-the-zero-linux-uefi-iso-any-ampere-rtx-30xx--a-series)) expose `:8080` via DHCPv4 with a `192.168.1.250/24` fallback. Protected routes require the boot bearer token; see the [LAN console and API](https://github.com/alesha-pro/llm.asm/blob/main/00-engine/baremetal/README.md#lan-console-and-api).

  **System RAM (bare metal and VMs).** The loader copies the whole GGUF, and the PLE shard if there is one, from the boot drive into system RAM before it starts the GPU, and they stay there. The `22 GB` VRAM figure does not include the PLE N-gram table: the engine reads it from system RAM.

  | Model | Files held in RAM | Usable system RAM needed |
  |---|---|---|
  | `Qwen3.5` single GGUF (e.g. `35B-A3B` `Q4_K_M`, 20.5 GiB) | the GGUF, in one contiguous block | GGUF size + about 0.5 GiB (a 32 GB machine is fine for `35B-A3B`) |
  | `Qwen4-35B-A3B` `UD-IQ4_XS` + PLE | 19.1 GiB GGUF (one contiguous block) + 10.7 GiB PLE shard | about 30.4 GiB (31,100 MiB): a 32 GB machine fits if its firmware leaves that much free; 48 GB is the safe choice |

  The PLE shard does not need one free block: when none is big enough, the loader takes it in pieces and maps them as one range. If the RAM is not there, the loader stops within seconds, before the long model read, and prints how much it needs and how much it found. (Checked in QEMU/OVMF: Qwen4 boots with 31,100 MiB of guest RAM, with the PLE shard in 9 pieces, and stops with the message at 31,000 MiB.)

  **2. Build Static Linux GPU Binaries (Zero `libc`, Zero `libcuda.so`)**
  ```bash
  cd 00-engine
  make                   # Builds asm-llm-gpu, qwen35, multi-arch, asm-llm-server, llm-asm, asm-llm-gpu-os, BOOTX64.EFI
  make verify-static     # Verifies 0 dynamic libs, 0 libc, non-executable RW stack
  make test-cpu          # Runs HTTP server, CLI, and scheduler CPU test suites

  ./bin/llm-asm serve /path/to/model.gguf -- --port 8080
  ```

  Full and current steps are in the [README](https://github.com/alesha-pro/llm.asm#readme).
usage: |
  | Threads | `llm.asm` (`FAST_Q8=0`) | `llama.cpp` (`Q8_0`) | **`llm.asm` (`FAST_Q8=1`)** | **vs `llama.cpp`** | **Bare-Metal OS KVM** |
  |---:|---:|---:|---:|---:|---:|
  | **1** | 7.18 tok/s | 16.63 tok/s | **20.70 tok/s** | **1.24x (+24.5%)** | **23.67 tok/s** |
  | **4** | 28.12 tok/s | 51.08 tok/s | **69.24 tok/s** | **1.36x (+35.6%)** | **78.89 tok/s** |
  | **8** | 53.09 tok/s | 80.79 tok/s | **103.64 tok/s** | **1.28x (+28.3%)** | **118.08 tok/s** |
  | **16** | 77.50 tok/s | 103.03 tok/s | **121.86 tok/s** | **1.18x (+18.3%)** | **134.94 tok/s** |
  | **40** | 98.50 tok/s | 105.08 tok/s | **125.86 tok/s** *(peak 126.81)* | **1.20x (+19.8%)** | — |
---
