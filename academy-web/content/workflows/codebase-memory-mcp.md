---
name: DeusData/codebase-memory-mcp
kind: repo
url: 'https://github.com/DeusData/codebase-memory-mcp'
area: Agentic AI
addedOn: '2026-12-17'
description: 'Local code intelligence for developers and AI agents. Connect code, docs and infrastructure in a persistent graph, with CBM Lens, MCP tools, agent integrations and change-aware test selection.'
tags:
  - aider
  - ast
  - claude-code
  - code-analysis
  - code-intelligence
whyUseful: |
  **50k stars** on GitHub, written mostly in C, MIT license, last updated 2026-12-23.

  Topics: `aider`, `ast`, `claude-code`, `code-analysis`, `code-intelligence`, `codex`, `cursor`, `cypher`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Install the latest release** (macOS / Linux):
  ```bash
  curl -fsSL https://raw.githubusercontent.com/DeusData/codebase-memory-mcp/main/install.sh | bash
  ```

  The standard native release includes CBM Lens. Start it after installation with `codebase-memory-mcp daemon start --open --port=9749`. The [Nix packages](#nix-flake) and [source builds](#build-from-source) also offer builds without the UI.

  **Windows** (PowerShell):
  ```powershell
  **1. Download the installer**
  Invoke-WebRequest -Uri https://raw.githubusercontent.com/DeusData/codebase-memory-mcp/main/install.ps1 -OutFile install.ps1

  **2. (Optional but recommended) Inspect the script**
  notepad install.ps1

  **3. Unblock the downloaded file (removes Mark-of-the-Web restriction added by browsers/Invoke-WebRequest)**
  Unblock-File .\install.ps1

  **4. Run it**
  .\install.ps1

  ```

  > **Note:** If you see a script execution policy error, run `Set-ExecutionPolicy -Scope Process Bypass` first, or invoke with `PowerShell -ExecutionPolicy Bypass -File .\install.ps1`.

  Options: `--skip-config` (binary only, no agent setup), `--dir=` (custom location).

  > **Antivirus note:** Microsoft Defender may flag a release binary as
  > `Trojan:Script/Wacatac.B!ml`. This is a known false positive; typically 61 of
  > ~62 engines return clean, and the same detection family hits `gh`, llama.cpp,
  > Godot and Microsoft's own Go toolchain. See
  > [Antivirus False Positives](https://github.com/DeusData/codebase-memory-mcp/blob/main/SECURITY.md#antivirus-false-positives) for the
  > evidence, how to verify the artifacts yourself, and how to report it if you
  > think we are wrong.

  Restart your coding agent. Say **"Index this project"**: done.

  Manual install

  Full and current steps are in the [README](https://github.com/DeusData/codebase-memory-mcp#readme).
usage: |
  The [README](https://github.com/DeusData/codebase-memory-mcp#readme) shows how to use it, with examples.
---
