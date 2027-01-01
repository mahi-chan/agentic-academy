---
name: xerj-org/xerj
kind: repo
url: 'https://github.com/xerj-org/xerj'
area: Agentic AI
addedOn: '2027-01-01'
description: 'AI search engine and MCP server for bots and agents. One Rust binary indexes code, docs, logs, JSONL/CSV and PDFs for BM25 full-text, vector and hybrid search, code search without grep, agent memory and RAG.'
tags:
  - agent-memory
  - ai-agents
  - bm25
  - claude-code
  - cli
whyUseful: |
  **28k stars** on GitHub, written mostly in Rust, Apache-2.0 license, last updated 2027-01-01.

  Topics: `agent-memory`, `ai-agents`, `bm25`, `claude-code`, `cli`, `code-search`, `cursor`, `database`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```sh
  curl -fsSL https://xerj.org/get | sh
  ```

  Windows PowerShell:

  ```powershell
  irm https://xerj.org/get.ps1 | iex
  ```

  Nix (builds from source; `nix develop` opens a shell with the Rust toolchain):

  ```sh
  nix run github:xerj-org/xerj -- --version
  ```

  One static binary, no JVM, no dependencies. Prebuilt for Linux, macOS and Windows on x86-64
  and arm64. The x86-64 builds target x86-64-v2 (SSE4.2: Intel Nehalem 2008 and later, AMD
  Bulldozer and later) and use AVX2 and FMA at runtime when the CPU has them, so a pre-Haswell
  machine runs the same binary. It speaks the Elasticsearch API, so existing
  clients, dashboards and tooling work against it unchanged.

  First commands after install (the installer prints where `xerj` landed; add it to your PATH
  if needed): `xerj --insecure --data-dir ~/xerj-data &`, wait until `http://localhost:9200`
  responds, then `xerj autoindex ~/my-project`. See [Index a folder](#index-a-folder).

  For a host with no runtime internet access, follow the
  [air-gapped deployment recipe](https://github.com/xerj-org/xerj/blob/main/docs/recipes/air-gapped-deployment.md). From rc.106 a new
  semantic index embeds with the built-in neural model (all-MiniLM-L6-v2, on the CPU), which
  downloads once (~90 MB) the first time an index needs it. With no network the node logs a
  warning and new indexes use the offline lexical embedder instead; stage the three model files
  locally for neural, or start with `--embed-mode lexical` to skip the download attempt. An index
  built before rc.106 keeps the lexical embedder it was built with.

  **Verifying signed release binaries**
  Once a maintainer with GitHub `workflow` scope activates the staged release
  workflow template ([`deploy/workflows/release-cosign-scorecard.yml`](https://github.com/xerj-org/xerj/blob/main/deploy/workflows/release-cosign-scorecard.yml),
  see [`deploy/workflows/README.md`](https://github.com/xerj-org/xerj/blob/main/deploy/workflows/README.md)) in
  `.github/workflows/release.yml`, every tagged release publishes `SHA256SUMS`,

  Full and current steps are in the [README](https://github.com/xerj-org/xerj#readme).
usage: |
  The [README](https://github.com/xerj-org/xerj#readme) shows how to use it, with examples.
---
