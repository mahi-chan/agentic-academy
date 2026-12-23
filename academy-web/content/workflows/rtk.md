---
name: rtk-ai/rtk
kind: tool
url: 'https://github.com/rtk-ai/rtk'
area: AI
addedOn: '2026-12-22'
category: Productivity
pricing: 'Free, open source (Apache-2.0)'
description: 'CLI proxy that reduces LLM token consumption by 60-90% on common dev commands. Single Rust binary, zero dependencies'
tags:
  - agentic-coding
  - ai-coding
  - anthropic
  - claude-code
  - cli
whyUseful: |
  **91k stars** on GitHub, written mostly in Rust, Apache-2.0 license, last updated 2026-12-23.

  Topics: `agentic-coding`, `ai-coding`, `anthropic`, `claude-code`, `cli`, `command-line-tool`, `cost-reduction`, `developer-tools`.

  Picked from the most-starred, recently active tools in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **macOS, and Linux with Homebrew**

  ```bash
  brew install rtk
  ```

  **Windows, with winget**

  ```bash
  winget install rtk-ai.rtk
  ```

  **Linux, macOS, WSL, or Git Bash on Windows, with the install script**

  ```bash
  curl -fsSL https://raw.githubusercontent.com/rtk-ai/rtk/refs/heads/master/install.sh | sh
  ```

  **Then plug it into your agent**

  ```bash
  rtk init -g                      # a menu: tick your agents, then pick a pipeline
  rtk init -g --agent claude       # or set up one agent directly, no menu (see "Works in your agent")
  ```

  Restart your agent. That's it: when it runs `git status`, RTK runs `rtk git status` and the agent reads a 3-line summary instead of 40 lines. Nothing to learn, nothing to call, and upgrading RTK never changes this.

  > Another project named "rtk" exists on crates.io. Check you have this one: `rtk gain` must show the savings dashboard, not "command not found".
  >
  > Cargo, pre-built binaries, native Windows, WSL and uninstall: **[Installation guide](https://www.rtk-ai.app/docs/getting-started/installation/)** · per-agent setup and `--dry-run`: **[Quick Start](https://www.rtk-ai.app/docs/getting-started/quick-start/)**

  Full and current steps are in the [README](https://github.com/rtk-ai/rtk#readme).
usage: |
  The [README](https://github.com/rtk-ai/rtk#readme) shows how to use it, with examples.
---
