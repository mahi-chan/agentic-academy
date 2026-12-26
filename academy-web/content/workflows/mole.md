---
name: tw93/Mole
kind: tool
url: 'https://github.com/tw93/Mole'
area: CSE
addedOn: '2026-12-26'
category: Terminal
pricing: 'Free, open source (GPL-3.0)'
description: "\U0001F439 Open-source Mac and PC cleaner. Keep your machine clean, light, and running like new. Fast CLI, plus native Mac and Windows apps."
tags:
  - analyzer
  - appcleaner
  - clean
  - cleaner
  - cleanmymac
whyUseful: |
  **79k stars** on GitHub, written mostly in Shell, GPL-3.0 license, last updated 2026-12-26.

  Topics: `analyzer`, `appcleaner`, `clean`, `cleaner`, `cleanmymac`, `command-line`, `daisydisk`, `deepseek-harness`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Mole requires macOS 12 or newer and supports both Intel and Apple Silicon Macs. If Homebrew no longer supports your macOS version, use the script install instead.

  **Install via Homebrew**

  ```bash
  brew install mole
  ```

  **Or via script**

  ```bash
  curl -fsSL https://raw.githubusercontent.com/tw93/mole/main/install.sh | bash
  ```

  **With an AI agent**

  Tell your agent:

  > Install Mole for me by reading 

  Or install the skill yourself. With it, Claude Code, Codex, Cursor and other agents show every cleanup with `--dry-run` before anything is removed, and leave app uninstalls and administrator steps to you. Update with `npx skills update -g -y`.

  ```bash
  npx skills add tw93/Mole -a claude-code codex cursor -g -y
  ```

  As a host plugin: `/plugin marketplace add tw93/Mole` then `/plugin install mole@mole` in Claude Code, `codex plugin marketplace add tw93/Mole` then `codex plugin add mole@mole` in Codex, or `dsh plugin --profile  add dsh-mole` in DeepSeek Harness.

  **Run**

  ```bash
  mo                           # Interactive menu
  mo clean                     # Deep cleanup + already-uninstalled app leftovers
  mo uninstall                 # Remove installed apps + their leftovers
  mo optimize                  # Refresh caches & services
  mo analyze                   # Visual disk explorer (or 'mo analyse')
  mo status                    # Live system health dashboard
  mo purge                     # Clean project build artifacts
  mo installer                 # Find and remove installer files
  mo slim                      # Remove Intel code from universal apps

  mo touchid                   # Configure Touch ID for sudo
  mo completion                # Set up shell tab completion
  mo update                    # Update Mole
  mo update --nightly          # Update to latest unreleased main build, script install only
  mo remove                    # Remove Mole from system
  mo --help                    # Show help
  mo --version                 # Show installed version
  ```

  Full and current steps are in the [README](https://github.com/tw93/Mole#readme).
usage: |
  The [README](https://github.com/tw93/Mole#readme) shows how to use it, with examples.
---
