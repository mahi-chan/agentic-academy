---
name: stablyai/orca
kind: repo
url: 'https://github.com/stablyai/orca'
area: Agentic AI
addedOn: '2026-12-22'
description: 'Orca lets you run a fleet of bots with your own subscription (e.g. Claude Code, Grok, Agy, Codex). Available on desktop, mobile and remote runtime.'
tags:
  - ade
  - agent-ide
  - ai-agents
  - automation
  - bot
whyUseful: |
  **208k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-23.

  Topics: `ade`, `agent-ide`, `ai-agents`, `automation`, `bot`, `claude-code`, `codex`, `ghostty`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Desktop — macOS, Windows, Linux**
  - **[Download from orca.dev](https://orca.dev/download)**
  - Or grab a build directly: [macOS Apple Silicon](https://github.com/stablyai/orca/releases/latest/download/orca-macos-arm64.dmg) · [macOS Intel](https://github.com/stablyai/orca/releases/latest/download/orca-macos-x64.dmg) · [Windows (.exe)](https://github.com/stablyai/orca/releases/latest/download/orca-windows-setup.exe) · [Linux AppImage](https://github.com/stablyai/orca/releases/latest/download/orca-linux.AppImage) · [All builds](https://github.com/stablyai/orca/releases/latest)

  _Or via a package manager:_

  ```bash
  **macOS (Homebrew)**
  **Always use the full name; bare `orca` is an unrelated Plotly cask.**
  brew install --cask stablyai/orca/orca
  **Upgrade an existing install**
  brew upgrade --cask stablyai/orca/orca
  **Release candidates (conflicts with the stable cask; uninstall it first)**
  brew install --cask stablyai/orca/orca@rc

  **Arch Linux (AUR) — or stably-orca-git to build from source**
  yay -S stably-orca-bin
  ```

  **Mobile App — iOS, Android**
  Pair with your desktop app to monitor and steer your agents from your phone.

  - **iOS:** [Download on the App Store](https://apps.apple.com/us/app/orca-ide/id6766130217)
  - **Android:** [Google Play](https://play.google.com/store/apps/details?id=dev.orca.app) · [Download APK 0.0.82](https://github.com/stablyai/orca/releases/download/android-v0.0.82/app-release.apk) · [Install guide](https://orca.dev/docs/android-apk)

  ---

  Full and current steps are in the [README](https://github.com/stablyai/orca#readme).
usage: |
  Pair a Remote Orca Server, work on any SSH host, or give a worktree its own cloud VM. Your agents keep running when your laptop sleeps.

  [Docs →](https://orca.dev/docs/ways-to-run)
---
