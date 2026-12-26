---
name: pingdotgg/t3code
kind: repo
url: 'https://github.com/pingdotgg/t3code'
area: Agentic AI
addedOn: '2026-12-26'
description: 'The best way to control Claude Code, Codex and more from any computer or phone'
tags:
  - agent-orchestration
  - agents
  - ai
  - chatgpt
  - claude
whyUseful: |
  **113k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-26.

  Topics: `agent-orchestration`, `agents`, `ai`, `chatgpt`, `claude`, `claude-code`, `code`, `vibe-coding`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Desktop app**
  [Download T3 Code](https://t3.codes/download) for macOS, Windows, or Linux. You can also use a package manager:

  | Platform       | Command                                                              |
  | -------------- | -------------------------------------------------------------------- |
  | macOS          | `brew install --cask t3-code`                                        |
  | Windows        | `winget install T3Tools.T3Code` or `scoop install extras/t3code`     |
  | Arch Linux     | `yay -S t3code-bin`                                                  |
  | Nix            | `nix profile add github:NixOS/nixpkgs/nixos-unstable#t3code`         |
  | Debian, Ubuntu | `.deb` from [Releases](https://github.com/pingdotgg/t3code/releases) |

  If you haven't added the Extras bucket, run `scoop bucket add extras` before installing with Scoop.

  **Command line**
  This installs the `t3` command. Run `t3` to start the server and open the web app.

  ```bash
  curl -fsSL https://t3.codes/install.sh | sh
  ```

  On Windows, in PowerShell:

  ```powershell
  irm https://t3.codes/install.ps1 | iex
  ```

  To try it once without an install, run `npx t3@latest`.

  **Phone**
  Get the app from the [App Store](https://apps.apple.com/us/app/t3-code-remote-claude-more/id6787819824) or [Google Play](https://play.google.com/store/apps/details?id=com.t3tools.t3code). Then follow [remote access](https://github.com/pingdotgg/t3code/blob/main/docs/user/remote-access.md) to connect it to your computer.

  **Sign in to an agent**
  T3 Code needs one agent that is installed and signed in. For example, install [Claude Code](https://claude.com/product/claude-code) and run `claude auth login`, or install [Codex CLI](https://developers.openai.com/codex/cli) and run `codex login`.

  [Provider setup](https://github.com/pingdotgg/t3code/blob/main/docs/user/install.md#providers) has the steps for each agent. [Install T3 Code](https://github.com/pingdotgg/t3code/blob/main/docs/user/install.md) covers nightly builds, AppImage, WSL, and NixOS.

  Full and current steps are in the [README](https://github.com/pingdotgg/t3code#readme).
usage: |
  The [README](https://github.com/pingdotgg/t3code#readme) shows how to use it, with examples.
---
