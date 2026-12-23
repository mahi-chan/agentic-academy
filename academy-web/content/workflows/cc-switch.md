---
name: farion1231/cc-switch
kind: repo
url: 'https://github.com/farion1231/cc-switch'
area: Agentic AI
addedOn: '2026-12-23'
description: 'A cross-platform desktop All-in-One assistant for Claude Code, Codex, OpenCode,DeepSeek Harness and more. Only official website: ccswitch.io'
tags:
  - ai-tools
  - claude-code
  - codex
  - deepseek-harness
  - desktop-app
whyUseful: |
  **164k stars** on GitHub, written mostly in Rust, MIT license, last updated 2026-12-23.

  Topics: `ai-tools`, `claude-code`, `codex`, `deepseek-harness`, `desktop-app`, `grok`, `grokbuild`, `hermes`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **System Requirements**
  - **Windows**: Windows 10 and above
  - **macOS**: macOS 12 (Monterey) and above
  - **Linux**: x86_64 or ARM64 with glibc 2.35+ and WebKitGTK 4.1 — e.g. Ubuntu 22.04+, Debian 12+, and recent Fedora releases; RHEL / Rocky / Alma 8–9 are not supported yet

  **Windows Users**
  Download the latest `CC-Switch-v{version}-Windows.msi` installer or `CC-Switch-v{version}-Windows-Portable.zip` portable version from the [Releases](https://github.com/farion1231/cc-switch/blob/main/./../releases) page. On Windows on ARM, download `CC-Switch-v{version}-Windows-arm64.msi` or `CC-Switch-v{version}-Windows-arm64-Portable.zip`.

  **macOS Users**
  **Method 1: Install via Homebrew (Recommended)**

  ```bash
  brew install --cask cc-switch
  ```

  Update:

  ```bash
  brew upgrade --cask cc-switch
  ```

  **Method 2: Manual Download**

  Download `CC-Switch-v{version}-macOS.dmg` (recommended) or `.zip` from the [Releases](https://github.com/farion1231/cc-switch/blob/main/./../releases) page. It's a Universal build that runs natively on both Apple Silicon and Intel Macs.

  > **Note**: CC Switch for macOS is code-signed and notarized by Apple. You can install and open it directly.

  **Arch Linux Users**
  **Install via paru (Recommended)**

  ```bash
  paru -S cc-switch-bin
  ```

  **Linux Users**
  Download the latest Linux build from the [Releases](https://github.com/farion1231/cc-switch/blob/main/./../releases) page:

  - `CC-Switch-v{version}-Linux-x86_64.deb` / `-Linux-arm64.deb` (Debian/Ubuntu)
  - `CC-Switch-v{version}-Linux-x86_64.rpm` / `-Linux-arm64.rpm` (Fedora and other RPM distros that ship WebKitGTK 4.1)

  Full and current steps are in the [README](https://github.com/farion1231/cc-switch#readme).
usage: |
  **Basic Usage**
  1. **Add Provider**: Select the tool you want to manage in the sidebar, then click "+" (Add Provider) in the top-right corner of the page → Choose a preset or create a custom configuration
  2. **Switch Provider**:
     - Main UI: Select provider → Click "Enable" (coexist-mode tools use "Add" / "Remove" instead, and Pi and Oh My Pi use "Enable" / "Remove"; they can hold several providers at once — the table below shows which tools are coexist-mode)
     - System Tray: One row per tool (switch-mode tools show "name · mode · provider · quota", coexist-mode tools show how many providers are added); click a provider name in its submenu to switch to it, or, for a coexist-mode tool, to add it (removing stays in the main window)
  3. **Takes Effect**: Claude Code needs no restart; for Codex, Gemini CLI, and Grok Build, restart your terminal or the CLI tool; for Antigravity, a newly started `agy` picks it up right away, while the desktop app needs a restart; for Claude Desktop, restart the app itself (see FAQ)
  4. **Back to Official Login**: Switch to the built-in official provider in the list (e.g. "Claude Official"), restart the tool, then follow its login/OAuth flow
  5. **Routing & Aggregation (optional)**: The Claude Code, Claude Desktop, Codex, Gemini CLI, Grok Build, and Antigravity pages have "Direct" / "Routing" tabs at the top, and Claude Code, Claude Desktop, Codex, and Antigravity also have "Aggregation". Clicking a tab only changes what you're looking at and doesn't touch your configuration; to actually switch, click "Start routing" or "Switch to Aggregation" on the page, and click "Back to direct" to return. Use Routing to use OpenAI- or Gemini-format providers in Claude Code, or Claude in Codex; use Aggregation to mix models from several providers in one model list
  6. **Manage Tools**: The "Apps" page in the sidebar shows each AI coding tool's version, install location, and source in one place; you can install, upgrade, or upgrade all, and choose which tools appear in the sidebar

  **MCP, Prompts, Skills, Projects & Sessions**
  - **MCP**: Click "MCP" in the sidebar → Add servers via templates or custom config (or "Import Existing") → Toggle sync for each tool
  - **Prompts**: Click "Prompts" in the sidebar → Create prompts with the Markdown editor → Enable one to write it to that tool's prompt file
  - **Skills**: Click "Skills" in the sidebar → "Discover Skills" → Search skills.sh or browse GitHub repos → One-click install to supported tools
  - **Projects**: First turn on "Show project switcher" in "Settings → General", then on the Claude Code, Claude Desktop, or Codex page, open the project switcher at the top → "New project" to save the current configuration; later, pick it from the switcher to switch the whole setup at once
  - **Sessions**: Click "Sessions" in the sidebar → Browse and search conversation history, open the reading view, or restore each tool's sessions
  - **Accounts**: Click "Accounts" in the sidebar to manage sign-ins for Claude, GitHub Copilot, ChatGPT, xAI (Grok), Kimi Code, DeepSeek Harness, Antigravity, WorkBuddy, CodeBuddy, and Qoder accounts, and use your subscriptions as providers. Kimi Code supports multiple official accounts, each with separate credentials and a native provider; the first login uses Kimi's native default credential slot. Manage sign-in, reauthentication and sign-out here. Official Kimi OAuth nodes still present in the native configuration are protected on the provider page; saved profiles can be deleted after their native nodes are removed.

  > **Note**: On first launch, CC Switch automatically imports your existing Claude Code, Codex, Gemini CLI, Grok Build, and Antigravity configuration as a provider named `default` and adds an official provider for each of these tools and Claude Desktop, so nothing you had configured is lost.

  For detailed guides on every feature, check out the **[User Manual](https://github.com/farion1231/cc-switch/blob/main/docs/user-manual/en/README.md)**, covering provider management, MCP/Prompts/Skills, local routing & failover, and more.
---
