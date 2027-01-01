---
name: nexu-io/open-design
kind: repo
url: 'https://github.com/nexu-io/open-design'
area: Agentic AI
addedOn: '2027-01-01'
description: 'The 1st Collaborative AI Design Agent Workspace. Local-first and open source. Create motion, prototypes, websites, apps, dashboards, presentations, images, and videos with your team and AI agents. Share work, exchange feedback, and iterate together in one workspace.'
tags:
  - agent-skills
  - ai-design
  - byok
  - claude-code-for-design
  - claude-design
whyUseful: |
  **114k stars** on GitHub, written mostly in TypeScript, Apache-2.0 license, last updated 2027-01-01.

  Topics: `agent-skills`, `ai-design`, `byok`, `claude-code-for-design`, `claude-design`, `codex-design`, `cursor-design`, `deepseek`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: "**\U0001F5A5️ Download the desktop app (recommended — zero config)**\nThe fastest way to use OpenDesign. No Node, no pnpm, no clone.\n\n- **macOS** (Apple Silicon · Intel x64) → [**open-design.ai**](https://open-design.ai/?utm_source=github&utm_medium=referral&utm_content=readme_download_macos) or [GitHub Releases](https://github.com/nexu-io/open-design/releases)\n- **Windows** (x64) → [**open-design.ai**](https://open-design.ai/?utm_source=github&utm_medium=referral&utm_content=readme_download_windows) or [GitHub Releases](https://github.com/nexu-io/open-design/releases)\n- **Linux** → No prebuilt Linux artifact is currently published in the official releases. For now, [run OpenDesign from source](#-run-from-source); Linux release work is tracked in [#4368](https://github.com/nexu-io/open-design/issues/4368).\n\nAfter install: the app auto-detects every coding-agent CLI on your `PATH`, loads 100+ functional skills, the separate rendering-template catalog, and 151 design systems, and lets you type a brief in the entry view.\n\n**\U0001F916 Install into your coding agent (no UI)**\nYou can use OpenDesign without ever opening the GUI — call it as a skill, plugin, or MCP server inside Claude Code, Codex, Cursor, Copilot, OpenClaw, Antigravity, Hermes, Kimi, and more.\n\nIf you installed the macOS desktop app via the DMG or Homebrew cask, your shell\nmay still resolve `od` to Apple's built-in `/usr/bin/od` octal-dump utility. In\nthat case, open **Settings → MCP server** in the desktop app and copy the\nclient-specific snippet; it uses absolute paths and does not rely on the bare\n`od` command.\n\n```bash\n**One-line install into the agent you're using:**\nod mcp install \n**= claude | codex | reasonix | raven | cursor | copilot | openclaw**\n**| antigravity | pi | vibe | hermes | cline | kimi | kiro**\n**| trae | opencode**\n**Hosted equivalent for curl-based setup:**\ncurl -fsSL https://open-design.ai/install.sh | sh -s \n```\n\n`install.sh` is a thin shell wrapper around `od mcp install`; it exists so the\nhosted URL returns shell instead of the landing-page HTML fallback and fails\nfast if your shell resolves a non-Open-Design `od` binary.\n\n> **macOS / WSL2 users:** `/usr/bin/od` is a system octal-dump command and can\n> shadow OpenDesign's `od` command. Desktop-app users should prefer the\n> **Settings → MCP server** snippet; WSL2 users should follow the\n> [`WSL2 setup guide`](https://github.com/nexu-io/open-design/blob/main/docs/wsl-setup.md) first.\n\nThen, inside the agent:\n\nFull and current steps are in the [README](https://github.com/nexu-io/open-design#readme).\n"
usage: |
  ```bash
  git clone https://github.com/nexu-io/open-design.git
  cd open-design/deploy
  cp .env.example .env
  echo "OD_API_TOKEN=$(openssl rand -hex 32)" >> .env
  docker compose up -d
  **open http://127.0.0.1:7456**
  ```

  If the browser asks for credentials, use `open-design` as the username and the
  `OD_API_TOKEN` value from `deploy/.env` as the password. This keeps Docker bridge
  traffic authenticated without requiring host networking. API clients can keep
  using `Authorization: Bearer `.
---
