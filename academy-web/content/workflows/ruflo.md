---
name: ruvnet/ruflo
kind: repo
url: 'https://github.com/ruvnet/ruflo'
area: Agentic AI
addedOn: '2026-12-26'
description: "\U0001F30A The original agent harness. Deploy intelligent multi-player swarms, coordinate autonomous workflows, and build conversational AI systems. Features adaptive memory, self-learning intelligence, federation, vector RAG integration, and native Claude Code / Codex / Hermes and many..."
tags:
  - agent-memory
  - agent-orchestration
  - agentic-ai
  - agentic-workflow
  - ai-agents
whyUseful: |
  **85k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-26.

  Topics: `agent-memory`, `agent-orchestration`, `agentic-ai`, `agentic-workflow`, `ai-agents`, `autonomous-agents`, `claude`, `claude-code`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: "**macOS / Linux / WSL / Git-Bash:**\n\n```bash\n**One-line install (POSIX shells only — see Windows note below)**\ncurl -fsSL https://cdn.jsdelivr.net/gh/ruvnet/ruflo@main/scripts/install.sh | bash\n```\n\n**All platforms (including native Windows PowerShell / cmd):**\n\n```bash\n**Interactive setup wizard — runs identically on every platform**\nnpx ruflo@latest init wizard\n\n**Quick non-interactive init**\n**npx ruflo@latest init**\n**Or install globally**\nnpm install -g ruflo@latest\n```\n\n> \U0001F4A1 **Windows users:** the `curl ... | bash` form needs a POSIX shell (Git-Bash, WSL, MSYS). The `npx ruflo@latest init wizard` line works natively in PowerShell and cmd. If you hit an `'bash' is not recognized` error, use the `npx` line instead — both end up running the same init flow.\n\nFull and current steps are in the [README](https://github.com/ruvnet/ruflo#readme).\n"
usage: |
  Run this in your project folder:

  ```bash
  npx ruflo@latest init
  ```

  Then open Claude Code in the same folder and give it a real task, for example:

  ```text
  Use a ruflo swarm to review this repo: find the riskiest module, write tests for it, and summarise what you changed.
  ```

  `init` adds ruflo's agents, hooks, memory and MCP server to the project, and Claude Code picks them up on its next start. Codex and other MCP clients work too: point them at `npx -y ruflo@latest mcp start`.

  **Check the result.** Ask the agent to name the module it chose, show the test it added, and report the test command and result. Review the diff in your project.

  [First task walkthrough](https://github.com/ruvnet/ruflo/blob/main/docs/ruflo-explained.md) · [Inspect a run in Mission Control](#mission-control) · [Other ways to install](#install-options)

  Other ways to install

  There are **two different install paths** with very different surface areas. Pick based on what you need (#1744):

  | | **Claude Code Plugin** | **CLI install (`npx ruflo init`)** |
  |---|---|---|
  | What it gives you | Slash commands + a few skills + agent definitions per-plugin | Full Ruflo loop — 98 agents, 60+ commands, 30 skills, MCP server, hooks, daemon |
  | Files in your workspace | **Zero** | `.claude/`, `.claude-flow/`, `CLAUDE.md`, helpers, settings |
  | MCP server registered | Only if `ruflo-core` is installed (it ships its own `.mcp.json`) — most other plugins don't | Yes |
  | Hooks installed | No | Yes |
  | Best for | Try a single plugin's commands without committing to the full install | Production use — everything works as documented |

  **Claude Code plugins only.** This route installs core tools, the visual console and runtime mods, with no files added to your project. It needs Claude Code **2.1.287 or later**. Run inside Claude Code:

  ```text
  /plugin marketplace add ruvnet/ruflo
  /plugin install ruflo-core@ruflo
  /plugin install ruflo-console@ruflo
  /plugin install ruflo-mods@ruflo
  /reload-plugins
  /ruflo
  ```
---
