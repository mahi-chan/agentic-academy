---
name: bytedance/deer-flow
kind: repo
url: 'https://github.com/bytedance/deer-flow'
area: Agentic AI
addedOn: '2026-12-19'
description: 'An open-source long-horizon SuperAgent harness that researches, codes, and creates. With the help of sandboxes, memories, tools, skill, subagents and message gateway, it handles different levels of tasks that could take minutes to hours.'
tags:
  - agent
  - agentic
  - agentic-framework
  - agentic-workflow
  - ai
whyUseful: |
  **87k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-23.

  Topics: `agent`, `agentic`, `agentic-framework`, `agentic-workflow`, `ai`, `ai-agents`, `deep-research`, `harness`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  If you use Claude Code, Codex, Cursor, Windsurf, or another coding agent, you can hand it the setup instructions in one sentence:

  ```text
  Help me clone DeerFlow if needed, then bootstrap it for local development by following https://raw.githubusercontent.com/bytedance/deer-flow/main/Install.md
  ```

  That prompt is intended for coding agents. It tells the agent to clone the repo if needed, choose Docker when available, and stop with the exact next command plus any missing config the user still needs to provide.

  Full and current steps are in the [README](https://github.com/bytedance/deer-flow#readme).
usage: |
  ```bash
  git clone https://github.com/bytedance/deer-flow.git
  cd deer-flow
  make setup          # interactive wizard: writes config.yaml and .env (about 2 minutes)
  ```

  Then start DeerFlow with Docker (recommended) or run it locally:

  ```bash
  **Docker**
  make docker-init    # pull the sandbox image (once, or when the image updates)
  make docker-start   # start services
  ```

  ```bash
  **Local development**
  make check          # verifies Node.js 22+, pnpm, uv, nginx
  make install
  make dev
  ```

  The local commands use the pnpm version pinned in `frontend/package.json`. If a
  different global pnpm is on `PATH`, they use Corepack when available; otherwise
  they report the version mismatch before installing frontend dependencies.

  Run `make doctor` after setting model credentials. It reports obvious placeholder
  API keys as incomplete configuration; replace them with real keys before testing
  model calls.

  Open http://localhost:2026.

  - All configuration options, providers and manual setup: [Configuration](https://github.com/bytedance/deer-flow/blob/main/docs/guide/configuration.md)
  - Docker details, sizing, upgrades, startup modes and production deployment: [Running the Application](https://github.com/bytedance/deer-flow/blob/main/docs/guide/deployment.md)
  - Upgrading a custom Redis checkpoint cache prefix: [Redis checkpoint history cache upgrade](https://github.com/bytedance/deer-flow/blob/main/docs/guide/deployment.md#redis-checkpoint-history-cache-upgrade)
  - Running on a server or exposing it beyond localhost: read the [Security Notice](https://github.com/bytedance/deer-flow/blob/main/docs/guide/security.md) first
---
