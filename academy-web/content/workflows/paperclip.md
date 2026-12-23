---
name: paperclipai/paperclip
kind: repo
url: 'https://github.com/paperclipai/paperclip'
area: Agentic AI
addedOn: '2026-12-18'
description: The open-source app everyone uses to manage agents at work
tags:
  - acpx
  - agent-orchestration
  - agent-skills
  - agentic-ai
  - ai-agents
whyUseful: |
  **124k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-23.

  Topics: `acpx`, `agent-orchestration`, `agent-skills`, `agentic-ai`, `ai-agents`, `ai-engineering`, `ai-governance`, `ai-tools`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Open source. Self-hosted. No Paperclip account required. Follow the [guided quickstart](https://docs.paperclip.ing/guides/getting-started/five-minute-path/) to set up your first agent.

  **Just ask your agent to install Paperclip**
  Share the [installation guide](https://docs.paperclip.ing/reference/cli/installation/) with your agent.

  **Or install it yourself**
  With **Node.js 24.11 or newer** installed:

  ```bash
  npx paperclipai@latest onboard --yes
  ```

  The CLI runs from npm's cache; your instance configuration and data persist locally.

  See the [installation guide](https://docs.paperclip.ing/reference/cli/installation/) for managed installs, pinned versions, canary and git-ref installs, updates, rollback, service management, and uninstalling.

  For an isolated manual test instance that is already initialized with a CEO
  agent, use `test-drive`. It stays in the foreground, never installs a service
  or creates a first task, and opens the browser only after setup succeeds:

  ```bash
  ANTHROPIC_API_KEY=... npx paperclipai test-drive
  OPENAI_API_KEY=... npx paperclipai test-drive --harness codex
  OPENROUTER_API_KEY=... npx paperclipai test-drive \
    --harness opencode \
    --model openrouter/anthropic/claude-sonnet-4.5
  ```

  Each run without `--data-dir` gets a unique, retained temporary directory; its
  absolute path is printed at startup. Pass `--data-dir` to reuse one, or
  `--no-browser` to leave the initialized instance unopened. When invoked from a
  linked Git worktree, `test-drive` also enables task execution in that worktree.
  See the [test-drive guide](https://docs.paperclip.ing/reference/cli/test-drive/) for credential and
  reuse behavior.

  > **Troubleshooting: private npm registry `.npmrc`**
  >
  > If this fails with an `E404` for `paperclipai` (or similar) and you use a private npm registry (for example GitHub Packages) via a global `~/.npmrc`, `npx` may be resolving `paperclipai` against that private registry instead of the public npm registry.
  >

  Full and current steps are in the [README](https://github.com/paperclipai/paperclip#readme).
usage: |
  The [README](https://github.com/paperclipai/paperclip#readme) shows how to use it, with examples.
---
