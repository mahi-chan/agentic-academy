---
name: code-yeongyu/oh-my-openagent
kind: tool
url: 'https://github.com/code-yeongyu/oh-my-openagent'
area: Agentic AI
addedOn: '2026-12-16'
category: Terminal
pricing: Free
description: 'OmO: Just type "mass ulw" keyword with your prompt. Now you are the master of graph engineering.'
tags:
  - ai
  - ai-agents
  - anthropic
  - chatgpt
  - claude
whyUseful: |
  **72k stars** on GitHub, written mostly in TypeScript, last updated 2026-12-16.

  Topics: `ai`, `ai-agents`, `anthropic`, `chatgpt`, `claude`, `claude-skills`, `codex`, `cursor`.

  Picked from the most-starred, recently active tools in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  curl -fsSL https://get.omo.dev/install.sh | bash
  omo
  ```

  On Windows, in PowerShell: `irm https://get.omo.dev/install.ps1 | iex`. The script installs the native `omo` binary for your OS and CPU into `~/.local/bin`, checks it against the release checksums, and falls back to GitHub Releases when the mirror is unreachable. Add `-s -- beta` (or a version such as `-s -- 5.1.1`) after `bash` to pick another channel. Windows CMD, fixing your `PATH`, updating and uninstalling are covered at [omo.dev/docs/install](https://omo.dev/docs/install).

  Prefer a package manager? `bun add -g --trust omo-ai` (or `npm i -g omo-ai`) installs the same OmO. The package is `omo-ai`; the unrelated `omo` package on npm is someone else's.

  Open your project, run `omo`, describe the job. That's the whole setup.

  In a session, `/thinking ` sets how hard the model thinks (`/thinking` alone opens a picker), `Shift+Tab` cycles through the levels, and `/efforts ` sets the reasoning effort directly on models with effort grades. To pick up earlier work, `/resume` (or `/sessions`) opens your past sessions; from the shell, `omo -c` continues the last one and `omo -r` opens the picker. `/help` lists everything else.

  Coming from the OpenCode edition or LazyCodex? Run `omo setup` once. It carries your provider keys, custom providers, MCP servers, skills and model picks across. `omo doctor` then shows which task categories your providers can run and what the old install left behind, and `omo doctor --models` shows which model each category and agent runs and in what order (keep one out everywhere with [`exclude_models`](https://github.com/code-yeongyu/oh-my-openagent/blob/dev/docs/reference/omo-json.md#exclude_models-native-harness)). The full walkthrough is [Migrating from OpenCode](https://github.com/code-yeongyu/oh-my-openagent/blob/dev/docs/guide/migrating-from-opencode.md).

  To update, run the install line again (a package-manager install updates with `omo update`). `rm ~/.local/bin/omo` removes the binary install; `bun remove -g omo-ai` (or `npm uninstall -g omo-ai`) removes the package install.

  Full and current steps are in the [README](https://github.com/code-yeongyu/oh-my-openagent#readme).
usage: |
  The [README](https://github.com/code-yeongyu/oh-my-openagent#readme) shows how to use it, with examples.
---
