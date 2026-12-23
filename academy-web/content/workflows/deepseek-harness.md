---
name: deepseek-ai/deepseek-harness
kind: repo
url: 'https://github.com/deepseek-ai/deepseek-harness'
area: Agentic AI
addedOn: '2026-12-20'
description: 'DeepSeek Harness: Everything is a Plugin.'
tags:
  - ai-agents
  - cordis
  - dsh
  - dsh-plugin
whyUseful: |
  **299k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-23.

  Topics: `ai-agents`, `cordis`, `dsh`, `dsh-plugin`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  git clone https://github.com/deepseek-ai/deepseek-harness
  ```

  Then follow the install steps in the [README](https://github.com/deepseek-ai/deepseek-harness#readme).
usage: |
  **Run from `npm`**
  Install `Node.js`, then run:

  ```sh
  npx @deepseek-ai/dsh web
  ```

  The command starts the Web UI at `http://127.0.0.1:3080` by default and opens it in the default browser for a local launch. An SSH launch only prints the host URL because the SSH client or editor owns the local forwarded address. Pass `--no-open` to run the server without opening a browser. See [Web UI guide](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/index.md).

  **Run from source**
  To run from a repository checkout:

  ```sh
  git clone https://github.com/deepseek-ai/deepseek-harness.git
  cd deepseek-harness
  pnpm install
  pnpm run build
  pnpm dsh web
  ```

  `pnpm run build` prepares the repository artifacts. `pnpm dsh web` uses those built artifacts without rebuilding.
---
