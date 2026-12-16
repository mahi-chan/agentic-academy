---
name: morluto/rea
kind: repo
url: 'https://github.com/morluto/rea'
area: Agentic AI
addedOn: '2026-12-16'
description: 'Reverse engineer anything, Reimagine everything. RE anything from app behavior down to native binaries. Discord: https://discord.gg/reatools'
tags:
  - agent-skills
  - ai
  - android
  - claude-code
  - cli
whyUseful: |
  **501k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-16.

  Topics: `agent-skills`, `ai`, `android`, `claude-code`, `cli`, `cpp`, `dsh-plugin`, `html`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **[Follow the setup guide at rea.tools](https://rea.tools/get-started/)**. It
  walks through each step for your computer and agent, and gives you a prompt
  you can paste so your agent sets REA up for you.

  Never used an AI agent? Start with the
  [beginner's guide](https://rea.tools/guides/new-to-ai-agents/). New to the
  term? Read [what reverse engineering is](https://rea.tools/guides/what-is-reverse-engineering/).

  With [Node.js](https://rea.tools/get-started/#install-node) installed, run this
  from a trusted folder outside the project you plan to analyze:

  ```bash
  npx rea-agents setup
  ```

  Choose your agent, approve the setup plan, then restart your agent. Setup
  backs up your existing configuration first. Native analysis can use Hopper,
  Ghidra, IDA or Kuna if you have one; setup can install Hopper for you after
  asking. Then try [your first investigation](https://rea.tools/first-investigation/).

  To update later, run `npx rea-agents@latest setup` again, or ask your agent to
  update REA. Get REA only from this repository, [rea.tools](https://rea.tools/)
  or the [rea-agents npm package](https://www.npmjs.com/package/rea-agents).

  Setup works with the [supported agents](https://github.com/morluto/rea/blob/main/docs/getting-started/installation.md#supported-agents);
  other agents that support local MCP servers can use
  [manual registration](https://github.com/morluto/rea/blob/main/docs/getting-started/installation.md#mcp-registry). The
  [installation guide](https://github.com/morluto/rea/blob/main/docs/getting-started/installation.md) also covers updates
  and troubleshooting.

  Full and current steps are in the [README](https://github.com/morluto/rea#readme).
usage: |
  The [README](https://github.com/morluto/rea#readme) shows how to use it, with examples.
---
