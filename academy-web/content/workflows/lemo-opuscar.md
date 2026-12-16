---
name: lemomo-ai/lemo-opuscar
kind: repo
url: 'https://github.com/lemomo-ai/lemo-opuscar'
area: Agentic AI
addedOn: '2026-12-16'
description: 'A toolbox of film styles made in code for Claude Code: 99 ready to use, and your own. Each style is a style prompt plus a demo film made entirely in code by Claude Opus 5.5, with no video model. By Lemomo. · 一套用代码做片的风格工具箱：99 种现成风格，也能做出你自己的'
tags:
  - agent-skills
  - ai-agents
  - ai-short-film
  - ai-video
  - animation
whyUseful: |
  **30k stars** on GitHub, written mostly in JavaScript, last updated 2026-11-26.

  Topics: `agent-skills`, `ai-agents`, `ai-short-film`, `ai-video`, `animation`, `canvas`, `claude`, `claude-code`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  **The skill (recommended).** In your terminal:

  ```sh
  claude plugin marketplace add lemomo-ai/lemo-opuscar
  claude plugin install lemo-opuscar@lemolab
  ```

  Then use it from any folder. On first use it downloads the guides, tools and style prompts to `~/lemo-opuscar`, shared by all your films; each film's project, from source to finished video, goes in the folder you started from. For other agents, copy [`plugin/skills/lemo-opuscar/`](https://github.com/lemomo-ai/lemo-opuscar/blob/main/plugin/skills/lemo-opuscar/) into their skills folder.

  **Or clone the repo.** Films go into `films//` inside it.

  ```sh
  git clone https://github.com/lemomo-ai/lemo-opuscar.git
  cd lemo-opuscar
  claude
  ```

  Full and current steps are in the [README](https://github.com/lemomo-ai/lemo-opuscar#readme).
usage: |
  The [README](https://github.com/lemomo-ai/lemo-opuscar#readme) shows how to use it, with examples.
---
