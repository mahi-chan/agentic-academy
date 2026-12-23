---
name: DietrichGebert/ponytail
kind: repo
url: 'https://github.com/DietrichGebert/ponytail'
area: AI
addedOn: '2026-12-21'
description: Makes your AI agent think like the laziest senior dev in the room. The best code is the code you never wrote.
tags:
  - agent-skills
  - ai-agents
  - claude
  - claude-code
  - claude-code-plugin
whyUseful: |
  **219k stars** on GitHub, written mostly in JavaScript, MIT license, last updated 2026-12-14.

  Topics: `agent-skills`, `ai-agents`, `claude`, `claude-code`, `claude-code-plugin`, `cursor-rules`, `developer-tools`, `llm`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Claude Code**, as two separate prompts:

  ```
  /plugin marketplace add DietrichGebert/ponytail
  ```
  ```
  /plugin install ponytail@ponytail
  ```

  **Codex:**

  ```bash
  codex plugin marketplace add DietrichGebert/ponytail
  codex plugin add ponytail@ponytail
  ```

  Then open `/hooks` in Codex, trust its two lifecycle hooks, and start a new thread.

  **Any other agent:** copy [`AGENTS.md`](https://github.com/DietrichGebert/ponytail/blob/main/AGENTS.md) into your project, or ask your agent to install [`skills/ponytail/SKILL.md`](https://github.com/DietrichGebert/ponytail/blob/main/skills/ponytail/SKILL.md) as a skill. Step by step for Copilot, Cursor, OpenCode, Gemini and the rest: **[INSTALL.md](https://github.com/DietrichGebert/ponytail/blob/main/INSTALL.md)**.

  That was it. He'd be proud. He won't say it.

  Active every session, with a handful of commands (see [Commands](#commands)). `/ponytail ultra` exists for when the codebase has wronged you personally. Startup and mode-change text shows the current mode.

  Only install ponytail from `DietrichGebert/ponytail` on GitHub or `@dietrichgebert/ponytail` on npm. It never ships `.exe` or `.dll` files; a copy that does is not mine.

  Full and current steps are in the [README](https://github.com/DietrichGebert/ponytail#readme).
usage: |
  The [README](https://github.com/DietrichGebert/ponytail#readme) shows how to use it, with examples.
---
