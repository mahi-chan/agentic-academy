---
name: tt-a1i/archify
kind: tool
url: 'https://github.com/tt-a1i/archify'
area: AI
addedOn: '2026-12-23'
category: Developer tools
pricing: 'Free, open source (Apache-2.0)'
description: 'Turn any idea, plan, or codebase into an interactive diagram or one-page answer: 10 diagram types, Architecture Diagnosis, Story video and PR walkthroughs. An Agent Skill for Claude Code, Codex, Cursor and more.'
tags:
  - agent-skills
  - ai-agents
  - architecture-diagram
  - claude-code
  - claude-skills
whyUseful: |
  **114k stars** on GitHub, written mostly in JavaScript, Apache-2.0 license, last updated 2026-12-23.

  Topics: `agent-skills`, `ai-agents`, `architecture-diagram`, `claude-code`, `claude-skills`, `code-analysis`, `codex`, `coding-agents`.

  Picked from the most-starred, recently active tools in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Works with Cursor, Claude Code, Codex CLI, and OpenCode. See installation options below for additional integrations.

  **With an AI agent.** Paste this:

  ```text
  Install Archify for me by reading https://raw.githubusercontent.com/tt-a1i/archify/main/llms.txt
  ```

  Send this to your agent:

  ```text
  Use Archify to diagram a web request: Browser calls the API,
  the API checks Redis, and a cache miss queries PostgreSQL and fills the cache.
  ```

  Then continue: “Add authentication”, “Highlight the cache-miss path”, or “Switch to the light theme”.

  **No repository is required:** start with a description, or ask your agent to read a repository for a source-backed architecture diagram.

  [Choose your agent](https://archify.si/start?agent=cursor&type=architecture) · [Installation details and update checks](#quick-start) · [Create and check diagrams with your agent](https://archify.si/agent-diagrams) · [Compare Mermaid, draw.io, D2 and Archify](https://archify.si/compare) · [Cache-miss sequence example](https://archify.si/cases/cache-miss-flow)

  Full and current steps are in the [README](https://github.com/tt-a1i/archify#readme).
usage: |
  **Current stable version:** `v3.4.0`. See [Changelog](https://github.com/tt-a1i/archify/blob/main/CHANGELOG.md#340--2026-12-19).

  **1. Install**
  **With an AI agent**

  Paste this to your agent:

  ```text
  Install Archify for me by reading https://raw.githubusercontent.com/tt-a1i/archify/main/llms.txt
  ```

  Or install without prompts. Pass one agent, or repeat `--agent` for every switcher target (`cursor`, `codex`, `claude-code`, `opencode`, `github-copilot`, `devin`). `--copy` copies the skill instead of symlinking:

  Cursor only:

  ```bash
  npx -y skills@latest add https://archify.si --skill archify --skill archify-pr --agent cursor --global --copy --yes
  ```

  Or, only if you want all listed agents (on native Windows, install Devin separately without `--global`):

  ```bash
  npx -y skills@latest add https://archify.si --skill archify --skill archify-pr --agent cursor --agent codex --agent claude-code --agent opencode --agent github-copilot --agent devin --global --copy --yes
  ```

  The default install includes the `archify-pr` companion. It stays silent for docs, lockfiles, formatting and other small changes and offers a diagram only for material diffs while you prepare a PR. Add `[archify pr: on-demand]` to your agent's global rules file to disable those offers. To keep only `/archify`, remove the companion with `npx -y skills@latest remove archify-pr --agent cursor --global --yes` (omit `--global` for a project-only install). If you already have only `/archify`, add the companion with `npx -y skills@latest add https://archify.si --skill archify-pr --agent cursor --global --copy --yes`.

  More installation options and update-check details

  To try without installing:

  ```bash
  npx skills use tt-a1i/archify@archify --agent codex
  ```

  [DSH community opt-in](https://github.com/tt-a1i/archify/blob/main/integrations/deepseek-harness/README.md): `dsh plugin --profile web add @tt-a1i/archify-dsh@1.2.0`

  The [agent switcher](https://archify.si/start?agent=cursor&type=architecture) covers `cursor`, `codex`, `claude-code`, `opencode`, `github-copilot`, and `devin`.
---
