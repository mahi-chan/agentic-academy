---
name: Leonxlnx/taste-skill
kind: repo
url: 'https://github.com/Leonxlnx/taste-skill'
area: Agentic AI
addedOn: '2026-12-24'
description: 'Agent skills that give coding agents taste: art direction, reference images and a browser check instead of generic AI pages'
tags:
  - agent-skills
  - ai-agents
  - anti-slop
  - claude-code
  - codex
whyUseful: |
  **133k stars** on GitHub, written mostly in JavaScript, MIT license, last updated 2026-12-24.

  Topics: `agent-skills`, `ai-agents`, `anti-slop`, `claude-code`, `codex`, `cursor`, `design-system`, `frontend`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Run this in your project and choose your agent. For [Taste Copywriting](https://github.com/Leonxlnx/taste-skill/blob/main/skills/taste-copywriting/SKILL.md) alone, use `--skill taste-copywriting` instead.

  ```bash
  npx skills add https://github.com/Leonxlnx/taste-skill --skill "design-taste-frontend"
  ```

  That installs the skill with the [`npx skills`](https://github.com/vercel-labs/agent-skills) CLI.

  Claude Code plugin

  Run these inside Claude Code. The skill is namespaced under `taste-skill:`, so it does not collide with your other skills.

  ```
  /plugin marketplace add Leonxlnx/taste-skill
  /plugin install taste-skill@taste-skill
  ```

  `/plugin update` upgrades it later. On claude.ai, add the repository as a marketplace under **Customize > Plugins > Manage marketplaces** (`https://github.com/Leonxlnx/taste-skill`) and install taste-skill from it. The compact package excludes the full kit’s templates, asset library and hook.

  Codex plugin

  ```bash
  codex plugin marketplace add Leonxlnx/taste-skill
  codex plugin add taste-skill@taste-skill
  ```

  Start a new Codex session afterwards so the skill is loaded.

  Pi Agent

  Install the skill with Pi's package manager:

  Full and current steps are in the [README](https://github.com/Leonxlnx/taste-skill#readme).
usage: |
  The [README](https://github.com/Leonxlnx/taste-skill#readme) shows how to use it, with examples.
---
