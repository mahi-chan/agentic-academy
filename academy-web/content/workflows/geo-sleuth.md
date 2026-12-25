---
name: Oldcircle/geo-sleuth
kind: repo
url: 'https://github.com/Oldcircle/geo-sleuth'
area: AI
addedOn: '2026-12-25'
description: 'An agent skill that finds where a photo was taken — OpenStreetMap geometry, elevation skylines, satellite imagery and street view — and shows its work. Works with Claude Code, Codex, Cursor, Gemini CLI, OpenCode and GitHub Copilot.'
tags:
  - agent-skills
  - ai-agents
  - claude-code
  - codex
  - computer-vision
whyUseful: |
  **9k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-02.

  Topics: `agent-skills`, `ai-agents`, `claude-code`, `codex`, `computer-vision`, `cursor`, `gemini-cli`, `geoguessr`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  npx skills add Oldcircle/geo-sleuth
  ```

  Pick your agents when prompted. For DeepSeek Harness, use the [shared-directory install command](#deepseek-harness). Then hand your agent a photo and say:

  > find where this photo was taken

  On first use, ask the agent to run `doctor.py` from the installed skill’s `scripts/` folder and address any failed checks (see [Requirements and setup](#requirements-and-setup)). That is the whole interface. The agent reads `SKILL.md`, runs the scripts, and comes back with the camera position, the direction it was facing and a satellite evidence image. Prefer to copy the folder yourself? See [Installation](#installation).

  Full and current steps are in the [README](https://github.com/Oldcircle/geo-sleuth#readme).
usage: |
  The [README](https://github.com/Oldcircle/geo-sleuth#readme) shows how to use it, with examples.
---
