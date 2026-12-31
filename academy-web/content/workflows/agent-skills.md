---
name: addyosmani/agent-skills
kind: repo
url: 'https://github.com/addyosmani/agent-skills'
area: Agentic AI
addedOn: '2026-12-31'
description: Production-grade engineering skills for AI coding agents.
tags:
  - agent-skills
  - antigravity
  - claude-code
  - codex
  - cursor
whyUseful: |
  **128k stars** on GitHub, written mostly in JavaScript, MIT license, last updated 2026-12-30.

  Topics: `agent-skills`, `antigravity`, `claude-code`, `codex`, `cursor`, `skills`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Fastest path — any agent, one command.** The open [skills CLI](https://github.com/vercel-labs/skills) installs into 70+ agents (Claude Code, Cursor, Codex, Copilot, Cline, and more):

  ```bash
  npx skills add addyosmani/agent-skills            # install all 26 skills
  npx skills add addyosmani/agent-skills --list     # browse before installing
  ```

  Or grab individual skills:

  ```bash
  npx skills add addyosmani/agent-skills --skill code-review-and-quality   # five-axis review before merge
  npx skills add addyosmani/agent-skills --skill interview-me              # requirements interrogation, one question at a time
  npx skills add addyosmani/agent-skills --skill test-driven-development   # red-green-refactor, enforced
  ```

  Prefer a native integration? Pick your tool below.

  Claude Code (recommended)

  **Marketplace install:**

  ```
  /plugin marketplace add addyosmani/agent-skills
  /plugin install agent-skills@addy-agent-skills
  ```

  > **SSH errors?** The marketplace clones repos via SSH. If you don't have SSH keys set up on GitHub, either [add your SSH key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account) or use the full HTTPS URL to force HTTPS cloning during the marketplace-add step:
  > ```bash
  > /plugin marketplace add https://github.com/addyosmani/agent-skills.git
  > /plugin install agent-skills@addy-agent-skills
  > ```
  >
  > If `/plugin install` still fails with `git@github.com: Permission denied (publickey)` on Windows or macOS, the recommended workaround is to configure Git once to rewrite GitHub SSH URLs to HTTPS for subprocess clones:
  > ```bash
  > git config --global url."https://github.com/".insteadOf git@github.com:
  > ```

  **Local / development:**

  Full and current steps are in the [README](https://github.com/addyosmani/agent-skills#readme).
usage: |
  The [README](https://github.com/addyosmani/agent-skills#readme) shows how to use it, with examples.
---
