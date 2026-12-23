---
name: garrytan/gstack
kind: repo
url: 'https://github.com/garrytan/gstack'
area: Agentic AI
addedOn: '2026-12-23'
description: 'Ship agent-written code you can trust: review, QA, a destructive-command guard and PRs that carry their own evidence, for Claude Code and other coding agents.'
tags:
  - agent-skills
  - ai-agents
  - claude-code
  - code-review
  - codex
whyUseful: |
  **146k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-23.

  Topics: `agent-skills`, `ai-agents`, `claude-code`, `code-review`, `codex`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **In [Capy](https://capy.ai):** open a new thread and say:

  ```text
  Install gstack from https://github.com/garrytan/gstack
  ```

  **In [Claude Code](https://docs.anthropic.com/en/docs/claude-code) or Codex CLI:** open your agent and say:

  ```text
  Install gstack from https://github.com/garrytan/gstack
  ```

  Needs [Git](https://git-scm.com/) and [Bun](https://bun.sh/), plus [Node.js](https://nodejs.org/) on Windows (optional [Aside](https://aside.com) browser on macOS). [Install details](https://github.com/garrytan/gstack/blob/main/docs/install.md) · [Other agents](https://github.com/garrytan/gstack/blob/main/docs/hosts.md) · [Capy factory](https://github.com/garrytan/gstack/blob/main/capy/README.md) · [Uninstall](https://github.com/garrytan/gstack/blob/main/docs/uninstall.md).

  Manual install, options, and what setup changes

  **For AI agents running `Install gstack from https://github.com/garrytan/gstack`:**
  - **Capy:** run `git clone --single-branch --depth 1 https://github.com/garrytan/gstack.git /tmp/gstack-bootstrap && bash /tmp/gstack-bootstrap/capy/bootstrap.sh` (non-interactive; auto-detects Drive, installs `capy/skill/gstack/` without overwriting `preferences.yaml`, writes a safe ask-before-merge `AGENTS.md` loader, and verifies `gstack: ok`).
  - **Claude Code:** run `git clone --single-branch --depth 1 https://github.com/garrytan/gstack.git ~/.claude/skills/gstack && cd ~/.claude/skills/gstack && ./setup` (pass `--yes` in non-interactive shells if Bun is missing or below 1.3.3).
  - **OpenAI Codex CLI:** run `git clone --single-branch --depth 1 https://github.com/garrytan/gstack.git ~/gstack && cd ~/gstack && ./setup --host codex` (or `~/.claude/skills/gstack/setup --host codex` if already installed for Claude Code), then invoke skills with `$` mentions such as `$review`, `$gstack-ship`, and `$office-hours`.

  **Requirements:** [Git](https://git-scm.com/) and [Bun](https://bun.sh/) v1.4.2+ (plus [Node.js](https://nodejs.org/) on Windows). Setup refuses Bun older than 1.3.3 and auto-installs a pinned, checksum-verified build if missing or below 1.3.3 when you pass `--yes`, set `GSTACK_INSTALL_BUN=1`, or confirm its interactive prompt.

  **Claude Code (manual shell or plugin):**

  ```bash
  git clone --single-branch --depth 1 https://github.com/garrytan/gstack.git ~/.claude/skills/gstack && cd ~/.claude/skills/gstack && ./setup
  ```

  Or add the [Claude Code plugin](https://github.com/garrytan/gstack/blob/main/docs/claude-plugin.md) with `/plugin marketplace add garrytan/gstack` and `/plugin install gstack@gstack` (or `/plugin install gstack --marketplace garrytan/gstack` on Claude Code 2.1.275+), then run `/gstack:gstack-setup` inside Claude Code to clone gstack and build its compiled tools.

  **OpenAI Codex CLI (full support):**

  ```bash
  git clone --single-branch --depth 1 https://github.com/garrytan/gstack.git ~/gstack && cd ~/gstack && ./setup --host codex
  ```

  Already installed for Claude Code? Run `~/.claude/skills/gstack/setup --host codex` instead. Other agents live in [docs/hosts.md](https://github.com/garrytan/gstack/blob/main/docs/hosts.md).

  Full and current steps are in the [README](https://github.com/garrytan/gstack#readme).
usage: |
  In [Capy](https://capy.ai), [`/captain`](https://github.com/garrytan/gstack/blob/main/crew/docs/captain.md) runs a coordinator thread that directs parallel crews of agent threads and lands verified PRs in batched releases ([setup](https://github.com/garrytan/gstack/blob/main/crew/docs/recommended-harness.md)). Without Capy, run local Claude Code or Codex CLI worktrees via `crew/bin/gstack-crew` ([Captain without Capy (local worktrees)](https://github.com/garrytan/gstack/blob/main/docs/captain-without-capy.md)).

  - **Audited four-week factory scorecard (Nov 7 – Dec 5, 2026): 4,552 all-org merged PRs across 10–14 active repos, 5 genuine production reverts (0.11%), 1.88h median open-to-merge.** Separating cohorts after hand-reading all 8 revert commits: Capy-linked agent PRs accounted for 3,703 PRs (81.3%) with 1 genuine revert (0.03%), a 1.71h four-week median open-to-merge (1.42h latest week), and $147,832 list-price attributed spend ($30.68 median / $39.92 mean per PR); the 2,629 Capy-linked PRs with a recorded `/gstack-ship` run had 1 genuine revert (0.04%). Caveats: strictly observational internal factory telemetry with no non-gstack control (cannot claim causal lift), reverts measure rolled-back merges rather than bugs fixed forward, and attributed spend excludes Captain coordination threads and standalone eval runs ([four-week factory audit](https://github.com/garrytan/gstack/blob/main/docs/research/2026-12-four-week-factory-audit.md)).
  - **October 2026 measurement on Capy crews: 3.0x the PRs, issues fixed in a median 2.4 days.** Between October 15 and October 28, 2026, after a coordinator thread began directing parallel crews of agent threads on gstack, this repo merged 197 PRs, against 65 in the prior 14 days (October 1–14, 2026); the 52 issues closed by a PR in that window were fixed in a median 2.4 days. Caveats: agents wrote PRs in both windows (57 of 65 before), so this measures a workflow change rather than agents against no agents, and the median PR shrank from 1,292 changed lines to 422, so it is 3x the PRs, not 3x the code ([the full October measurement](https://github.com/garrytan/gstack/blob/main/capy/README.md)).

  Real 18-PR release
---
