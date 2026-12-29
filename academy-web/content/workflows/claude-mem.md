---
name: thedotmack/claude-mem
kind: repo
url: 'https://github.com/thedotmack/claude-mem'
area: Agentic AI
addedOn: '2026-12-29'
description: 'Persistent Context Across Sessions for Every Agent – Captures everything your agent does during sessions, compresses it with AI, and injects relevant context back into future sessions. Works with Claude Code, OpenClaw, Codex, Gemini, Hermes, Copilot, OpenCode + More'
tags:
  - ai
  - ai-agents
  - ai-memory
  - anthropic
  - artificial-intelligence
whyUseful: |
  **125k stars** on GitHub, written mostly in TypeScript, Apache-2.0 license, last updated 2026-12-29.

  Topics: `ai`, `ai-agents`, `ai-memory`, `anthropic`, `artificial-intelligence`, `chromadb`, `claude`, `claude-agent-sdk`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Installing for someone as an AI agent?** If the user is available, run `npx claude-mem install --setup browser` on their computer and keep it running. In an interactive terminal, they can enter a work email and an optional message, or press Enter to skip. An unattended terminal skips both prompts. The installer prepares the local runtime, then opens the browser for the user to choose agents, integrations, skills, model, and usage analytics. If the page doesn't open, give them the printed URL. If the user is away, run `npx claude-mem install --setup defer` to prepare the runtime and leave setup waiting for their first visit. Their next session shows them the link. Don't make their choices for them.

  ```bash
  npx claude-mem install
  ```

  The installer finds the agents on your machine and asks which ones to set up. Then just start working: observations stream in from your first prompt, and your second session in a project opens with memory from the first. (Copilot CLI, Goose, Roo Code, Warp, Zed and Amp get memory search only, so their sessions don't add to it.)

  Keep your memories on this computer, or [try Cloud Sync free for 30 days](https://cmem.ai/cloud-sync) to sync them across devices and see them in your private Work View. After your free trial it’s $12/month. Cancel anytime. Cloud Sync uses your current memory provider.

  Prefer to skip the sign-in? Pass an explicit `--provider` flag, set `CLAUDE_MEM_ONLINE_OPTIN=false`, or run in CI/non-interactive shells — the installer completes without any account interaction.

  Your memory lives in `~/.claude-mem` on your machine. Cloud sync is opt-in. Usage analytics are on by default, identified by a random install ID that is linked to your cmem.ai account only if you explicitly opt in; `npx claude-mem telemetry disable` turns them off ([what's collected](https://docs.claude-mem.ai/telemetry)). claude-mem also updates itself to the release its owner promotes, checking once a day. It waits until you are away, or installs anyway after a full day of busy time; set `CLAUDE_MEM_AUTO_UPDATE` to `false` in `~/.claude-mem/settings.json` to turn that off ([how it works](https://docs.claude-mem.ai/auto-update)).

  Or install from the plugin marketplace inside Claude Code:

  ```bash
  /plugin marketplace add thedotmack/claude-mem

  /plugin install claude-mem
  ```

  Restart Claude Code. Context from previous sessions will automatically appear in new sessions.

  > **Note:** Claude-Mem is also published on npm, but `npm install -g claude-mem` installs the **SDK/library only** — it does not register the plugin hooks or set up the worker service. Always install via `npx claude-mem install` or the `/plugin` commands above.

  **CC Switch**
  If you use [CC Switch](https://github.com/farion1231/cc-switch), run `npx claude-mem install` first, then add memory search from the [CC Switch guide](https://docs.claude-mem.ai/cc-switch-integration). The import adds the search server only. It does not record sessions.

  **Other agents**
  `npx claude-mem install` covers every supported agent. To set up one agent directly, pass `--ide`.

  **OpenCode** (1.3.4 or later, including OpenCode 2). Restart OpenCode after installing.

  ```bash
  npx claude-mem install --ide opencode
  ```

  **T3 Code** (Codex and Claude Code providers). The installer discovers T3 Code's enabled providers, registers native Claude-Mem plugins in their configured homes, and supports T3-managed Codex. Restart T3 Code, trust the provider's hooks when prompted, and start a new thread. See the [T3 Code integration guide](https://docs.claude-mem.ai/t3code-integration) for custom server settings, status, and removal.

  Full and current steps are in the [README](https://github.com/thedotmack/claude-mem#readme).
usage: |
  - **[Installation Guide](https://docs.claude-mem.ai/installation)** - Quick start & advanced installation
  - **[Usage Guide](https://docs.claude-mem.ai/usage/getting-started)** - How Claude-Mem works automatically
  - **[Search Tools](https://docs.claude-mem.ai/usage/search-tools)** - Query your project history with natural language
  - **[Cloud Sync](https://docs.claude-mem.ai/cloud-sync)** - Back up your memory to cmem.ai — no daemon, the worker syncs on write
    - Already on CMEM Pro (paid, trial or complimentary) or a TeamBrain seat, but this computer has no Pro settings yet? Choose Cloud Sync in setup: it connects through your plan and keeps your current memory provider.
---
