---
name: nextlevelbuilder/ui-ux-pro-max-skill
kind: tool
url: 'https://github.com/nextlevelbuilder/ui-ux-pro-max-skill'
area: Agentic AI
addedOn: '2026-12-18'
category: Terminal
pricing: 'Free, open source (MIT)'
description: An AI skill that provides design intelligence for building professional UI/UX across multiple platforms.
tags:
  - ai-skills
  - antigravity
  - claude
  - claude-code
  - codex
whyUseful: |
  **168k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-23.

  Topics: `ai-skills`, `antigravity`, `claude`, `claude-code`, `codex`, `command-line`, `copilot`, `cursor-ai`.

  Picked from the most-starred, recently active tools in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Using Claude Marketplace (Claude Code)**
  Install directly in Claude Code with two commands:

  ```
  /plugin marketplace add nextlevelbuilder/ui-ux-pro-max-skill
  /plugin install ui-ux-pro-max@ui-ux-pro-max-skill
  ```

  Agent-agnostic clients can use the same repo via `.agents/plugins/marketplace.json` (same `ui-ux-pro-max` plugin and source as the Claude marketplace).

  **Using GitHub CLI**
  Install the skill with the [GitHub CLI](https://cli.github.com/):

  ```bash
  gh skill install nextlevelbuilder/ui-ux-pro-max-skill .claude/skills/ui-ux-pro-max
  ```

  **Using CLI (Recommended)**
  ```bash
  **Install CLI globally**
  npm install -g ui-ux-pro-max-cli

  **Go to your project**
  cd /path/to/your/project

  **Install for your AI assistant**
  uipro init --ai claude      # Claude Code
  uipro init --ai cursor      # Cursor
  uipro init --ai windsurf    # Windsurf
  uipro init --ai antigravity # Antigravity
  uipro init --ai copilot     # GitHub Copilot
  uipro init --ai kiro        # Kiro
  uipro init --ai codex       # Codex CLI
  uipro init --ai qoder       # Qoder
  uipro init --ai roocode     # Roo Code
  uipro init --ai gemini      # Gemini CLI
  uipro init --ai trae        # Trae
  uipro init --ai opencode    # OpenCode
  uipro init --ai continue    # Continue
  uipro init --ai codebuddy   # CodeBuddy
  uipro init --ai droid       # Droid (Factory)
  uipro init --ai kilocode    # KiloCode
  uipro init --ai warp        # Warp
  uipro init --ai augment     # Augment
  uipro init --ai codewhale   # CodeWhale
  uipro init --ai zcode       # ZCode
  uipro init --ai kimi        # Kimi Code
  uipro init --ai minimax     # MiniMax Code
  uipro init --ai amazonq     # Amazon Q Developer
  uipro init --ai openclaw    # OpenClaw (.agents/skills/)
  uipro init --ai autoclaw    # AutoClaw (skills/ or ~/.openclaw-autoclaw/skills)
  uipro init --ai universal   # Universal / Agent Standard (.agents/skills/)
  uipro init --ai all         # All assistants
  ```

  Full and current steps are in the [README](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill#readme).
usage: |
  **Skill Mode (Auto-activate)**
  **Supported:** Claude Code, Cursor, Windsurf, Antigravity, Codex CLI, Continue, Gemini CLI, OpenCode, Qoder, CodeBuddy, Droid (Factory), KiloCode, Warp, Augment, CodeWhale, ZCode, Kimi Code, MiniMax Code, Amazon Q Developer, OpenClaw, GitHub Copilot

  The skill activates automatically when you request UI/UX work. Just chat naturally:

  ```
  Build a landing page for my SaaS product
  ```

  > **Trae**: Switch to **SOLO** mode first. The skill will activate for UI/UX requests.
  > **GitHub Copilot**: Discovers Agent Skills from `.github/skills/*/SKILL.md` (or `~/.copilot/skills/` globally). Workspace-level guidance is provided via `.github/copilot-instructions.md`.
  > **Antigravity**: Discovers Agent Skills from `.agents/skills/*/SKILL.md` (or `~/.agents/skills/` globally). Workspace-level guidance is provided via `AGENTS.md`.

  **Workflow Mode (Slash Command)**
  **Supported:** Kiro, Roo Code, KiloCode

  Use the slash command to invoke the skill:

  ```
  /ui-ux-pro-max Build a landing page for my SaaS product
  ```

  **Example Prompts**
  ```
  Build a landing page for my SaaS product

  Create a dashboard for healthcare analytics

  Design a portfolio website with dark mode

  Make a mobile app UI for e-commerce

  Build a fintech banking app with dark theme
  ```

  **Apply a theme to an existing app**
  After [installing the skill](#installation), open your app in your AI assistant and use a prompt like this. In Workflow Mode, prefix it with `/ui-ux-pro-max`.

  ```text
  Use the ui-ux-pro-max skill to retheme my existing React app.
  Target style: Minimalism & Swiss Style.
  First inspect the framework and styling-library versions, routes, components,
  styles, and existing theme tokens. Keep the current component structure,
  behavior, and business logic.
  Reuse and update the existing semantic tokens for colors, typography, spacing,
  radii, shadows, and interaction states; add missing tokens rather than creating
  a parallel theme system. Replace hard-coded styles one component at a time.
  Verify contrast, keyboard focus, responsive layouts, and all supported light/dark
  modes. Summarize changed files and any remaining hard-coded styles.
  ```
---
