---
name: microsoft/TokenEconomizer
kind: repo
url: 'https://github.com/microsoft/TokenEconomizer'
area: AI
addedOn: '2026-12-20'
description: Experience-Driven Black-Box Cost Control for Coding Agents
tags:
  - agentic-ai
  - agentic-coding
  - ai-coding
  - ai-coding-assistant
  - anthropic
whyUseful: |
  **9.7k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-18.

  Topics: `agentic-ai`, `agentic-coding`, `ai-coding`, `ai-coding-assistant`, `anthropic`, `artificial-intelligence`, `claude-code`, `codex`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  You need one of these agents, signed in any way it supports, and Python 3.10 or newer on
  `PATH`. The plugin needs no API key of its own and never handles credentials, so any plan or
  login works.

  **Install**
  Run these commands in the folder where you want to keep the clone. Claude Code, Codex, the
  Copilot CLI and opencode run the plugin from the clone, so leave it in place. Then start the agent
  in one of your repositories.

  **Claude Code**

  ```sh
  git clone https://github.com/microsoft/TokenEconomizer.git
  claude plugin marketplace add "$PWD/TokenEconomizer"
  claude plugin install tokeneconomizer@tokeneconomizer
  ```

  Start `claude`, trust the folder (**Yes, I trust this folder**), and run
  `/tokeneconomizer:status`, allowing its script if asked. Once per machine, and again after Claude
  Code updates, run `/tokeneconomizer:toolprune refresh-catalog`.

  **Codex**

  ```sh
  git clone https://github.com/microsoft/TokenEconomizer.git
  codex plugin marketplace add "$PWD/TokenEconomizer"
  codex plugin add tokeneconomizer@tokeneconomizer
  ```

  Start `codex`, choose **Trust and continue** for the folder, then at **Hooks need review**
  choose **Trust all and continue**. The hooks take effect from your next Codex session, so quit
  (`/exit`), start `codex` again, and check with `$tokeneconomizer:status`.

  **GitHub Copilot in VS Code**

  See [VS Code setup](https://github.com/microsoft/TokenEconomizer/blob/main/plugin/README.md#github-copilot-in-vs-code) to install from the editor
  with the **Copilot** session target, without GitHub CLI or standalone Copilot CLI.

  **Copilot CLI**

  Full and current steps are in the [README](https://github.com/microsoft/TokenEconomizer#readme).
usage: |
  The [README](https://github.com/microsoft/TokenEconomizer#readme) shows how to use it, with examples.
---
