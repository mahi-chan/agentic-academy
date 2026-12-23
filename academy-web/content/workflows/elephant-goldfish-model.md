---
name: google/elephant-goldfish-model
kind: repo
url: 'https://github.com/google/elephant-goldfish-model'
area: AI
addedOn: '2026-12-19'
description: Open-source plugin for designing and reviewing software with agents
tags:
  - agent-skills
  - ai-agents
  - antigravity
  - claude-code
  - claude-code-plugin
whyUseful: |
  **28k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-22.

  Topics: `agent-skills`, `ai-agents`, `antigravity`, `claude-code`, `claude-code-plugin`, `claude-skills`, `codex`, `codex-plugin`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  Choose your coding agent. Install the complete plugin so its skills can read the reviewer prompts and document standards. This quickstart covers the common hosts. The [install guide](https://github.com/google/elephant-goldfish-model/blob/main/docs/harnesses.md#install) lists every host, its full commands, and its known limits.

  **ChatGPT (web or desktop) and Codex desktop**
  Open the [EGM plugin page](https://chatgpt.com/plugins/plugins_6aeb90f47ec88191a3c107e01d3eb357) and select **Install**.

  **Antigravity CLI**
  ```sh
  agy plugin install https://github.com/google/elephant-goldfish-model
  ```

  For the **Antigravity App** and **Antigravity for IDEs** (Visual Studio Code extension), run `/plugin` or see the [install guide](https://github.com/google/elephant-goldfish-model/blob/main/docs/harnesses.md#antigravity-app-and-antigravity-for-ides).

  **Claude Code**
  ```sh
  claude plugin marketplace add google/elephant-goldfish-model
  claude plugin install egm@egm
  ```

  **Codex CLI**
  ```sh
  codex plugin marketplace add google/elephant-goldfish-model
  codex plugin add egm@egm
  ```

  Start a new session after installation. For **Claude Cowork**, **ChatGPT Work**, omp, Muse, and other hosts, and for what each host does not support yet, see the [install guide](https://github.com/google/elephant-goldfish-model/blob/main/docs/harnesses.md#install).

  Then choose a starting point:

  - **You have a design document, README, or PR plan:** [review it against the code](#try-a-60-second-review-on-existing-code).
  - **You have an idea and no document yet:** [write your first design](#try-your-first-design).

  Full and current steps are in the [README](https://github.com/google/elephant-goldfish-model#readme).
usage: |
  The [README](https://github.com/google/elephant-goldfish-model#readme) shows how to use it, with examples.
---
