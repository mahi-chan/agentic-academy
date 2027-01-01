---
name: ComposioHQ/awesome-claude-skills
kind: tool
url: 'https://github.com/ComposioHQ/awesome-claude-skills'
area: Agentic AI
addedOn: '2027-01-01'
category: Developer tools
pricing: Free
description: 'A curated list of awesome Claude Skills, resources, and tools for customizing Claude AI workflows'
tags:
  - agent-skills
  - ai-agents
  - antigravity
  - automation
  - claude
whyUseful: |
  **83k stars** on GitHub, written mostly in Python, last updated 2026-09-18.

  Topics: `agent-skills`, `ai-agents`, `antigravity`, `automation`, `claude`, `claude-code`, `codex`, `composio`.

  Picked from the most-starred, recently active tools in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  The **connect-apps** plugin lets Claude perform real actions - send emails, create issues, post to Slack. It handles auth and connects to 1000+ apps using Composio under the hood.

  **1. Install the Plugin**
  ```bash
  claude --plugin-dir ./connect-apps-plugin
  ```

  **2. Run Setup**
  ```
  /connect-apps:setup
  ```

  Paste your API key when asked. (Get a free key at [dashboard.composio.dev](https://dashboard.composio.dev/login?utm_source=Github&utm_content=AwesomeSkills))

  **3. Restart & Try It**
  ```bash
  exit
  claude
  ```

  > **Want skills that do more than generate text?** Claude can send emails, create issues, post to Slack, and take actions across 1000+ apps. [See how →](https://github.com/ComposioHQ/awesome-claude-skills/blob/master/connect/)

  If you receive the email, Claude is now connected to 1000+ apps.

  **[See all supported apps →](https://composio.dev/toolkits)**

  ---

  Full and current steps are in the [README](https://github.com/ComposioHQ/awesome-claude-skills#readme).
usage: |
  ```
  /connect-apps:setup
  ```

  Paste your API key when asked. (Get a free key at [dashboard.composio.dev](https://dashboard.composio.dev/login?utm_source=Github&utm_content=AwesomeSkills))
---
