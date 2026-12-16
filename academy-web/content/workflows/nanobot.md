---
name: HKUDS/nanobot
kind: repo
url: 'https://github.com/HKUDS/nanobot'
area: Agentic AI
addedOn: '2026-12-16'
description: Your lightweight open-source personal agent.
tags:
  - agent-framework
  - ai-agent
  - ai-agents
  - chatbot
  - chatops
whyUseful: |
  **51k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-16.

  Topics: `agent-framework`, `ai-agent`, `ai-agents`, `chatbot`, `chatops`, `discord-bot`, `llm-agents`, `llms`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Requires **Python 3.11+** and a [cloud provider, OAuth subscription, or local model server](https://github.com/HKUDS/nanobot/blob/main/docs/providers.md). Packaged installs bundle both the WebUI and terminal UI—no frontend build step needed.

  > [!NOTE]
  > This README tracks `main`; the installers below install the latest stable release. For published release docs, visit [nanobot.wiki](https://nanobot.wiki/docs/latest/getting-started/nanobot-overview).

  **macOS / Linux**

  ```bash
  curl -fsSL https://raw.githubusercontent.com/HKUDS/nanobot/main/scripts/install.sh | sh
  ```

  **Windows PowerShell**

  ```powershell
  irm https://raw.githubusercontent.com/HKUDS/nanobot/main/scripts/install.ps1 | iex
  ```

  Preview the installer or inspect the scripts first

  ```bash
  **macOS / Linux**
  curl -fsSL https://raw.githubusercontent.com/HKUDS/nanobot/main/scripts/install.sh | sh -s -- --dry-run
  ```

  ```powershell
  **Windows PowerShell**
  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/HKUDS/nanobot/main/scripts/install.ps1))) --dry-run
  ```

  Or read [`scripts/install.sh`](https://github.com/HKUDS/nanobot/blob/main/scripts/install.sh) and [`scripts/install.ps1`](https://github.com/HKUDS/nanobot/blob/main/scripts/install.ps1) directly.

  Other install methods: uv, pip, or from source

  ```bash
  **uv**
  uv tool install nanobot-ai
  nanobot webui
  ```

  Full and current steps are in the [README](https://github.com/HKUDS/nanobot#readme).
usage: |
  If the installer already opened the WebUI, continue there. Otherwise run:

  ```bash
  nanobot webui
  ```

  1. Open **Settings → Models** and add a model preset (OpenRouter, Anthropic, OpenAI, Gemini, DeepSeek, Codex/Copilot OAuth, or local Ollama/vLLM/LM Studio).
  2. Pick a workspace folder and send your first message—or ask nanobot directly in chat to help connect a channel or tool.
  3. Group up to four topics in resizable panes, queue follow-ups mid-stream, and pull context across sessions with `@`.

  Terminal UI (TUI), remote SSH access, and background gateway

  **Terminal UI** (shares the same gateway and history as the WebUI):

  ```bash
  nanobot onboard --wizard
  nanobot                    # interactive TUI
  nanobot agent -m "Hello!"  # single-shot CLI
  ```

  **Remote server over SSH:**

  ```bash
  **On the server**
  nanobot webui --no-open

  **On your machine**
  ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 user@SERVER
  ```

  Open the complete login link printed on the server (including `#...`), or connect from an existing local WebUI via [Remote Instances](https://github.com/HKUDS/nanobot/blob/main/docs/guides/remote-instances.md).

  **Background gateway:**

  ```bash
  nanobot gateway --background
  nanobot gateway status | logs | restart | stop
  ```
---
