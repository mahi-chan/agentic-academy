---
name: OpenHands/OpenHands
kind: tool
url: 'https://github.com/OpenHands/OpenHands'
area: AI
addedOn: '2026-12-24'
category: Developer tools
pricing: 'Free, open source (MIT)'
description: "\U0001F64C OpenHands: AI-Driven Development"
tags:
  - agent
  - artificial-intelligence
  - chatgpt
  - claude-ai
  - cli
whyUseful: |
  **96k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-24.

  Topics: `agent`, `artificial-intelligence`, `chatgpt`, `claude-ai`, `cli`, `developer-tools`, `gpt`, `llm`.

  Picked from the most-starred, recently active tools in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  You can install OpenHands to run agents on any machine: on your laptop, on a dedicated computer like a Mac Mini,
  or on a server in the cloud.

  The most powerful way to run OpenHands is on a server in the cloud. This allows your agents to continue running
  even when your laptop is shut, and makes it easier to trigger your agents through third-party services
  like Slack, GitHub, and Datadog. See [SELF_HOSTING.md](https://github.com/OpenHands/OpenHands/blob/main/docs/SELF_HOSTING.md) for details, especially with respect to security hardening.

  Notably, you can run the backend in _multiple different environments_, and switch between
  them from the same Agent Canvas frontend. E.g. you can share an Agent Server with your team for agents doing
  code review and dependency updates, then have your personal agents running on your laptop.

  **Option 1: Without a Sandbox**
  > [!WARNING]
  > This runs the agent-server directly on the machine you're installing on — the agent will have full access to your filesystem!

  **Prerequisites**: [Node.js](https://nodejs.org/) 24 or later, `uv`

  ```sh
  npm install -g @openhands/agent-canvas
  agent-canvas
  ```

  The `agent-canvas` command starts the full local stack by default. You can also split it when you want to run pieces separately:

  ```sh
  agent-canvas --frontend-only  # static frontend + ingress only
  agent-canvas --backend-only   # agent server + automation backend + ingress only
  ```

  When the startup summary shows `Main UI: http://localhost:8000/`, open [http://localhost:8000](https://localhost:8000).

  **Windows (PowerShell):** the same commands work on Windows; see [README.windows.md](https://github.com/OpenHands/OpenHands/blob/main/README.windows.md#option-1-without-a-docker-sandbox-windows-powershell) for the PowerShell prerequisites and first-run notes.

  **Option 2: With a Docker Sandbox**
  Install Docker Desktop on macOS/Windows, or Docker Engine/Docker Desktop on Linux.
  Windows users can follow the [PowerShell quickstart](https://github.com/OpenHands/OpenHands/blob/main/README.windows.md).

  The steps below are for macOS and Linux. A named Docker volume stores settings,
  secrets, and conversations; projects are mounted at `/projects`.

  Full and current steps are in the [README](https://github.com/OpenHands/OpenHands#readme).
usage: |
  The [README](https://github.com/OpenHands/OpenHands#readme) shows how to use it, with examples.
---
