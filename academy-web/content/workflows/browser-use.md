---
name: browser-use/browser-use
kind: repo
url: 'https://github.com/browser-use/browser-use'
area: Agentic AI
addedOn: '2026-12-28'
description: Stealth browser infrastructure for AI agents.
tags:
  - ai-agents
  - ai-tools
  - browser-agent
  - browser-automation
  - browser-infrastructure
whyUseful: |
  **125k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-28.

  Topics: `ai-agents`, `ai-tools`, `browser-agent`, `browser-automation`, `browser-infrastructure`, `browser-use`, `cdp`, `cloud-browser`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Path 1: Fully Hosted Cloud**
  Scale browser automation with our hosted agent, stealth browsers, and infrastructure for profiles, recordings, and data policies.

  [Get started with the API ↗](https://docs.browser-use.com/cloud/agent/quickstart)

  New Google, GitHub, Microsoft, or Apple signups get a one-time **$1 cloud credit**.

  SDK: `browser-use-sdk` on PyPI and npm. The npm package `browser-use` is an unofficial port, not ours.

  **Path 2: CLI**
  Paste this prompt into Claude Code, Codex, Hermes, OpenClaw, or your favorite agent.

  ```text
  Install browser-use with `uv tool install browser-use==1.0.12`, run `browser-use skill install` to register the skill, and connect it to my browser. If setup or connection fails, run `browser-use --doctor` and follow its output and the error message.
  ```

  MCP instead of a shell: `browser-use --cli-mcp` serves four tools (`browser_exec`, `browser_screenshot`, `browser_login`, `browser_feedback`). `browser_exec` runs the same Python and drives the Chrome you have open, with your logins, or its own temporary Chromium when it cannot use yours. `--mcp` is the same server, except after a 0.x setup: then it keeps to its own Chromium. [MCP docs](https://docs.browser-use.com/open-source/mcp)

  **Path 3: Python Library**
  > **browser-use 1.0.** The agent writes Python against raw CDP in a persistent REPL, on [Pydantic AI](https://ai.pydantic.dev). Coming from 0.x? Read [MIGRATING.md](https://github.com/browser-use/browser-use/blob/main/MIGRATING.md).

  Python 3.11 or newer. Get an API key at [Browser Use Cloud](https://cloud.browser-use.com/new-api-key?utm_source=github&utm_medium=readme-quickstart-api-key), then install with uv, or pip in a venv:

  ```bash
  uv init --python 3.12 my-agent && cd my-agent
  uv add 'browser-use==1.0.12'
  uv run browser-use login             # sign in once; the key is saved (over SSH: --device-code)
  ```

  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install 'browser-use==1.0.12'
  browser-use login
  ```

  Full and current steps are in the [README](https://github.com/browser-use/browser-use#readme).
usage: |
  The [README](https://github.com/browser-use/browser-use#readme) shows how to use it, with examples.
---
