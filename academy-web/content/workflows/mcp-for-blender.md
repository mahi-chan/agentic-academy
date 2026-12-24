---
name: ahujasid/mcp-for-blender
kind: repo
url: 'https://github.com/ahujasid/mcp-for-blender'
area: Agentic AI
addedOn: '2026-12-24'
description: Community plugin to control Blender 3D with any LLM of your choice. Not affiliated with the official Blender Foundation.
tags:
  - 3d-modeling
  - ai
  - blender
  - blender-addon
  - blender-mcp
whyUseful: |
  **41k stars** on GitHub, written mostly in Python, GPL-3.0 license, last updated 2026-12-21.

  Topics: `3d-modeling`, `ai`, `blender`, `blender-addon`, `blender-mcp`, `claude`, `generative-ai`, `llm`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  > **Note:** the PyPI package `blender-mcp` is now **`mcp-for-blender`**. Existing setups
  > keep working — `uvx blender-mcp` still runs the server and **no config change is
  > required**. New installs should use `mcp-for-blender`.
  > [What changed and why](https://github.com/ahujasid/mcp-for-blender/issues/366)

  **One command** sets up your AI apps and the Blender addon:

  **macOS / Linux**

  ```bash
  curl -LsSf https://www.mcp-for-blender.com/install.sh | sh
  ```

  **Windows** (PowerShell)

  ```powershell
  irm https://www.mcp-for-blender.com/install.ps1 | iex
  ```

  From Command Prompt instead: `powershell -c "irm https://www.mcp-for-blender.com/install.ps1 | iex"`

  Prefer not to run a script, or Windows Defender blocked it? Install uv with winget, open a new terminal, then run setup:

  ```powershell
  winget install --id=astral-sh.uv -e
  uvx mcp-for-blender setup
  ```

  Already have uv? Run `uvx mcp-for-blender setup` instead.

  It installs [uv](https://docs.astral.sh/uv/) if needed, finds the MCP clients on your machine (Claude Desktop, Claude Code, Codex, Cursor, VS Code, Devin Desktop/Windsurf, OpenCode, Antigravity), and lets you pick which to set up. Then it installs the Blender addon and enables it. Your existing config is kept: it only adds a `blender` entry and saves a `.bak` of each file it changes.

  Then **fully quit and reopen your AI app** (on Windows, quit it from the system tray), open Blender, and ask it to build something. The addon starts its server when Blender opens.

  Manual setup, in case the automatic setup doesn't work

  Three steps: install `uv`, point your MCP client at the server, install the Blender addon.

  Full and current steps are in the [README](https://github.com/ahujasid/mcp-for-blender#readme).
usage: |
  You can run the MCP server in a container instead of installing it. Blender itself still runs on your machine — the container only hosts the MCP server, which connects out to the Blender addon.

  Build the image from the repo root:

  ```bash
  docker build -t mcp-for-blender .
  ```

  Then point your MCP client at it (the `-i` flag is required — the server talks to the client over stdin/stdout):

  ```json
  {
      "mcpServers": {
          "blender": {
              "command": "docker",
              "args": ["run", "-i", "--rm", "mcp-for-blender"]
          }
      }
  }
  ```

  The image defaults to `BLENDER_HOST=host.docker.internal`, which reaches the host's Blender out of the box with Docker Desktop on **macOS and Windows**.

  On **Linux**, `host.docker.internal` doesn't exist and the addon only listens on `localhost`, so use host networking instead:

  ```json
  {
      "mcpServers": {
          "blender": {
              "command": "docker",
              "args": ["run", "-i", "--rm", "--network=host", "-e", "BLENDER_HOST=localhost", "mcp-for-blender"]
          }
      }
  }
  ```

  To enable [safe mode](#safe-mode) in the container, add `"-e", "BLENDER_MCP_SAFE_MODE=1"` to `args`.
---
