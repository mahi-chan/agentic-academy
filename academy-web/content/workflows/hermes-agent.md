---
name: NousResearch/hermes-agent
kind: repo
url: 'https://github.com/NousResearch/hermes-agent'
area: AI
addedOn: '2026-12-20'
description: The agent that grows with you
tags:
  - ai
  - ai-agent
  - ai-agents
  - anthropic
  - chatgpt
whyUseful: |
  **276k stars** on GitHub, written mostly in Python, last updated 2026-12-23.

  Topics: `ai`, `ai-agent`, `ai-agents`, `anthropic`, `chatgpt`, `claude`, `claude-code`, `codex`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Hermes Desktop
      Use the app on macOS, Windows, or Linux.
      Download Desktop →
    
    
      Hermes CLI
      Work in a terminal, run scripts, or connect over SSH.
      Install the CLI →
    
    
      Hermes Mobile
      Continue a conversation on iPhone or Android.
      Get the app →
    

  **Hermes CLI**
  **Linux, macOS, WSL2**
  ```bash
  curl -fsSL https://hermesagent.com/install.sh | bash
  ```

  **Windows (native, PowerShell)**
  > **Heads up:** Native Windows runs Hermes without WSL — CLI, gateway, TUI, and tools all work natively. If you'd rather use WSL2, the Linux/macOS one-liner above works there too. Found a bug? Please [file issues](https://github.com/NousResearch/hermes-agent/issues).

  Run this in PowerShell:

  ```powershell
  iex (irm https://hermesagent.com/install.ps1)
  ```

  The source installer delegates Python 3.14, Node.js, npm, pnpm, ripgrep, FFmpeg,
  and Python dependencies to PM. If Git is absent, it stages the verified Git
  for Windows archive in Hermes' tool store. It does not replace your system Git.
  See [installation methods](https://hermesagent.com/docs/getting-started/installation)

  Full and current steps are in the [README](https://github.com/NousResearch/hermes-agent#readme).
usage: "```bash\nhermes              # Interactive CLI — start a conversation\nhermes model        # Choose your LLM provider and model\nhermes tools        # Configure which tools are enabled\nhermes config set   # Set individual config values\nhermes config get   # Print individual config values\nhermes gateway      # Start the messaging gateway (Telegram, Discord, etc.)\nhermes setup        # Run the full setup wizard (configures everything at once)\nhermes update       # Update to the latest version\nhermes doctor       # Diagnose any issues\n```\n\n\U0001F4D6 **[Full documentation →](https://hermesagent.com/docs/)**\n\n---\n"
---
