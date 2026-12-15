---
name: ollama/ollama
kind: repo
url: 'https://github.com/ollama/ollama'
area: AI
addedOn: '2026-12-15'
description: 'Runs open models such as Qwen, Gemma, DeepSeek and gpt-oss locally with one command.'
tags:
  - local-llm
  - inference
whyUseful: |
  Useful for private data, offline work and cheap experiments: you get a local model and a local API
  that many agents and apps can connect to, with no cloud account.
setup: |
  ```bash
  # Linux and macOS
  curl -fsSL https://ollama.com/install.sh | sh
  ```

  ```powershell
  # Windows (PowerShell)
  irm https://ollama.com/install.ps1 | iex
  ```
usage: |
  ```bash
  ollama            # choose a model or connect Ollama to an app or agent
  ollama run gemma4 # chat with a model in the terminal
  ```

  Browse other models at the Ollama library and pick one that fits your RAM or VRAM.
---
