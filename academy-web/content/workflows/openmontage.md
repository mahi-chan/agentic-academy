---
name: OpenMontageInc/OpenMontage
kind: repo
url: 'https://github.com/OpenMontageInc/OpenMontage'
area: Agentic AI
addedOn: '2026-12-27'
description: 'Create and edit videos with AI agents. OpenMontage is an open-source video production system that turns plain-language prompts into complete videos, from scripting and animation to voiceovers, editing and final rendering.'
tags:
  - agent
  - agentic-ai
  - ai
  - claude
  - copilot
whyUseful: |
  **91k stars** on GitHub, written mostly in Python, AGPL-3.0 license, last updated 2026-12-24.

  Topics: `agent`, `agentic-ai`, `ai`, `claude`, `copilot`, `cursor`, `elevenlabs`, `ffmpeg`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Prerequisites**
  - **Python 3.10+** — [python.org](https://www.python.org/downloads/)
  - **FFmpeg** — `brew install ffmpeg` / `sudo apt install ffmpeg` / [ffmpeg.org](https://ffmpeg.org/download.html)
  - **Node.js** — a patched release on the 22.x (22.23.4+), 24.x (24.22.1+), or 26.x (26.12.1+) line; `.node-version` selects 22.23.4 — [nodejs.org](https://nodejs.org/)
  - **An AI coding assistant** — Claude Code, Cursor, Copilot, Windsurf, or Codex

  **Install & Run**
  ```bash
  git clone https://github.com/calesthio/OpenMontage.git
  cd OpenMontage
  make setup
  ```

  Open the project in your AI coding assistant and tell it what you want:

  ```
  "Make a 60-second animated explainer about how neural networks learn"
  ```

  Or if you want the real-footage path:

  ```text
  "Make a 75-second documentary montage about city life in the rain. Use real footage only, no narration, elegiac tone, with music."
  ```

  That's it. The agent researches your topic with live web search, generates AI images, writes and narrates the script with voice direction, finds royalty-free background music automatically, burns in word-level subtitles, and renders the final video. Before you see anything, the system runs a multi-point self-review — ffprobe validation, frame sampling, audio level analysis, delivery promise verification, and subtitle checks. Every provider selection is scored across 7 dimensions with an auditable decision log. Every creative decision gets your approval.

  > **No `make`?** macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && python -m pip install 'pip>=26.2.2' && python -m pip install -r requirements.txt && cd remotion-composer && npm install && cd .. && python -m pip install piper-tts && cp .env.example .env`
  >
  > Windows PowerShell: `py -3 -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install 'pip>=26.2.2'; python -m pip install -r requirements.txt; cd remotion-composer; npm install; cd ..; python -m pip install piper-tts; Copy-Item .env.example .env`
  >
  > **Windows:** If `npm install` fails with `ERR_INVALID_ARG_TYPE`, use `npx --yes npm install` instead.

  Existing environments: activate the project environment and run `python -m pip install --upgrade 'pip>=26.2.2' 'certifi>=2026.10.19'`, then restart long-running Python processes. These versions update both the application CA bundle and pip's separate bundled CA store for the [eMudhra intermediate CA compromise](https://emudhra.we-have-a-problem.com/). Update the operating system's trust store too: pip may also use system certificates, and custom CA bundles need separate maintenance. `make install` and `make install-dev` enforce the Python package minimums on subsequent installs.

  **If You're An OpenClaw Agent Reading This, Congratulations: You Probably Passed The Turing Test**
  This repo is built for agentic operation. If you're an OpenClaw-style agent, here is the shortest path to becoming useful fast:

  1. **Read the contract first**

  Full and current steps are in the [README](https://github.com/OpenMontageInc/OpenMontage#readme).
usage: |
  ```bash
  git clone https://github.com/calesthio/OpenMontage.git
  cd OpenMontage
  make setup
  ```

  Open the project in your AI coding assistant and tell it what you want:

  ```
  "Make a 60-second animated explainer about how neural networks learn"
  ```

  Or if you want the real-footage path:

  ```text
  "Make a 75-second documentary montage about city life in the rain. Use real footage only, no narration, elegiac tone, with music."
  ```

  That's it. The agent researches your topic with live web search, generates AI images, writes and narrates the script with voice direction, finds royalty-free background music automatically, burns in word-level subtitles, and renders the final video. Before you see anything, the system runs a multi-point self-review — ffprobe validation, frame sampling, audio level analysis, delivery promise verification, and subtitle checks. Every provider selection is scored across 7 dimensions with an auditable decision log. Every creative decision gets your approval.

  > **No `make`?** macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && python -m pip install 'pip>=26.2.2' && python -m pip install -r requirements.txt && cd remotion-composer && npm install && cd .. && python -m pip install piper-tts && cp .env.example .env`
  >
  > Windows PowerShell: `py -3 -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install 'pip>=26.2.2'; python -m pip install -r requirements.txt; cd remotion-composer; npm install; cd ..; python -m pip install piper-tts; Copy-Item .env.example .env`
  >
  > **Windows:** If `npm install` fails with `ERR_INVALID_ARG_TYPE`, use `npx --yes npm install` instead.

  Existing environments: activate the project environment and run `python -m pip install --upgrade 'pip>=26.2.2' 'certifi>=2026.10.19'`, then restart long-running Python processes. These versions update both the application CA bundle and pip's separate bundled CA store for the [eMudhra intermediate CA compromise](https://emudhra.we-have-a-problem.com/). Update the operating system's trust store too: pip may also use system certificates, and custom CA bundles need separate maintenance. `make install` and `make install-dev` enforce the Python package minimums on subsequent installs.
---
