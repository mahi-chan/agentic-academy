---
name: heygen-com/hyperframes
kind: repo
url: 'https://github.com/heygen-com/hyperframes'
area: Agentic AI
addedOn: '2026-12-30'
description: 'Open-source AI video editor: edit your footage, create and remake any video with Claude Code, Codex or HyperFrames Studio app. Write HTML, render MP4. By HeyGen.'
tags:
  - agent-skills
  - ai
  - ai-agents
  - ai-video
  - ai-video-editor
whyUseful: |
  **117k stars** on GitHub, written mostly in TypeScript, Apache-2.0 license, last updated 2026-12-30.

  Topics: `agent-skills`, `ai`, `ai-agents`, `ai-video`, `ai-video-editor`, `animation`, `claude-code`, `ffmpeg`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Using Claude Code, Codex, Cursor, or another coding agent? Install the skills once, then ask your agent to make a video.

  **Give your coding agent the skills (recommended)**
  ```bash
  npx skills add heygen-com/hyperframes     # pick "Core Skills" in the picker
  **or, with no picker (scripts, CI):**
  npx hyperframes skills update
  ```

  Then try: _Using `/hyperframes`, create a 10-second product intro with a fade-in title, a background video, and subtle background music._

  **Agent skills marketplace**
  Primary entry: [`.agents/plugins/marketplace.json`](https://github.com/heygen-com/hyperframes/blob/main/agents/plugins/marketplace.json). Point any agent that reads that file at this repo, then install `hyperframes@hyperframes`. Claude Code and Codex manifests are included for those agents; they are not required for the generic marketplace path.

  ```bash
  **Agents that use .agents/plugins/marketplace.json:**
  **add heygen-com/hyperframes as a marketplace, then install hyperframes@hyperframes**
  **Claude Code**
  claude plugin marketplace add heygen-com/hyperframes
  claude plugin install hyperframes@hyperframes

  **Codex**
  codex plugin marketplace add heygen-com/hyperframes
  codex plugin add hyperframes@hyperframes
  ```

  Cursor, Gemini CLI, Copilot, and updates: see the [plugin guide](https://hyperframes.heygen.com/guides/plugins?utm_source=github&utm_medium=readme).

  **By hand, with the CLI**
  ```bash
  npx hyperframes init my-video
  cd my-video
  npx hyperframes preview      # live preview in the browser
  npx hyperframes render       # render to MP4
  ```

  Requirements: Node.js 22.19+ and FFmpeg. Render in the cloud with `hyperframes cloud render`, or on your own [AWS Lambda](https://hyperframes.heygen.com/deploy/aws-lambda?utm_source=github&utm_medium=readme).

  Full and current steps are in the [README](https://github.com/heygen-com/hyperframes#readme).
usage: |
  The [README](https://github.com/heygen-com/hyperframes#readme) shows how to use it, with examples.
---
