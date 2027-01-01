---
name: JuneYaooo/rea-video
kind: repo
url: 'https://github.com/JuneYaooo/rea-video'
area: Agentic AI
addedOn: '2027-01-01'
description: 'Reverse-engineer any video, shot by shot: filmed, AI-generated or coded, and how to remake it. Breakdowns in the open VIDEO.md format. 逆向一切视频，逐个镜头看是拍的、AI 生成的还是代码做的，再告诉你怎么复刻；拆解结果按 VIDEO.md 格式输出。'
tags:
  - agent-skills
  - ai-video
  - aigc-detection
  - claude-code
  - codex
whyUseful: |
  **23k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-30.

  Topics: `agent-skills`, `ai-video`, `aigc-detection`, `claude-code`, `codex`, `ffmpeg`, `prompt-engineering`, `remotion`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  rea-video is built for AI agents. In Claude Code, Codex or any agent that can run commands, say:

  ```text
  Install https://github.com/JuneYaooo/rea-video, then break down this video: /path/to/video.mp4
  ```

  The agent installs the CLI, learns the workflow and runs the whole thing. You need ffmpeg and Python 3.10+.

  You can also install rea-video as an agent plugin, which adds its skill to your agent:

  ```bash
  **Codex**
  codex plugin marketplace add JuneYaooo/rea-video
  codex plugin add rea-video@rea-video

  **Claude Code**
  claude plugin marketplace add JuneYaooo/rea-video
  claude plugin install rea-video@rea-video

  **Antigravity**
  npx skills add JuneYaooo/rea-video -g -a antigravity -y
  ```

  `.agents/plugins/marketplace.json` is the agent-agnostic marketplace entry. The agent still installs the CLI the first time it runs a breakdown.

  Breakdowns are fully upgraded. Each one gives you two outputs:

  - **Report** (`report.html` / PDF), for you: more reader-friendly, with a clearer structure, easier to learn from and to understand how the video was made and how to remake it.
  - **[VIDEO.md](https://videomd.github.io/videomd/)**, for your AI: layered, so the AI reads only what a question needs and uses fewer tokens.

  You can also hook up a video-capable model (Gemini or Doubao both work) by giving the agent its endpoint and key. That makes the live/AI/3D calls more accurate and adds a reverse-engineered prompt for every shot. It works fine without one; if your agent can see images, it checks the uncertain shots itself.

  Not sure which model to pick? [ReaVideo Bench](https://reavideobench.org) has GPT, Gemini and Claude break down the same 17 videos and scores them by video type and by skill. It's a first pilot: the reference answers were written by AI and haven't been reviewed by a human.

  > Reports are written in whichever language you ask in (Chinese or English). The example reports below are in English.

  Full and current steps are in the [README](https://github.com/JuneYaooo/rea-video#readme).
usage: |
  The sample videos in `docs/cases/videos/` are re-compressed to keep the repo small, which strips the TikTok / Douyin platform tags. So if you run them yourself, you'll get different results from the reports below, especially without a vision model. To reproduce them, use the original downloads from the platform.

  Mixed-media clip · 19 s · 10 shots
  AI characters talking + code-built UI + 8 s of real screen recording. The 5 dialogue shots are broken up by UI segments but share one set, so a single generation covers all of them.
  Video · Report

  3D explainer · 67 s · 21 shots
  All 3D, AI narration. You can do it in 10 video generations, or have an LLM write Blender / Three.js code.
  Video · Report

  Product promo · 70 s · 12 shots
  83% code-driven motion graphics, 12% screen recording. No video model needed; one Remotion project does it.
  Video · Report

  AI music video · 165 s · 86 shots
  Correctly flags the song as AI-generated (it was made with Suno). The vision model called some shots "live-action drama"; the agent spotted fake Chinese characters on a scroll and ruled them AI.
  Video · Report

  Live-action unboxing · 72 s · 29 shots
  All real footage: an overhead phone rig, one rug, one camera position, no voice-over, room sound plus library BGM. After platform transcoding, the offline tools called 35% of it AI; after agent review it came out 97% live-action.
  Video · Report
---
