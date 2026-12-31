---
name: Gathin23/cleanyourtv
kind: repo
url: 'https://github.com/Gathin23/cleanyourtv'
area: Agentic AI
addedOn: '2026-12-31'
description: Debloat any Android or Google TV over Wi-Fi and get an Apple TV-style home.
tags:
  - adb
  - adblock
  - android-tv
  - android-tv-launcher
  - apple-tv
whyUseful: |
  **68k stars** on GitHub, written mostly in Python, last updated 2026-12-29.

  Topics: `adb`, `adblock`, `android-tv`, `android-tv-launcher`, `apple-tv`, `bloatware-removal`, `claude-code`, `debloat`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  | You have | Do this |
  |---|---|
  | **A computer** | Use the prompt with a coding assistant: the three steps below. |
  | **A computer, no coding assistant** | Run the three steps yourself: the commands are in [Doing it by hand](#doing-it-by-hand). |
  | **A phone or laptop, no coding assistant** | Pick one of the [community apps](https://cleanyour.tv/app): free, open-source apps built on these TV lists by independent developers. |

  The three steps below are written for a coding assistant: the computer needs to be on the same Wi-Fi as
  the TV, with a shell on it, plus Python 3, a JDK from 17 through 22, and Android SDK platform 34
  with build-tools 34 (the assistant builds the launcher there).
  Without an assistant, [Doing it by hand](#doing-it-by-hand)
  is the same job, run by you, and it has the install commands.

  Any of these work: Claude Code (on [0G Private Computer](https://pc.0g.ai/?utm_source=cleanyourtv&utm_medium=github&utm_campaign=readme) or an [Anthropic plan](https://claude.com/pricing)), [Codex](https://github.com/openai/codex), [Gemini CLI](https://github.com/google-gemini/gemini-cli), [Antigravity CLI](https://antigravity.google/product/antigravity-cli) or [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness).

  | Where | What to do |
  |---|---|
  | **1. On the TV** | Settings → Device Preferences → About → press OK on **Build** seven times → back → Developer options → **USB debugging** on. If you see a Network or ADB debugging toggle, turn that on too. On some Sony sets it's Settings → System → About → **Android TV OS build**, and Developer options shows only **ADB debugging**: turn that on. Keep the TV on. |
  | **2. On your computer** | Clone the repo and open that folder in your assistant (`git clone https://github.com/Gathin23/cleanyourtv`), then paste [`PROMPT.md`](https://github.com/Gathin23/cleanyourtv/blob/main/PROMPT.md) and fill in your TV model. |
  | **3. Follow along** | Accept "Allow USB debugging?" on the TV, then answer the checklist: which apps you use, the dock size and app order, whether to keep the voice assistant, Chromecast and updates. |

  Cloning matters: the assistant reuses this repo's `tools/disable.sh` and `launcher/build-and-install.sh`
  instead of writing its own, and that is where the backup, the Home guard and the restore record live.

  The assistant backs up, debloats, builds and installs the launcher, and checks each step with
  screenshots pulled from the TV. With this repo as context it takes about fifteen minutes.

  Full and current steps are in the [README](https://github.com/Gathin23/cleanyourtv#readme).
usage: |
  The [README](https://github.com/Gathin23/cleanyourtv#readme) shows how to use it, with examples.
---
