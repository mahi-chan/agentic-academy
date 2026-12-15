---
name: zoxide
kind: tool
url: 'https://github.com/ajeetdsouza/zoxide'
area: CSE
addedOn: '2026-12-15'
category: Terminal
pricing: 'Free, open source (MIT)'
description: 'A smarter cd command that remembers the directories you use most, so you can jump to a deep project folder by typing a fragment of its name.'
tags:
  - terminal
  - shell
whyUseful: |
  Jumping between deep project folders becomes a two-word command, which adds up quickly if you move between several repositories and data folders every day.
setup: |
  1. Install:

     ```bash
     curl -sSfL https://raw.githubusercontent.com/ajeetdsouza/zoxide/main/install.sh | sh   # Linux, macOS, WSL
     brew install zoxide        # macOS
     apt install zoxide         # Debian and Ubuntu
     cargo install zoxide --locked
     ```

     On Windows: `winget install ajeetdsouza.zoxide` or `scoop install zoxide`.

  2. Add one line to the end of your shell config: `eval "$(zoxide init bash)"` for bash,
     `eval "$(zoxide init zsh)"` for zsh, `zoxide init fish | source` for fish, or
     `Invoke-Expression (& { (zoxide init powershell | Out-String) })` for PowerShell.
  3. Optional: install fzf (version 0.51.0 or newer) for interactive selection.
usage: |
  - Use `z` like `cd` for a while so zoxide learns your folders.
  - `z docsqa` jumps to the highest-ranked folder matching "docsqa"; `z academy web`
    matches both words.
  - `z -` returns to the previous folder, `z ..` goes up one level, and `zi docs` opens
    an interactive picker when several folders match.
---
