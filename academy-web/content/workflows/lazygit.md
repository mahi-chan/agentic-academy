---
name: lazygit
kind: tool
url: 'https://github.com/jesseduffield/lazygit'
area: CSE
addedOn: '2026-12-15'
category: Git
pricing: 'Free, open source (MIT)'
description: 'A terminal user interface for git that makes staging single lines or hunks, committing, pushing and interactive rebasing a few keystrokes instead of long commands. Handy for reviewing what a coding agent changed before you commit it.'
tags:
  - git
  - terminal
whyUseful: |
  Staging part of a file, squashing commits or reviewing what a coding agent changed takes a few keystrokes instead of long git commands, so careful commits become the easy path.
setup: |
  1. Install:

     ```bash
     brew install lazygit                           # macOS
     sudo pacman -S lazygit                         # Arch Linux
     sudo apt install lazygit                       # Debian 13+, Ubuntu 25.10+
     go install github.com/jesseduffield/lazygit@latest
     ```

     On Windows: `winget install -e --id=JesseDuffield.lazygit`, or
     `scoop bucket add extras` followed by `scoop install lazygit`. Older Debian and
     Ubuntu releases need the install script in the README.

  2. Run `lazygit` inside any git repository.
usage: |
  - Select a changed file and press `0` to focus its diff, then `<space>` to stage the
    current hunk. Press `a` to switch to line-by-line selection and `v` to select a range.
  - Press `c` to commit and `shift+p` to push.
  - Press `i` to start an interactive rebase, then `s` to squash, `f` to fixup, `d` to
    drop and `ctrl+j` or `ctrl+k` to move commits. Press `m` to continue the rebase.
---
