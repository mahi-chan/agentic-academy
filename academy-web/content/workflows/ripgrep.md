---
name: BurntSushi/ripgrep
kind: tool
url: 'https://github.com/BurntSushi/ripgrep'
area: CSE
addedOn: '2026-12-27'
category: Terminal
pricing: 'Free, open source (Unlicense)'
description: ripgrep recursively searches directories for a regex pattern while respecting your gitignore
tags:
  - cli
  - command-line
  - command-line-tool
  - gitignore
  - grep
whyUseful: |
  **71k stars** on GitHub, written mostly in Rust, Unlicense license, last updated 2026-12-23.

  Topics: `cli`, `command-line`, `command-line-tool`, `gitignore`, `grep`, `recursively-search`, `regex`, `ripgrep`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  The binary name for ripgrep is `rg`.

  **[Archives of precompiled binaries for ripgrep are available for Windows,
  macOS and Linux.](https://github.com/BurntSushi/ripgrep/releases)** Linux and
  Windows binaries are static executables. Users of platforms not explicitly
  mentioned below are advised to download one of these archives.

  If you're a **macOS Homebrew** or a **Linuxbrew** user, then you can install
  ripgrep from homebrew-core:

  ```
  brew install ripgrep
  ```

  If you're a **MacPorts** user, then you can install ripgrep from the
  [official ports](https://www.macports.org/ports.php?by=name&substr=ripgrep):

  ```
  sudo port install ripgrep
  ```

  If you're a **Windows Chocolatey** user, then you can install ripgrep from the
  [official repo](https://chocolatey.org/packages/ripgrep):

  ```
  choco install ripgrep
  ```

  If you're a **Windows Scoop** user, then you can install ripgrep from the
  [official bucket](https://github.com/ScoopInstaller/Main/blob/master/bucket/ripgrep.json):

  ```
  scoop install ripgrep
  ```

  If you're a **Windows Winget** user, then you can install ripgrep from the
  [winget-pkgs](https://github.com/microsoft/winget-pkgs/tree/master/manifests/b/BurntSushi/ripgrep)
  repository:

  Full and current steps are in the [README](https://github.com/BurntSushi/ripgrep#readme).
usage: |
  This example searches the entire
  [Linux kernel source tree](https://github.com/BurntSushi/linux)
  (after running `make defconfig && make -j8`) for `[A-Z]+_SUSPEND`, where
  all matches must be words. Timings were collected on a system with an Intel
  i9-12900K 5.2 GHz.

  Please remember that a single benchmark is never enough! See my
  [blog post on ripgrep](https://blog.burntsushi.net/ripgrep/)
  for a very detailed comparison with more benchmarks and analysis.

  | Tool | Command | Line count | Time |
  | ---- | ------- | ---------- | ---- |
  | ripgrep (Unicode) | `rg -n -w '[A-Z]+_SUSPEND'` | 536 | **0.082s** (1.00x) |
  | [hypergrep](https://github.com/p-ranav/hypergrep) | `hgrep -n -w '[A-Z]+_SUSPEND'` | 536 | 0.167s (2.04x) |
  | [git grep](https://www.kernel.org/pub/software/scm/git/docs/git-grep.html) | `git grep -P -n -w '[A-Z]+_SUSPEND'` | 536 | 0.273s (3.34x) |
  | [The Silver Searcher](https://github.com/ggreer/the_silver_searcher) | `ag -w '[A-Z]+_SUSPEND'` | 534 | 0.443s (5.43x) |
  | [ugrep](https://github.com/Genivia/ugrep) | `ugrep -r --ignore-files --no-hidden -I -w '[A-Z]+_SUSPEND'` | 536 | 0.639s (7.82x) |
  | [git grep](https://www.kernel.org/pub/software/scm/git/docs/git-grep.html) | `LC_ALL=C git grep -E -n -w '[A-Z]+_SUSPEND'` | 536 | 0.727s (8.91x) |
  | [git grep (Unicode)](https://www.kernel.org/pub/software/scm/git/docs/git-grep.html) | `LC_ALL=en_US.UTF-8 git grep -E -n -w '[A-Z]+_SUSPEND'` | 536 | 2.670s (32.70x) |
  | [ack](https://github.com/beyondgrep/ack3) | `ack -w '[A-Z]+_SUSPEND'` | 2677 | 2.935s (35.94x) |

  Here's another benchmark on the same corpus as above that disregards gitignore
  files and searches with a whitelist instead. The corpus is the same as in the
  previous benchmark, and the flags passed to each command ensure that they are
  doing equivalent work:

  | Tool | Command | Line count | Time |
  | ---- | ------- | ---------- | ---- |
  | ripgrep | `rg -uuu -tc -n -w '[A-Z]+_SUSPEND'` | 447 | **0.063s** (1.00x) |
  | [ugrep](https://github.com/Genivia/ugrep) | `ugrep -r -n --include='*.c' --include='*.h' -w '[A-Z]+_SUSPEND'` | 447 | 0.607s (9.62x) |
  | [GNU grep](https://www.gnu.org/software/grep/) | `grep -E -r -n --include='*.c' --include='*.h' -w '[A-Z]+_SUSPEND'` | 447 | 0.674s (10.69x) |

  Now we'll move to searching on single large file. Here is a straight-up
  comparison between ripgrep, ugrep and GNU grep on a file cached in memory
  (~13GB, [`OpenSubtitles.raw.en.gz`](https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/en.txt.gz), decompressed):

  | Tool | Command | Line count | Time |
  | ---- | ------- | ---------- | ---- |
  | ripgrep (Unicode) | `rg -w 'Sherlock [A-Z]\w+'` | 7882 | **1.042s** (1.00x) |
---
