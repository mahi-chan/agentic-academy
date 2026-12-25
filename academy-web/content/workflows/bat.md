---
name: sharkdp/bat
kind: tool
url: 'https://github.com/sharkdp/bat'
area: CSE
addedOn: '2026-12-25'
category: Git
pricing: 'Free, open source (Apache-2.0)'
description: A cat(1) clone with wings.
tags:
  - cli
  - command-line
  - git
  - hacktoberfest
  - rust
whyUseful: |
  **62k stars** on GitHub, written mostly in Rust, Apache-2.0 license, last updated 2026-12-25.

  Topics: `cli`, `command-line`, `git`, `hacktoberfest`, `rust`, `syntax-highlighting`, `terminal`, `tool`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  [](https://repology.org/project/bat-cat/versions)

  **On Ubuntu (using `apt`)**
  *... and other Debian-based Linux distributions.*

  `bat` is available on [Ubuntu since 20.04 ("Focal")](https://packages.ubuntu.com/search?keywords=bat&exact=1) and [Debian since August 2021 (Debian 11 - "Bullseye")](https://packages.debian.org/bullseye/bat).

  If your Ubuntu/Debian installation is new enough you can simply run:

  ```bash
  sudo apt install bat
  ```

  **Important**: On some older Ubuntu/Debian releases, the executable is installed as `batcat` instead of `bat` (due to [a name
  clash with another package](https://github.com/sharkdp/bat/issues/982)). On newer releases, the executable is available as `bat`. If `bat --version` does not work after installation, try `batcat --version` instead. You can set up a `bat -> batcat` symlink or alias to prevent any issues that may come up because of this and to be consistent with other distributions:
  ``` bash
  mkdir -p ~/.local/bin
  ln -s /usr/bin/batcat ~/.local/bin/bat
  ```

  an example alias for `batcat` as `bat`:
  ```bash
  alias bat="batcat"
  ```

  **On Ubuntu (using most recent `.deb` packages)**
  *... and other Debian-based Linux distributions.*

  If the package has not yet been promoted to your Ubuntu/Debian installation, or you want
  the most recent release of `bat`, download the latest `.deb` package from the
  [release page](https://github.com/sharkdp/bat/releases) and install it via:

  ```bash
  sudo dpkg -i bat_0.18.3_amd64.deb  # adapt version number and architecture
  ```

  **On Alpine Linux**

  Full and current steps are in the [README](https://github.com/sharkdp/bat#readme).
usage: |
  Display a single file on the terminal

  ```bash
  bat README.md
  ```

  Display multiple files at once

  ```bash
  bat src/*.rs
  ```

  Read from stdin, determine the syntax automatically (note, highlighting will
  only work if the syntax can be determined from the first line of the file,
  usually through a shebang such as `#!/bin/sh`)

  ```bash
  curl -s https://sh.rustup.rs | bat
  ```

  Read from stdin, specify the language explicitly

  ```bash
  yaml2json .travis.yml | json_pp | bat -l json
  ```

  Show and highlight non-printable characters:
  ```bash
  bat -A /etc/hosts
  ```

  Use it as a `cat` replacement:

  ```bash
  bat > note.md  # quickly create a new file

  bat header.md content.md footer.md > document.md

  bat -n main.rs  # show line numbers (only)

  bat f - g  # output 'f', then stdin, then 'g'.
  ```
---
