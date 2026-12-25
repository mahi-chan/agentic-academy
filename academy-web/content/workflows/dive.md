---
name: wagoodman/dive
kind: tool
url: 'https://github.com/wagoodman/dive'
area: CSE
addedOn: '2026-12-25'
category: Terminal
pricing: 'Free, open source (MIT)'
description: A tool for exploring each layer in a docker image
tags:
  - cli
  - docker
  - docker-image
  - explorer
  - inspector
whyUseful: |
  **55k stars** on GitHub, written mostly in Go, MIT license, last updated 2026-12-07.

  Topics: `cli`, `docker`, `docker-image`, `explorer`, `inspector`, `tui`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Ubuntu/Debian**

  Using debs:
  ```bash
  DIVE_VERSION=$(curl -sL "https://api.github.com/repos/wagoodman/dive/releases/latest" | grep '"tag_name":' | sed -E 's/.*"v([^"]+)".*/\1/')
  curl -fOL "https://github.com/wagoodman/dive/releases/download/v${DIVE_VERSION}/dive_${DIVE_VERSION}_linux_amd64.deb"
  sudo apt install ./dive_${DIVE_VERSION}_linux_amd64.deb
  ```

  Using snap:
  ```bash
  sudo snap install docker
  sudo snap install dive
  sudo snap connect dive:docker-executables docker:docker-executables
  sudo snap connect dive:docker-daemon docker:docker-daemon
  ```

  > [!CAUTION]
  > The Snap method is not recommended if you installed Docker via `apt-get`, since it might break your existing Docker daemon.
  > 
  > See also: https://github.com/wagoodman/dive/issues/546

  **RHEL/Centos**
  ```bash
  DIVE_VERSION=$(curl -sL "https://api.github.com/repos/wagoodman/dive/releases/latest" | grep '"tag_name":' | sed -E 's/.*"v([^"]+)".*/\1/')
  curl -fOL "https://github.com/wagoodman/dive/releases/download/v${DIVE_VERSION}/dive_${DIVE_VERSION}_linux_amd64.rpm"
  rpm -i dive_${DIVE_VERSION}_linux_amd64.rpm
  ```

  **Arch Linux**

  Available in the [extra repository](https://archlinux.org/packages/extra/x86_64/dive/) and can be installed via [pacman](https://wiki.archlinux.org/title/Pacman):

  ```bash
  pacman -S dive
  ```

  **Mac**

  Full and current steps are in the [README](https://github.com/wagoodman/dive#readme).
usage: |
  The [README](https://github.com/wagoodman/dive#readme) shows how to use it, with examples.
---
