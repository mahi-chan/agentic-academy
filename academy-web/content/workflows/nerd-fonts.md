---
name: ryanoasis/nerd-fonts
kind: tool
url: 'https://github.com/ryanoasis/nerd-fonts'
area: CSE
addedOn: '2026-12-28'
category: Shell
pricing: Free
description: 'Iconic font aggregator, collection, & patcher. 3,600+ icons, 50+ patched fonts: Hack, Source Code Pro, more. Glyph collections: Font Awesome, Material Design Icons, Octicons, & more'
tags:
  - font
  - font-awesome
  - fonts
  - hacktoberfest
  - icon-font
whyUseful: |
  **66k stars** on GitHub, written mostly in CSS, last updated 2026-10-17.

  Topics: `font`, `font-awesome`, `fonts`, `hacktoberfest`, `icon-font`, `iconic-fonts`, `octicons`, `patched-fonts`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Some of the options below just help you to download the font file(s) (i.e. `.ttf` or `.otf`) or archives of font files.
  These must be installed on your system, depending on your OS. Usually (double) clicking the font files individually does the trick.
  Ask your OS' community if installing a font file is a problem.

  **`Option 1: Release Archive Download`**
  > Best option if you want an **archive** or complete **font family** of variations (Bold, Italic, etc.).

  Fonts are available for download as packages in the [latest release](https://github.com/ryanoasis/nerd-fonts/releases/latest)
  A nice overview is [on the Nerd Font site](https://www.nerdfonts.com/font-downloads) (but misses the more compact `xv` archives).

  If you want download the latest release of a given font inside a script you can use (replace "JetBrainsMono" with your font):
  ```sh
  curl -OL https://github.com/ryanoasis/nerd-fonts/releases/latest/download/JetBrainsMono.tar.xz
  ```

  **`Option 2: Homebrew Fonts`**
  > Best option if you want to use **Homebrew**.

  All fonts are available via [Homebrew Cask](https://github.com/Homebrew/homebrew-cask) on macOS or Linux

  ```sh
  brew install font-hack-nerd-font
  ```

  _On Linux you have to add `--cask` after `install`._

  **`Option 3: Install Script`**
  To install fonts from [(latest) release](https://github.com/ryanoasis/nerd-fonts/releases/latest)
  use this script.

  > Best option if you want to **automate** installing or for use in **scripts**.

  Only available for Linux / MacOS. It downloads the release artifacts of the latest or any
  other release and installs the files.

  If you install all patched Fonts: _Warning: This is a lot of Fonts adding up to a large size_

  The script is a standalone tool that you can download individually, use like the following.
  No need to clone the complete repository (which does not contain all patched fonts anyhow).

  Full and current steps are in the [README](https://github.com/ryanoasis/nerd-fonts#readme).
usage: |
  ```
  ./font-patcher Droid\ Sans\ Mono\ for\ Powerline.otf
  ./font-patcher Droid\ Sans\ Mono\ for\ Powerline.otf -s -q
  ./font-patcher Droid\ Sans\ Mono\ for\ Powerline.otf --mono --quiet

  ./font-patcher Inconsolata.otf --fontawesome
  ./font-patcher Inconsolata.otf --fontawesome --octicons --pomicons
  ./font-patcher Inconsolata.otf

  ./FontForge.AppImage -script /tmp/nerdfonts/font-patcher /tmp/nerdfonts/CascadiaMonoPL-Semibold.ttf --fontawesome -out /tmp
  ./FontForge.AppImage -script $PWD/font-patcher $PWD/CascadiaMonoPL-Semibold.ttf --octicons -out $HOME

  docker run --rm -v ~/myfont/patchme:/in:Z -v ~/myfont/patched:/out:Z nerdfonts/patcher
  docker run --rm -v ~/Desktop/myfont/patchme:/in:Z -v ~/Desktop/myfont/patched:/out:Z nerdfonts/patcher --fontawesome
  ```

  Usually you want the `--complete` option.
---
