---
name: yt-dlp/yt-dlp
kind: tool
url: 'https://github.com/yt-dlp/yt-dlp'
area: CSE
addedOn: '2026-12-20'
category: Terminal
pricing: 'Free, open source (Unlicense)'
description: A feature-rich command-line audio/video downloader
tags:
  - cli
  - downloader
  - python
  - sponsorblock
  - youtube-dl
whyUseful: |
  **218k stars** on GitHub, written mostly in Python, Unlicense license, last updated 2026-12-22.

  Topics: `cli`, `downloader`, `python`, `sponsorblock`, `youtube-dl`, `youtube-downloader`, `yt-dlp`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  [](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe)
  [](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp)
  [](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_macos)
  [](https://pypi.org/project/yt-dlp)
  [](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.tar.gz)
  [](#release-files)
  [](https://github.com/yt-dlp/yt-dlp/releases)

  You can install yt-dlp using [the binaries](#release-files), [pip](https://pypi.org/project/yt-dlp) or one using a third-party package manager. See [the wiki](https://github.com/yt-dlp/yt-dlp/wiki/Installation) for detailed instructions

  **RELEASE FILES**
  **Recommended**
  File|Description
  :---|:---
  [yt-dlp](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp)|Platform-independent [zipimport](https://docs.python.org/3/library/zipimport.html) binary. Needs Python (recommended for **Linux/BSD**)
  [yt-dlp.exe](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe)|Windows (Win10+) standalone x64 binary (recommended for **Windows**)
  [yt-dlp_macos](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_macos)|Universal MacOS (10.15+) standalone executable (recommended for **MacOS**)

  **Alternatives**
  File|Description
  :---|:---
  [yt-dlp_linux](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux)|Linux (glibc 2.17+) standalone x86_64 binary
  [yt-dlp_linux.zip](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux.zip)|Unpackaged Linux (glibc 2.17+) x86_64 executable (no auto-update)
  [yt-dlp_linux_aarch64](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux_aarch64)|Linux (glibc 2.17+) standalone aarch64 binary
  [yt-dlp_linux_aarch64.zip](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux_aarch64.zip)|Unpackaged Linux (glibc 2.17+) aarch64 executable (no auto-update)
  [yt-dlp_linux_armv7l.zip](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux_armv7l.zip)|Unpackaged Linux (glibc 2.31+) armv7l executable (no auto-update)
  [yt-dlp_musllinux](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_musllinux)|Linux (musl 1.2+) standalone x86_64 binary
  [yt-dlp_musllinux.zip](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_musllinux.zip)|Unpackaged Linux (musl 1.2+) x86_64 executable (no auto-update)
  [yt-dlp_musllinux_aarch64](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_musllinux_aarch64)|Linux (musl 1.2+) standalone aarch64 binary
  [yt-dlp_musllinux_aarch64.zip](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_musllinux_aarch64.zip)|Unpackaged Linux (musl 1.2+) aarch64 executable (no auto-update)
  [yt-dlp_x86.exe](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_x86.exe)|Windows (Win10+) standalone x86 (32-bit) binary
  [yt-dlp_win_x86.zip](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_win_x86.zip)|Unpackaged Windows (Win10+) x86 (32-bit) executable (no auto-update)
  [yt-dlp_arm64.exe](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_arm64.exe)|Windows (Win10+) standalone ARM64 binary
  [yt-dlp_win_arm64.zip](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_win_arm64.zip)|Unpackaged Windows (Win10+) ARM64 executable (no auto-update)
  [yt-dlp_win.zip](https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_win.zip)|Unpackaged Windows (Win10+) x64 executable (no auto-update)

  Full and current steps are in the [README](https://github.com/yt-dlp/yt-dlp#readme).
usage: |
  yt-dlp [OPTIONS] [--] URL [URL...]

  Tip: Use `CTRL`+`F` (or `Command`+`F`)  to search by keywords

  **General Options:**
      -h, --help                      Print this help text and exit
      --version                       Print program version and exit
      -U, --update                    Update this program to the latest version
      --no-update                     Do not check for updates (default)
      --update-to [CHANNEL]@[TAG]     Upgrade/downgrade to a specific version.
                                      CHANNEL can be a repository as well. CHANNEL
                                      and TAG default to "stable" and "latest"
                                      respectively if omitted; See "UPDATE" for
                                      details. Supported channels: stable,
                                      nightly, master
      -i, --ignore-errors             Ignore download and postprocessing errors.
                                      The download will be considered successful
                                      even if the postprocessing fails
      --no-abort-on-error             Continue with next video on download errors;
                                      e.g. to skip unavailable videos in a
                                      playlist (default)
      --abort-on-error                Abort downloading of further videos if an
                                      error occurs (Alias: --no-ignore-errors)
      --list-extractors               List all supported extractors and exit
      --extractor-descriptions        Output descriptions of all supported
                                      extractors and exit
      --use-extractors NAMES          Extractor names to use separated by commas.
                                      You can also use regexes, "all", "default"
                                      and "end" (end URL matching); e.g. --ies
                                      "holodex.*,end,youtube". Prefix the name
                                      with a "-" to exclude it, e.g. --ies
                                      default,-generic. Use --list-extractors for
                                      a list of extractor names. (Alias: --ies)
      --default-search PREFIX         Use this prefix for unqualified URLs. E.g.
                                      "gvsearch2:python" downloads two videos from
                                      google videos for the search term "python".
---
