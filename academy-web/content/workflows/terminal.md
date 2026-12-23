---
name: microsoft/terminal
kind: tool
url: 'https://github.com/microsoft/terminal'
area: CSE
addedOn: '2026-12-19'
category: Terminal
pricing: 'Free, open source (MIT)'
description: 'The new Windows Terminal and the original Windows console host, all in the same place!'
tags:
  - cmd
  - command-line
  - console
  - contributions-welcome
  - good-first-issue
whyUseful: |
  **106k stars** on GitHub, written mostly in C++, MIT license, last updated 2026-12-22.

  Topics: `cmd`, `command-line`, `console`, `contributions-welcome`, `good-first-issue`, `hacktoberfest`, `terminal`, `windows`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  > [!NOTE]
  > Windows Terminal requires Windows 10 2004 (build 19041) or later

  **Microsoft Store [Recommended]**
  Install the [Windows Terminal from the Microsoft Store][store-install-link].
  This allows you to always be on the latest version when we release new builds
  with automatic upgrades.

  This is our preferred method.

  **Other install methods**
  **Via GitHub**
  For users who are unable to install Windows Terminal from the Microsoft Store,
  released builds can be manually downloaded from this repository's [Releases
  page](https://github.com/microsoft/terminal/releases).

  Download the `Microsoft.WindowsTerminal_.msixbundle` file from
  the **Assets** section. To install the app, you can simply double-click on the
  `.msixbundle` file, and the app installer should automatically run. If that
  fails for any reason, you can try the following command at a PowerShell prompt:

  ```powershell
  **NOTE: If you are using PowerShell 7+, please run**
  **Import-Module Appx -UseWindowsPowerShell**
  **before using Add-AppxPackage.**
  Add-AppxPackage Microsoft.WindowsTerminal_.msixbundle
  ```

  > [!NOTE]
  > If you install Terminal manually:
  >
  > * You may need to install the [VC++ v14 Desktop Framework Package](https://learn.microsoft.com/troubleshoot/cpp/c-runtime-packages-desktop-bridge#how-to-install-and-update-desktop-framework-packages).
  >   This should only be necessary on older builds of Windows 10 and only if you get an error about missing framework packages.
  > * Terminal will not auto-update when new builds are released so you will need
  >   to regularly install the latest Terminal release to receive all the latest
  >   fixes and improvements!

  **Via Windows Package Manager CLI (aka winget)**
  [winget](https://github.com/microsoft/winget-cli) users can download and install

  Full and current steps are in the [README](https://github.com/microsoft/terminal#readme).
usage: "To debug the Windows Terminal in VS, right click on `CascadiaPackage` (in the\nSolution Explorer) and go to properties. In the Debug menu, change \"Application\nprocess\" and \"Background task process\" to \"Native Only\".\n\nYou should then be able to build & debug the Terminal project by hitting\nF5. Make sure to select either the \"x64\" or the \"x86\" platform - the\nTerminal doesn't build for \"Any Cpu\" (because the Terminal is a C++ application,\nnot a C# one).\n\n> \U0001F449 You will _not_ be able to launch the Terminal directly by running the\n> WindowsTerminal.exe. For more details on why, see\n> [#926](https://github.com/microsoft/terminal/issues/926),\n> [#4043](https://github.com/microsoft/terminal/issues/4043)\n\n**Coding Guidance**\nPlease review these brief docs below about our coding practices.\n\n> \U0001F449 If you find something missing from these docs, feel free to contribute to\n> any of our documentation files anywhere in the repository (or write some new\n> ones!)\n\nThis is a work in progress as we learn what we'll need to provide people in\norder to be effective contributors to our project.\n\n* [Coding Style](https://github.com/microsoft/terminal/blob/main/doc/STYLE.md)\n* [Code Organization](https://github.com/microsoft/terminal/blob/main/doc/ORGANIZATION.md)\n* [Exceptions in our legacy codebase](https://github.com/microsoft/terminal/blob/main/doc/EXCEPTIONS.md)\n* [Helpful smart pointers and macros for interfacing with Windows in WIL](https://github.com/microsoft/terminal/blob/main/doc/WIL.md)\n\n---\n"
---
