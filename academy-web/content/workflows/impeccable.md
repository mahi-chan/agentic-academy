---
name: pbakaus/impeccable
kind: repo
url: 'https://github.com/pbakaus/impeccable'
area: Agentic AI
addedOn: '2026-12-31'
description: 'The design vocabulary for your coding agent. Steer with polish and bolder, review with critique and audit, catch AI slop before it ships.'
tags:
  - agent-skills
  - ai
  - anti-slop
  - design
  - slop
whyUseful: |
  **135k stars** on GitHub, written mostly in Rust, Apache-2.0 license, last updated 2026-12-31.

  Topics: `agent-skills`, `ai`, `anti-slop`, `design`, `slop`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  npx impeccable install
  ```

  The installer detects your coding tools, asks whether to install for this project or globally, and offers the design hook where your tool supports one. Accept the hook. Reload your tool afterward. `npx impeccable update` refreshes an existing install. For scripts, pass `--providers=claude,codex,cursor` and `--scope=project|global`.

  Three tools need one more step before the hook runs. In Codex, open `/hooks` and approve the project hook (again after an update that changes it). In Hermes Agent, the hook is a plugin: run `hermes plugins enable impeccable-design-hook` once. In DeepSeek Harness the hook is a bundle shipped inside the skill: add `~/.dsh/skills/impeccable/dsh-plugin` (or the project's `.dsh` copy) once from Plugins → Add plugin. [Allow the hook in your harness](https://impeccable.style/docs/hooks#allow-the-hook-in-your-harness).

  Node is only needed for `npx`. The skill itself runs a self-contained engine binary that ships next to it or downloads once into `~/.impeccable/bin/`.

  Claude Code and Copilot plugins

  **Claude Code:** `/plugin marketplace add pbakaus/impeccable`, then open `/plugin` and install Impeccable.

  **GitHub Copilot in VS Code:** install [Impeccable from the Visual Studio Marketplace](https://marketplace.visualstudio.com/items?itemName=renaissance-geek.impeccable) or run `code --install-extension renaissance-geek.impeccable`. Needs VS Code 1.109.3+, Copilot Chat, and a trusted workspace. It installs the skill without the hook. [Details](https://github.com/pbakaus/impeccable/blob/main/docs/VSCODE-EXTENSION.md).

  Git submodule (a pinned version for the whole team)

  ```bash
  git submodule add https://github.com/pbakaus/impeccable vendor/impeccable
  npx impeccable link --source=vendor/impeccable --providers=claude,cursor
  ```

  Commit `.gitmodules`, the submodule, and the generated links. Teammates run `git submodule update --init --recursive`. To upgrade, run `git submodule update --remote vendor/impeccable`, rerun the `link` command, and commit. Linking installs skills, not hooks. Existing skill folders stay put unless you pass `--force`.

  Manual copy, no Node required

  Download the ZIP for your tool from [impeccable.style](https://impeccable.style), or clone this repo: each tool's build is committed at the repo root. Copy `skills/impeccable` from the folder below into the same place in your project, or into the global folder.

  | Tool | Repo folder | Global skills folder |
  |---|---|---|
  | Claude Code | `.claude/` | `~/.claude/skills/` |

  Full and current steps are in the [README](https://github.com/pbakaus/impeccable#readme).
usage: |
  **In your agent.** The design hook scans every UI file your agent edits and hands the findings back before the agent calls the work done. This is where most slop gets caught: without the hook, the detector only runs when someone remembers to run it. It's available on Claude Code, Grok Build, Codex, GitHub Copilot, Hermes Agent, Pi, and DeepSeek Harness. The installer wires the manifest-based harnesses; on Hermes Agent and DeepSeek Harness the hook is a plugin you enable once. Say yes. [Automatic design checks](https://impeccable.style/docs/hooks).

  **In CI or your terminal.** The CLI needs no agent:

  ```bash
  npx impeccable detect src/                   # scan a directory
  npx impeccable detect https://example.com    # scan a rendered page (uses your installed Chrome or Edge)
  npx impeccable detect --json .               # machine-readable output
  npx impeccable detect --github src/          # GitHub Actions annotations
  npx impeccable detect --sarif src/           # SARIF 2.1.0 for code scanning
  npx impeccable detect --gitlab src/          # GitLab Code Quality report
  npx impeccable detect --list-rules           # every rule with its id and description
  npx impeccable detect --report-unused-ignores src/  # inline ignores that waive nothing
  ```

  GitHub code scanning keeps these alerts on the pull request, lets reviewers dismiss them, and fails only on findings that are new in that PR. `--github` annotates a single Actions run; `--sarif` is the log you upload:

  ```yaml
  permissions:
    contents: read
    security-events: write
  steps:
    - uses: actions/checkout@v4
    - run: npx impeccable detect --sarif src/ > impeccable.sarif || test $? -eq 2
    - uses: github/codeql-action/upload-sarif@v3
      with:
        sarif_file: impeccable.sarif
        category: impeccable
  ```

  Exit code `2` (findings) still uploads the log; exit code `1` (a target couldn't be scanned) fails the step, and the log it wrote says `executionSuccessful: false` so it is never read as a clean scan. `category` keeps this upload beside CodeQL instead of replacing it. Run it from the repository root: paths are written relative to `GITHUB_WORKSPACE`, and a file outside it becomes a `file://` URI. A clean scan still prints a log with an empty `results` array, which is what closes alerts that were fixed. HTML findings without a line are anchored to the file. The upload action fills `partialFingerprints.primaryLocationLineHash`; detect leaves it unset.

  GitLab's free tier shows findings on the merge request from a Code Quality artifact, not from SARIF. `--gitlab` writes that report. GitLab compares it with the target branch by `fingerprint`, so a finding that only moved lines stays the same finding:

  ```yaml
  impeccable:
    script: npx impeccable detect --gitlab src/ > gl-code-quality.json || test $? -eq 2
    artifacts:
      reports:
        codequality: gl-code-quality.json
  ```
---
