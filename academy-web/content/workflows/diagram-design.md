---
name: cathrynlavery/diagram-design
kind: repo
url: 'https://github.com/cathrynlavery/diagram-design'
area: Data science
addedOn: '2026-12-23'
description: 'Editorial diagram design for Claude Code, Codex, GitHub Copilot, Cursor, Factory Droid, Qoder, and Pi. 54 diagram types. Self-contained HTML + SVG. No shadows. No Mermaid slop.'
tags:
  - agent-skills
  - claude-code
  - codex
  - data-visualization
  - diagrams
whyUseful: |
  **84k stars** on GitHub, written mostly in HTML, MIT license, last updated 2026-12-22.

  Topics: `agent-skills`, `claude-code`, `codex`, `data-visualization`, `diagrams`, `drawio`, `mermaid`, `svg`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Works with any host that reads Agent Skills, including Cursor, Claude Code, Codex, Qoder, GitHub Copilot, Gemini CLI, Cline, Windsurf and Amp:

  ```bash
  npx skills add cathrynlavery/diagram-design
  ```

  In Claude Code, the plugin marketplace gets you updates and the slash commands:

  ```text
  /plugin marketplace add cathrynlavery/diagram-design
  /plugin install diagram-design@diagram-design
  ```

  Official builds come only from this repository. LittleMight, Cathryn Lavery's company, publishes the plugin directory listings; a listing under any other name is an unofficial copy. [PRIVACY.md](https://github.com/cathrynlavery/diagram-design/blob/main/PRIVACY.md) lists what the skill sends over the network.

  Claude Code: turn on auto-update

  After installing, run `/plugin`, open **Marketplaces**, select **diagram-design**, and choose **Enable auto-update**. Claude Code disables auto-update by default for third-party marketplaces; after this toggle, it refreshes the marketplace and installed plugin in the background after startup. Run `/reload-plugins` when prompted, or let the next session load the update.

  Claude Desktop

  Claude Desktop's skill upload rejects a ZIP with more than 200 files, so the full `skills/diagram-design/` tree cannot be imported as-is. From a checkout, build a bounded ZIP:

  ```bash
  python3 scripts/build-claude-skill-zip.py
  ```

  That writes `dist/diagram-design-claude-skill.zip` (gitignored). In Claude Desktop, open **Customize → Skills**, choose **Upload a skill**, and select that file. The archive is a top-level `diagram-design/` folder with `SKILL.md` at its root. It includes the references, packaged scripts, templates, and the default-light examples the skill copies or opens; it leaves out the gallery page and the dark, full, and animated example variants that the website and CI use.

  If a later GitHub release attaches this ZIP, you can download that instead of building it. Rebuild from this repository after you pull updates.

  Cursor, Cline, Gemini CLI, Windsurf, Amp, Zed, Warp, Roo, Kilo and other Agent Skills hosts

  Full and current steps are in the [README](https://github.com/cathrynlavery/diagram-design#readme).
usage: |
  The skill won't silently ship default-skinned diagrams into a branded project. On first use in a new project, it checks if `style-guide.md` has been customized. If not, it pauses and asks:

  > *"This is your first diagram in this project. The style guide is still at the default. Want to run onboarding, paste tokens manually, or proceed with default?"*

  See [`skills/diagram-design/references/onboarding.md`](https://github.com/cathrynlavery/diagram-design/blob/main/skills/diagram-design/references/onboarding.md) for the full spec.
---
