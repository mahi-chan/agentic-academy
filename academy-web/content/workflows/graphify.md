---
name: Graphify-Labs/graphify
kind: repo
url: 'https://github.com/Graphify-Labs/graphify'
area: Agentic AI
addedOn: '2026-12-22'
description: 'Turn any codebase, with its docs, SQL schemas, configs, and PDFs, into a queryable knowledge graph. A /graphify skill for Claude Code, Cursor, Codex, and Gemini CLI: local deterministic AST parsing, every edge explained, no vector store.'
tags:
  - ai-agents
  - antigravity
  - ast
  - claude-code
  - code-analysis
whyUseful: |
  **164k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-20.

  Topics: `ai-agents`, `antigravity`, `ast`, `claude-code`, `code-analysis`, `code-search`, `codex`, `cursor`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  > [!IMPORTANT]
  > **Official package:** The PyPI package is `graphifyy` (double-y). Other `graphify*` packages on PyPI are not affiliated. The CLI command is still `graphify`.

  The official source repository is [Graphify-Labs/graphify](https://github.com/Graphify-Labs/graphify).

  The two-command quickstart is at the top of this README. This section covers the install methods, project-scoped installs, and every supported platform.

  **Install methods** (pick one):

  ```bash
  uv tool install graphifyy   # recommended, isolated env (if 'graphify' isn't found after, run: uv tool update-shell)
  pipx install graphifyy      # alternative
  pip install graphifyy       # may need PATH setup, see Troubleshooting below
  ```

  Then run `graphify install` once. It detects which assistant you run and registers the skill, so there is no per-assistant setup. Open your AI assistant and type `/graphify .`

  To install the assistant skill into the current repository instead of your user
  profile, add `--project`:

  ```bash
  graphify install --project
  graphify install --project --platform codex
  ```

  Project-scoped installs write under the current directory, for example
  `.claude/skills/graphify/SKILL.md` or `.agents/skills/graphify/SKILL.md` (plus a
  `references/` sidecar the skill loads on demand), and
  print a `git add` hint for files that can be committed.
  Per-platform commands that support project-scoped installs accept the same flag,
  for example `graphify claude install --project` or `graphify codex install --project`.

  > [!TIP]
  > Hitting `command not found`, a `pip`-on-Mac/Windows issue, PowerShell quoting, `uvx` usage, git-hook PATH quirks, or strict mode? See **[Installation](https://docs.graphify.com/installation)** and **[Troubleshooting](https://docs.graphify.com/troubleshooting)**.

  Pick your platform (20+ assistants, click to expand)

  | Platform | Install command |

  Full and current steps are in the [README](https://github.com/Graphify-Labs/graphify#readme).
usage: |
  The [README](https://github.com/Graphify-Labs/graphify#readme) shows how to use it, with examples.
---
