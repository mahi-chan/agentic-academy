---
name: obra/superpowers
kind: repo
url: 'https://github.com/obra/superpowers'
area: Agentic AI
addedOn: '2026-12-15'
description: 'A library of composable agent skills that gives coding agents a full software development workflow: brainstorming, written plans, git worktrees, test-driven development, systematic debugging and code review.'
tags:
  - skills
  - agents
  - workflow
  - tdd
whyUseful: |
  Coding agents are fast but tend to jump straight into writing code. Superpowers packages
  the habits that make that code trustworthy as skills the agent loads automatically: it
  asks questions before building, writes a plan in small steps, works in an isolated git
  worktree, writes a failing test first, and checks its own work before saying it is done.
  It works with Claude Code, Cursor, Codex CLI, Gemini CLI and GitHub Copilot CLI, is MIT
  licensed, and its skills are good examples to read before writing your own.
setup: |
  In Claude Code, install it from the official plugin marketplace:

  ```text
  /plugin install superpowers@claude-plugins-official
  ```

  Or add the project's own marketplace first:

  ```text
  /plugin marketplace add obra/superpowers-marketplace
  /plugin install superpowers@superpowers-marketplace
  ```

  Other agents: in Cursor run `/add-plugin superpowers`; in Gemini CLI run
  `gemini extensions install https://github.com/obra/superpowers`; in Codex CLI open
  `/plugins` and search for superpowers; in GitHub Copilot CLI run
  `copilot plugin marketplace add obra/superpowers-marketplace` and then
  `copilot plugin install superpowers@superpowers-marketplace`.
usage: |
  Start a new session and describe what you want to build. The skills trigger on their
  own and follow this order:

  1. **brainstorming** asks questions and refines the idea into a short design.
  2. **writing-plans** breaks the work into small tasks, each with file paths and verification steps.
  3. **using-git-worktrees** creates an isolated branch for the work.
  4. **subagent-driven-development** or **executing-plans** carries out the tasks.
  5. **test-driven-development** enforces red, green, refactor for each change.
  6. **requesting-code-review** reviews the result against the plan.
  7. **finishing-a-development-branch** checks tests and offers to merge, open a pull
     request or keep the branch.

  When a bug appears, **systematic-debugging** walks through finding the root cause
  before any fix. The **writing-skills** skill explains how to add skills of your own.
---
