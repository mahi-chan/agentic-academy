---
name: anthropics/skills
kind: repo
url: 'https://github.com/anthropics/skills'
area: Agentic AI
addedOn: '2026-12-14'
description: 'Anthropic''s public collection of Agent Skills for Claude, with document, creative, development and enterprise examples, the Agent Skills specification and a template.'
tags:
  - skills
  - agents
  - claude-code
whyUseful: |
  Skills are folders of instructions and scripts that an agent loads only when a task needs
  them. This repository is the reference set: the `docx`, `pdf`, `pptx` and `xlsx` skills
  show how to give an agent reliable document handling, and the template and spec show how
  to package your own team conventions (a code review checklist, a report format, a data
  cleaning recipe) so every session follows them. Most skills are Apache 2.0, and the
  README notes they are for demonstration, so test them before relying on them.
setup: |
  In Claude Code, register the repository as a plugin marketplace:

  ```text
  /plugin marketplace add anthropics/skills
  ```

  Then install one of the two skill sets:

  ```text
  /plugin install document-skills@anthropic-agent-skills
  /plugin install example-skills@anthropic-agent-skills
  ```

  Or run `/plugin`, choose **Browse and install plugins**, pick
  **anthropic-agent-skills**, then **document-skills** or **example-skills** and
  **Install now**. On Claude.ai paid plans the example skills are already available.
usage: |
  Mention the skill in your request, for example:

  > Use the PDF skill to extract the form fields from path/to/some-file.pdf

  To write your own, create a folder with a `SKILL.md` whose frontmatter has a `name` and a
  `description` that says when to use it, then put the instructions below it:

  ```markdown
  ---
  name: my-skill-name
  description: A clear description of what this skill does and when to use it
  ---

  # My Skill Name

  Instructions Claude follows when this skill is active.
  ```
---
