---
name: github/github-mcp-server
kind: repo
url: 'https://github.com/github/github-mcp-server'
area: Agentic AI
addedOn: '2026-12-15'
description: 'GitHub''s official MCP server, which lets an AI agent read repositories, manage issues and pull requests, and look into Actions runs.'
tags:
  - mcp
  - agents
  - github
whyUseful: |
  Gives your coding agent real access to GitHub instead of copy-pasted context. You can ask it to triage
  issues, explain a failed CI job from its logs, or review Dependabot alerts without leaving the editor.
setup: |
  **VS Code (1.101 or later):** add the remote server to your MCP configuration, then switch Copilot Chat to Agent mode.

  ```json
  {
    "servers": {
      "github": {
        "type": "http",
        "url": "https://api.githubcopilot.com/mcp/"
      }
    }
  }
  ```

  **Claude Code (local Docker version):** create a fine-grained personal access token, then run:

  ```bash
  claude mcp add github -e GITHUB_PERSONAL_ACCESS_TOKEN=$GITHUB_PAT -- docker run -i --rm -e GITHUB_PERSONAL_ACCESS_TOKEN ghcr.io/github/github-mcp-server
  ```
usage: |
  Try these prompts in your agent:

  1. "List the open issues in this repo labelled bug."
  2. "Pull the logs for the last failed Actions run and explain the failure."
  3. "Show open Dependabot alerts with high severity."
---
