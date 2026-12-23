---
name: n8n-io/n8n
kind: repo
url: 'https://github.com/n8n-io/n8n'
area: Agentic AI
addedOn: '2026-12-21'
description: 'Fair-code workflow automation platform with native AI capabilities. Combine visual building with custom code, self-host or cloud, 400+ integrations.'
tags:
  - ai
  - apis
  - automation
  - cli
  - data-flow
whyUseful: |
  **215k stars** on GitHub, written mostly in TypeScript, last updated 2026-12-23.

  Topics: `ai`, `apis`, `automation`, `cli`, `data-flow`, `development`, `integration-framework`, `integrations`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Try n8n instantly with our install script (requires [Docker](https://www.docker.com/)):

  ```sh
  curl -fsSL https://get.n8n.io | sh
  ```

  Or deploy manually with [Docker](https://docs.n8n.io/hosting/installation/docker/):

  ```
  docker volume create n8n_data
  docker run -it --rm --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
  ```

  Access the editor at http://localhost:5678

  Full and current steps are in the [README](https://github.com/n8n-io/n8n#readme).
usage: |
  The [README](https://github.com/n8n-io/n8n#readme) shows how to use it, with examples.
---
