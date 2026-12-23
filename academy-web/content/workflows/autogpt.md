---
name: Significant-Gravitas/AutoGPT
kind: repo
url: 'https://github.com/Significant-Gravitas/AutoGPT'
area: Agentic AI
addedOn: '2026-12-17'
description: 'AutoGPT gives you a team of AI experts for research, content, sales, and operations. Use the managed platform or self-host with your own infrastructure and model access.'
tags:
  - agentic-ai
  - agentic-workflow
  - agents
  - ai
  - ai-agent-builder
whyUseful: |
  **189k stars** on GitHub, written mostly in Python, last updated 2026-12-23.

  Topics: `agentic-ai`, `agentic-workflow`, `agents`, `ai`, `ai-agent-builder`, `ai-agents`, `artificial-intelligence`, `automation`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **AutoGPT Platform**
  Use the hosted Platform to get your team running without managing the infrastructure or supplying model API keys.

  **[Sign up for a trial →](https://platform.agpt.co/signup?utm_source=github&utm_medium=referral&utm_campaign=autogpt_readme&utm_content=platform_get_started)**

  The hosted Platform is a paid service. See [current plans, trial terms, and usage pricing](https://agpt.co/pricing/?utm_source=github&utm_medium=referral&utm_campaign=autogpt_readme&utm_content=platform_pricing).

  **Self-host AutoGPT**
  Run AutoGPT on your own infrastructure. You provide model credentials, configure the deployment, and manage its updates and operation.

  The quickest way to self-host is the single-container image on
  Docker Hub, [`significantgravitas/autogpt`](https://hub.docker.com/r/significantgravitas/autogpt):

  ```bash
  docker run -d \
    --name autogpt \
    --restart unless-stopped \
    --shm-size 2g \
    --ulimit nofile=65536:65536 \
    --log-driver json-file \
    --log-opt max-size=50m \
    --log-opt max-file=5 \
    -p 127.0.0.1:3000:3000 \
    -e AUTOGPT_PUBLIC_URL=http://localhost:3000 \
    -v autogpt-data:/data \
    significantgravitas/autogpt:latest
  ```

  Give the first boot a few minutes, then open
  [http://localhost:3000](https://localhost:3000), create your account, and make it
  the administrator:

  ```bash
  docker exec autogpt autogpt-admin promote you@example.com
  ```

  Requirements, closing signup, ports, model providers, backups, and upgrades are
  covered in the guide:

  Full and current steps are in the [README](https://github.com/Significant-Gravitas/AutoGPT#readme).
usage: |
  The [README](https://github.com/Significant-Gravitas/AutoGPT#readme) shows how to use it, with examples.
---
