---
name: BaaRai/ARTEX
kind: repo
url: 'https://github.com/BaaRai/ARTEX'
area: AI
addedOn: '2026-12-29'
description: 'ARTEX: AI autonomous penetration testing system. Self-hosted, model-agnostic, evidence-backed findings. Community continuation of Autumn-27/ARTEX, AGPL-3.0.'
tags:
  - ai
  - ai-agents
  - artex
  - autonomous-agents
  - bug-bounty
whyUseful: |
  **58k stars** on GitHub, written mostly in Go, AGPL-3.0 license, last updated 2026-12-29.

  Topics: `ai`, `ai-agents`, `artex`, `autonomous-agents`, `bug-bounty`, `docker`, `golang`, `linux`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  git clone https://github.com/BaaRai/ARTEX.git
  cd ARTEX
  cp .env.example .env            # set POSTGRES_PASSWORD, ARTEX_RUNNER_TOKEN (and optionally an LLM key)
  docker compose build artex artex-runner
  docker compose --profile build-only build artex-worker artex-egress-proxy
  docker compose up -d            # starts PostgreSQL, the panel and the runner
  ```

  The `artex-worker` and `artex-egress-proxy` images are build-only services: the runner
  instantiates them per task from the Docker socket, and a plain `docker compose up -d --build`
  does not build them, so the first task of a fresh install would fail with
  `No such image: artex-egress-proxy:local` (#900).

  Open **http://localhost:8787**. On the first visit `/setup` asks for the one-time setup token
  printed at startup:

  ```bash
  docker compose logs artex | grep "Setup token"
  ```

  > **On Docker Desktop for Windows or macOS**, add the Desktop overlay so agent isolation holds:
  > run the two build commands above, then start with
  > `docker compose -f docker-compose.yml -f docker-compose.desktop.yml up -d`. Without it the
  > `artex` container crash-loops on the isolation self-test. See
  > [Docker Desktop on Windows and macOS](#docker-desktop-on-windows-and-macos).

  > Multi-arch release images (`linux/amd64`, `linux/arm64`) are published to GitHub Container
  > Registry at `ghcr.io/baarai/artex`; `0.7.1` and later pull anonymously. For pulling the
  > prebuilt image and all other installation paths (script, binaries, source, release archives),
  > see [Installation](#installation).

  ---

  Full and current steps are in the [README](https://github.com/BaaRai/ARTEX#readme).
usage: |
  Moving PostgreSQL to an external host does **not** move the runtime `data/` directory off local
  disk. `data/` still stores spilled HTTP/TCP traffic blobs (`data/traffic/_blobs`), LLM
  transcripts, task working files, and local task archives, so heavy workloads can still fill the
  host disk if `data/` is on a small volume. Mount `data/` on a suitably sized volume, and consider
  setting `ARTEX_ARCHIVE_STORAGE=s3` (see [Task archive storage](https://github.com/BaaRai/ARTEX/blob/main/docs/task-archive-storage.md)) to
  offload cold task archives to object storage.
---
