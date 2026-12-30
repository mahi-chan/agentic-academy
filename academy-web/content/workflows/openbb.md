---
name: openbq-org/OpenBB
kind: repo
url: 'https://github.com/openbq-org/OpenBB'
area: AI
addedOn: '2026-12-30'
description: 'Open Data Platform for analysts, quants and AI agents.'
tags:
  - ai
  - crypto
  - derivatives
  - economics
  - equity
whyUseful: |
  **77k stars** on GitHub, written mostly in Python, last updated 2026-11-29.

  Topics: `ai`, `crypto`, `derivatives`, `economics`, `equity`, `finance`, `fixed-income`, `machine-learning`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  The ODP Python Package can be installed from [PyPI package](https://pypi.org/project/openbb/) by running `pip install openbb`

  or by cloning the repository directly with `git clone https://github.com/OpenBB-finance/OpenBB.git`.

  Please find more about the installation process, in the [OpenBB Documentation](https://docs.openbb.co/python/installation).

  **ODP CLI installation**
  The ODP CLI is a command-line interface that allows you to access the ODP directly from your command line.

  It can be installed by running `pip install openbb-cli`

  or by cloning the repository directly with  `git clone https://github.com/OpenBB-finance/OpenBB.git`.

  Please find more about the installation process in the [OpenBB Documentation](https://docs.openbb.co/cli/installation).

  Full and current steps are in the [README](https://github.com/openbq-org/OpenBB#readme).
usage: |
  - Install the packages.

  ```sh
  pip install openbb
  ```

  - Start the API server over localhost.

  ```sh
  openbb-api
  ```

  This will launch a FastAPI server, via Uvicorn, at `127.0.0.1:6900`.

  You can check that it works by going to .
---
