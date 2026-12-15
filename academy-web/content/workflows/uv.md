---
name: uv
kind: tool
url: 'https://docs.astral.sh/uv/'
area: Data science
addedOn: '2026-12-14'
category: Python
pricing: 'Free, open source'
description: 'A very fast Python package and project manager from Astral that replaces pip, pip-tools, virtualenv and pipx in one tool, and can install Python itself.'
tags:
  - python
  - packaging
whyUseful: |
  One fast tool replaces pip, virtualenv and pipx, and its lock file makes a Python project install the same way on every machine, including a teammate's or a CI runner.
setup: |
  1. macOS and Linux:

     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```

  2. Windows (PowerShell):

     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```

  3. Or use a package manager: `brew install uv`, `winget install --id=astral-sh.uv -e` or
     `pipx install uv`.
usage: |
  - Start a project and add libraries: `uv init forecast-lab`, then `cd forecast-lab` and
    `uv add pandas statsmodels scikit-learn`. uv creates the virtual environment and a lock
    file for you.
  - Run a script inside the project environment: `uv run python backtest.py`.
  - Try a command-line tool without installing it: `uvx marimo edit --sandbox notebook.py`.
---
