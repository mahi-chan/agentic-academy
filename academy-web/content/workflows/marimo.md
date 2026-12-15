---
name: marimo
kind: tool
url: 'https://docs.marimo.io/'
area: Data science
addedOn: '2026-12-14'
category: Data
pricing: 'Free, open source'
description: 'A reactive Python notebook stored as a plain .py file: when you change a cell, every cell that depends on it reruns, so the notebook never shows stale results and diffs cleanly in git.'
tags:
  - notebooks
  - python
whyUseful: |
  Notebooks stop showing stale results, because changing a cell reruns everything that depends on it, and the plain .py file reviews cleanly in git like any other code.
setup: |
  1. Install with pip or uv:

     ```bash
     pip install "marimo[recommended]"
     # or, inside a uv project
     uv add "marimo[recommended]"
     ```

  2. Check the install with the built-in tutorial: `marimo tutorial intro`.
usage: |
  - Open a self-contained notebook that records its own dependencies:
    `uvx marimo edit --sandbox notebook.py`.
  - Build an analysis as usual; change a parameter cell and watch dependent cells update.
  - Commit the `.py` file to git like any other script, and see the docs' guides for
    running notebooks as apps and migrating from Jupyter.
---
