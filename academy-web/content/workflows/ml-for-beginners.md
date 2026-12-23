---
name: microsoft/ML-For-Beginners
kind: repo
url: 'https://github.com/microsoft/ML-For-Beginners'
area: Data science
addedOn: '2026-12-20'
description: '12 weeks, 26 lessons, 52 quizzes, classic Machine Learning for all'
tags:
  - data-science
  - education
  - machine-learning
  - machine-learning-algorithms
  - machinelearning
whyUseful: |
  **93k stars** on GitHub, written mostly in Jupyter Notebook, MIT license, last updated 2026-12-23.

  Topics: `data-science`, `education`, `machine-learning`, `machine-learning-algorithms`, `machinelearning`, `machinelearning-python`, `microsoft-for-beginners`, `ml`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: "Start by forking and cloning the course. If you already have Python 3.11 or newer, the commands below create an isolated environment and install the course packages.\n\n1. **Fork the Repository**: Click on the \"Fork\" button at the top-right corner of this page.\n2. **Clone your fork**: Run `git clone https://github.com//ML-For-Beginners.git`, then `cd ML-For-Beginners`.\n3. **Create a Python environment** from the repository folder:\n\n   ```bash\n   python -m venv .venv\n   # Windows PowerShell:\n   .venv\\Scripts\\Activate.ps1\n   # macOS or Linux:\n   source .venv/bin/activate\n   python -m pip install -r requirements.txt\n   ```\n\n   The environment keeps course packages separate from other Python projects. To open notebooks, start JupyterLab with `jupyter lab`. Individual lessons may also list extra data or packages in their README.\n\nFor the R lessons, install R and run these commands from the repository root in an R console. The package list is shared with the R validation workflow:\n\n```r\ninstall.packages(\"pak\")\npackages <- trimws(readLines(\"r-packages.txt\"))\npak::pkg_install(packages[nzchar(packages) & !startsWith(packages, \"#\")])\n```\n\nRStudio includes Pandoc for rendering R Markdown. If you use another editor, install Pandoc from [the official instructions](https://pandoc.org/installing.html).\n\n> \U0001F4A1 **Quick Start Tip:** Want to start in a browser? Use [GitHub Codespaces](https://github.com/features/codespaces) to create a cloud development environment for your fork. Open the green **Code** menu, select **Codespaces**, and create a codespace. In its terminal, run `python -m pip install -r requirements.txt`; individual lessons may list additional data or packages.\n\n> [find all additional resources for this course in our Microsoft Learn collection](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)\n\n> \U0001F527 **Need help?** Check our [Troubleshooting Guide](https://github.com/microsoft/ML-For-Beginners/blob/main/TROUBLESHOOTING.md) for solutions to common issues with installation, setup, and running lessons.\n\n**[Students](https://aka.ms/student-page)**, to use this curriculum, fork the entire repo to your own GitHub account and complete the exercises on your own or with a group:\n\n- Start with a pre-lecture quiz.\n- Read the lecture and complete the activities, pausing and reflecting at each knowledge check.\n- Try to create the projects by comprehending the lessons rather than running the solution code; however that code is available in the `/solution` folders in each project-oriented lesson.\n\nFull and current steps are in the [README](https://github.com/microsoft/ML-For-Beginners#readme).\n"
usage: |
  The [README](https://github.com/microsoft/ML-For-Beginners#readme) shows how to use it, with examples.
---
