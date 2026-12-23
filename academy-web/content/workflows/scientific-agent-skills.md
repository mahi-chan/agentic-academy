---
name: K-Dense-AI/scientific-agent-skills
kind: repo
url: 'https://github.com/K-Dense-AI/scientific-agent-skills'
area: Data science
addedOn: '2026-12-22'
description: 'Turn any AI agent into an AI Scientist. The #1 Agent Skills library for science, used by 250,000+ scientists worldwide. 177 ready-to-use validated skills plus 100+ scientific databases covering biology, chemistry, medicine, and drug discovery.'
tags:
  - agent-skills
  - ai-scientist
  - bioinformatics
  - chemoinformatics
  - claude
whyUseful: |
  **62k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-21.

  Topics: `agent-skills`, `ai-scientist`, `bioinformatics`, `chemoinformatics`, `claude`, `claude-skills`, `claudecode`, `clinical-research`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Option 1: npx (supported hosts)**
  Install Scientific Agent Skills with a single command:

  ```bash
  npx skills add K-Dense-AI/scientific-agent-skills
  ```

  This is a common standards-based installer for supported Agent Skills hosts, including current versions of **Claude Code**, **Claude Cowork**, **Codex**, **Gemini CLI**, **Google Antigravity**, and **Cursor**. Confirm installation paths and optional metadata behavior in your host's current documentation.

  **Option 2: GitHub CLI (`gh skill`)**
  If you use the [GitHub CLI](https://cli.github.com/) (v2.90.0+), you can install skills with [`gh skill`](https://github.blog/changelog/2026-04-16-manage-agent-skills-with-github-cli/):

  ```bash
  **Browse and install interactively**
  gh skill install K-Dense-AI/scientific-agent-skills

  **Install a specific skill directly**
  gh skill install K-Dense-AI/scientific-agent-skills scanpy

  **Target a specific agent host**
  gh skill install K-Dense-AI/scientific-agent-skills --agent cursor
  gh skill install K-Dense-AI/scientific-agent-skills --agent claude-code
  gh skill install K-Dense-AI/scientific-agent-skills --agent codex
  gh skill install K-Dense-AI/scientific-agent-skills --agent gemini
  ```

  `gh skill` automatically installs to the correct directory for your agent host and records provenance metadata for supply chain integrity.

  **Version pinning**
  Pin to a specific release tag or commit SHA for reproducible installs:

  ```bash
  **Pin to a release tag**
  gh skill install K-Dense-AI/scientific-agent-skills --pin v2.71.0

  **Pin to a commit SHA**
  gh skill install K-Dense-AI/scientific-agent-skills --pin abc123def
  ```

  Full and current steps are in the [README](https://github.com/K-Dense-AI/scientific-agent-skills#readme).
usage: "Once you've installed the skills, you can ask your AI agent to execute complex multi-step scientific workflows. Here are some example prompts:\n\n**\U0001F9EA Drug Discovery Pipeline**\n**Goal**: Prioritize EGFR inhibitor candidates for preclinical lung-cancer research\n\n**Prompt**:\n```\nUse available skills you have access to whenever possible. Query ChEMBL for EGFR inhibitors (IC50 < 50nM), analyze structure-activity relationships \nwith RDKit, generate improved analogs with datamol, perform virtual screening with DiffDock \nagainst AlphaFold EGFR structure, search PubMed for resistance mechanisms, check COSMIC for \nmutations, and create visualizations and a comprehensive report.\n```\n\n**Skills Used**: database-lookup, rdkit, datamol, diffdock, paper-lookup, scientific-visualization\n\n---\n\n**\U0001F52C Single-Cell RNA-seq Analysis**\n**Goal**: Comprehensive analysis of 10X Genomics data with public data integration\n\n**Prompt**:\n```\nUse available skills you have access to whenever possible. Load 10X dataset with Scanpy, perform QC and doublet removal, integrate with Cellxgene \nCensus data, identify cell types using NCBI Gene markers, run differential expression with \nPyDESeq2, infer gene regulatory networks with Arboreto, enrich pathways via Reactome/KEGG, \nand identify therapeutic targets with Open Targets.\n```\n\n**Skills Used**: scanpy, cellxgene-census, database-lookup, pydeseq2, arboreto\n\n---\n\n**\U0001F9EC Multi-Omics Biomarker Discovery**\n**Goal**: Integrate RNA-seq, proteomics, and metabolomics to predict patient outcomes\n\n**Prompt**:\n```\nUse available skills you have access to whenever possible. Analyze RNA-seq with PyDESeq2, process mass spec with pyOpenMS, integrate metabolites from \nHMDB/Metabolomics Workbench, map proteins to pathways (UniProt/KEGG), find interactions via \nSTRING, correlate omics layers with statsmodels, build predictive model with scikit-learn, \nand search ClinicalTrials.gov for relevant trials.\n```\n"
---
