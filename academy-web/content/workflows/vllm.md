---
name: vllm-project/vllm
kind: repo
url: 'https://github.com/vllm-project/vllm'
area: AI
addedOn: '2026-12-19'
description: A high-throughput and memory-efficient inference and serving engine for LLMs
tags:
  - amd
  - blackwell
  - cuda
  - deepseek
  - deepseek-v3
whyUseful: |
  **99k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-23.

  Topics: `amd`, `blackwell`, `cuda`, `deepseek`, `deepseek-v3`, `gpt`, `gpt-oss`, `inference`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

  ```bash
  uv pip install vllm
  vllm download-kernels  # precompiled kernels for faster startup
  ```

  Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

  Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

  - [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
  - [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
  - [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

  Full and current steps are in the [README](https://github.com/vllm-project/vllm#readme).
usage: |
  The [README](https://github.com/vllm-project/vllm#readme) shows how to use it, with examples.
---
