---
name: hiyouga/LlamaFactory
kind: repo
url: 'https://github.com/hiyouga/LlamaFactory'
area: AI
addedOn: '2026-12-18'
description: Unified Efficient Fine-Tuning of 100+ LLMs & VLMs (ACL 2024)
tags:
  - agent
  - ai
  - deepseek
  - fine-tuning
  - gemma
whyUseful: |
  **77k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-23.

  Topics: `agent`, `ai`, `deepseek`, `fine-tuning`, `gemma`, `gpt`, `instruction-tuning`, `large-language-models`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Installation**
  > [!IMPORTANT]
  > Installation is mandatory.

  **Install from Source**
  ```bash
  git clone --depth 1 https://github.com/hiyouga/LlamaFactory.git
  cd LlamaFactory
  pip install -e .
  pip install -r requirements/metrics.txt
  ```

  Optional dependencies available: `metrics`, `deepspeed`. Install with: `pip install -e . && pip install -r requirements/metrics.txt -r requirements/deepspeed.txt`

  Additional dependencies for specific features are available in `requirements/`.

  **Install from Docker Image**
  ```bash
  docker run -it --rm --gpus=all --ipc=host hiyouga/llamafactory:latest
  ```

  This image is built on Ubuntu 22.04 (x86\_64), CUDA 12.4, Python 3.11, PyTorch 2.6.0, and Flash-attn 2.7.4.

  Find the pre-built images: https://hub.docker.com/r/hiyouga/llamafactory/tags

  Please refer to [build docker](#build-docker) to build the image yourself.

  Setting up a virtual environment with uv

  Create an isolated Python environment with [uv](https://github.com/astral-sh/uv):

  ```bash
  uv run llamafactory-cli webui
  ```

  For Windows users

  Full and current steps are in the [README](https://github.com/hiyouga/LlamaFactory#readme).
usage: |
  Use the following 3 commands to run LoRA **fine-tuning**, **inference** and **merging** of the Qwen3-4B-Instruct model, respectively.

  ```bash
  llamafactory-cli train examples/train_lora/qwen3_lora_sft.yaml
  llamafactory-cli chat examples/inference/qwen3_lora_sft.yaml
  llamafactory-cli export examples/merge_lora/qwen3_lora_sft.yaml
  ```

  See [examples/README.md](https://github.com/hiyouga/LlamaFactory/blob/main/examples/README.md) for advanced usage (including distributed training).

  > [!TIP]
  > Use `llamafactory-cli help` to show help information.
  >
  > Read [FAQs](https://github.com/hiyouga/LlamaFactory/issues/4614) first if you encounter any problems.
---
