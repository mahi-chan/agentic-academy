---
name: Comfy-Org/ComfyUI
kind: repo
url: 'https://github.com/Comfy-Org/ComfyUI'
area: AI
addedOn: '2026-12-18'
description: 'The most powerful and modular diffusion model GUI, api and backend with a graph/nodes interface. The fastest local inference engine in the world.'
tags:
  - ai
  - comfy
  - comfyui
  - python
  - pytorch
whyUseful: |
  **153k stars** on GitHub, written mostly in Python, GPL-3.0 license, last updated 2026-12-23.

  Topics: `ai`, `comfy`, `comfyui`, `python`, `pytorch`, `stable-diffusion`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **[Comfy Desktop](https://www.comfy.org/download) is the recommended way to install ComfyUI**
  It is the easiest and best way to get started, on Windows and macOS.

  Other paths:

  - **[Windows Portable](https://github.com/Comfy-Org/ComfyUI/blob/master/docs/installation.md#windows-portable)** for a self-contained build you can unzip and run.
  - **[Comfy Cloud](https://www.comfy.org/cloud)** if you would rather not run it locally at all.
  - **[comfy-cli](https://www.comfy.org/cli)** if you prefer a CLI: `pip install comfy-cli && comfy install`.
  - **[Developer Platform](https://www.comfy.org/platform)** if you are deploying a workflow as a production API endpoint rather than running the app yourself.
  - **Manual install**, below, when you need control over your Python and Torch versions.

  **Manual install**
  First you need a python environment with a working pytorch, you can find instructions for that in the [docs/installation.md](https://github.com/Comfy-Org/ComfyUI/blob/master/docs/installation.md).

  ```bash
  git clone https://github.com/Comfy-Org/ComfyUI.git
  cd ComfyUI
  pip install -r requirements.txt
  python main.py
  ```

  Python 3.12 to 3.14 are recommended. Python 3.15 works but there may be dependency and custom nodes issues. torch 2.7 is minimally supported and cu130 or above is required on Nvidia 20 series and above; if your pytorch is more than 6 months old, please update it.

  Put your checkpoints in `models/checkpoints` and your VAE in `models/vae`.

  **[docs/installation.md](https://github.com/Comfy-Org/ComfyUI/blob/master/docs/installation.md) has the full detail:** PyTorch commands
  for NVIDIA, AMD ROCm on Linux and Windows, Intel Arc, Apple Silicon, Huawei Ascend NPU,
  Cambricon MLU and Iluvatar Corex, plus ComfyUI-Manager setup, portable builds, previews
  and TLS.

  Full and current steps are in the [README](https://github.com/Comfy-Org/ComfyUI#readme).
usage: |
  The [README](https://github.com/Comfy-Org/ComfyUI#readme) shows how to use it, with examples.
---
