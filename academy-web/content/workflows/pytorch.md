---
name: pytorch/pytorch
kind: repo
url: 'https://github.com/pytorch/pytorch'
area: AI
addedOn: '2026-12-22'
description: Tensors and Dynamic neural networks in Python with strong GPU acceleration
tags:
  - autograd
  - deep-learning
  - gpu
  - machine-learning
  - neural-network
whyUseful: |
  **106k stars** on GitHub, written mostly in Python, last updated 2026-12-23.

  Topics: `autograd`, `deep-learning`, `gpu`, `machine-learning`, `neural-network`, `numpy`, `python`, `tensor`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Binaries**
  Commands to install binaries via Conda or pip wheels are on our website: [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

  **NVIDIA Jetson Platforms**
  Python wheels for NVIDIA's Jetson Nano, Jetson TX1/TX2, Jetson Xavier NX/AGX, and Jetson AGX Orin are provided [here](https://forums.developer.nvidia.com/t/pytorch-for-jetson-version-1-10-now-available/72048) and the L4T container is published [here](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/l4t-pytorch)

  They require JetPack 4.2 and above, and [@dusty-nv](https://github.com/dusty-nv) and [@ptrblck](https://github.com/ptrblck) are maintaining them.

  **From Source**
  **Prerequisites**
  If you are installing from source, you will need:
  - Python 3.11 or later
  - A compiler that fully supports C++20, such as clang or gcc (gcc 11.3.0 or newer is required, on Linux)
  - Visual Studio or Visual Studio Build Tool (Windows only)
  - At least 10 GB of free disk space
  - 30-60 minutes for the initial build (subsequent rebuilds are much faster)

  \* PyTorch CI uses Visual C++ BuildTools, which come with Visual Studio Enterprise,
  Professional, or Community Editions. You can also install the build tools from
  https://visualstudio.microsoft.com/visual-cpp-build-tools/. The build tools *do not*
  come with Visual Studio Code by default.

  An example of environment setup is shown below:

  * Linux:

  ```bash
  $ source /bin/activate
  $ conda create -y -n 
  $ conda activate 
  ```
  * Windows:

  ```bash
  $ source \Scripts\activate.bat
  $ conda create -y -n 
  $ conda activate 
  $ call "C:\Program Files\Microsoft Visual Studio\\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
  ```

  Full and current steps are in the [README](https://github.com/pytorch/pytorch#readme).
usage: |
  Pointers to get you started:
  - [Tutorials: get you started with understanding and using PyTorch](https://pytorch.org/tutorials/)
  - [Examples: easy to understand PyTorch code across all domains](https://github.com/pytorch/examples)
  - [The API Reference](https://pytorch.org/docs/)
  - [Glossary](https://github.com/pytorch/pytorch/blob/main/GLOSSARY.md)
---
