---
name: keras-team/keras
kind: repo
url: 'https://github.com/keras-team/keras'
area: AI
addedOn: '2026-12-27'
description: Deep Learning for humans
tags:
  - data-science
  - deep-learning
  - jax
  - machine-learning
  - neural-networks
whyUseful: |
  **65k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-23.

  Topics: `data-science`, `deep-learning`, `jax`, `machine-learning`, `neural-networks`, `python`, `pytorch`, `tensorflow`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Install with pip**
  Keras 3 is available on PyPI as `keras`. Note that Keras 2 remains available as the `tf-keras` package.

  1. Install `keras`:

  ```
  pip install keras --upgrade
  ```

  2. Install backend package(s).

  To use `keras`, you should also install the backend of choice: `tensorflow`, `jax`, or `torch`. Additionally,
  The `openvino` backend is available with support for model inference only.

  3. (Optional) Install remote file access support.

  To save to and load from Google Cloud Storage (`gs://` paths) without TensorFlow, install the `gcs` extra:

  ```
  pip install "keras[gcs]"
  ```

  **Local installation**
  **Minimal installation**
  Keras 3 is compatible with Linux and macOS systems. For Windows users, we recommend using WSL2 to run Keras.
  To install a local development version:

  1. Install dependencies:

  ```
  pip install -r requirements.txt
  ```

  2. Run installation command from the root directory.

  ```
  python pip_build.py --install
  ```

  Full and current steps are in the [README](https://github.com/keras-team/keras#readme).
usage: |
  The [README](https://github.com/keras-team/keras#readme) shows how to use it, with examples.
---
