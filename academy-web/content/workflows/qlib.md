---
name: microsoft/qlib
kind: repo
url: 'https://github.com/microsoft/qlib'
area: AI
addedOn: '2026-12-31'
description: 'Qlib is an AI-oriented Quant investment platform that aims to use AI tech to empower Quant Research, from exploring ideas to implementing productions.'
tags:
  - algorithmic-trading
  - auto-quant
  - deep-learning
  - finance
  - fintech
whyUseful: |
  **52k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-09.

  Topics: `algorithmic-trading`, `auto-quant`, `deep-learning`, `finance`, `fintech`, `investment`, `machine-learning`, `paper`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  This quick start guide tries to demonstrate
  1. It's very easy to build a complete Quant research workflow and try your ideas with _Qlib_.
  2. Though with *public data* and *simple models*, machine learning technologies **work very well** in practical Quant investment.

  Here is a quick **[demo](https://terminalizer.com/view/3f24561a4470)** shows how to install ``Qlib``, and run LightGBM with ``qrun``. **But**, please make sure you have already prepared the data following the [instruction](#data-preparation).

  **Installation**
  This table demonstrates the supported Python version of `Qlib`:
  |               | install with pip      | install from source  |        plot        |
  | ------------- |:---------------------:|:--------------------:|:------------------:|
  | Python 3.8    | :heavy_check_mark:    | :heavy_check_mark:   | :heavy_check_mark: |
  | Python 3.9    | :heavy_check_mark:    | :heavy_check_mark:   | :heavy_check_mark: |
  | Python 3.10   | :heavy_check_mark:    | :heavy_check_mark:   | :heavy_check_mark: |
  | Python 3.11   | :heavy_check_mark:    | :heavy_check_mark:   | :heavy_check_mark: |
  | Python 3.12   | :heavy_check_mark:    | :heavy_check_mark:   | :heavy_check_mark: |

  **Note**: 
  1. **Conda** is suggested for managing your Python environment. In some cases, using Python outside of a `conda` environment may result in missing header files, causing the installation failure of certain packages.
  2. Please pay attention that installing cython in Python 3.6 will raise some error when installing ``Qlib`` from source. If users use Python 3.6 on their machines, it is recommended to *upgrade* Python to version 3.8 or higher, or use `conda`'s Python to install ``Qlib`` from source.

  **Install with pip**
  Users can easily install ``Qlib`` by pip according to the following command.

  ```bash
    pip install pyqlib
  ```

  **Note**: pip will install the latest stable qlib. However, the main branch of qlib is in active development. If you want to test the latest scripts or functions in the main branch. Please install qlib with the methods below.

  **Install from source**
  Also, users can install the latest dev version ``Qlib`` by the source code according to the following steps:

  * Before installing ``Qlib`` from source, users need to install some dependencies:

    ```bash
    pip install numpy
    pip install --upgrade cython
    ```

  Full and current steps are in the [README](https://github.com/microsoft/qlib#readme).
usage: |
  All the models listed above are runnable with ``Qlib``. Users can find the config files we provide and some details about the model through the [benchmarks](https://github.com/microsoft/qlib/blob/main/examples/benchmarks) folder. More information can be retrieved at the model files listed above.

  `Qlib` provides three different ways to run a single model, users can pick the one that fits their cases best:
  - Users can use the tool `qrun` mentioned above to run a model's workflow based from a config file.
  - Users can create a `workflow_by_code` python script based on the [one](https://github.com/microsoft/qlib/blob/main/examples/workflow_by_code.py) listed in the `examples` folder.

  - Users can use the script [`run_all_model.py`](https://github.com/microsoft/qlib/blob/main/examples/run_all_model.py) listed in the `examples` folder to run a model. Here is an example of the specific shell command to be used: `python run_all_model.py run --models=lightgbm`, where the `--models` arguments can take any number of models listed above(the available models can be found  in [benchmarks](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/)). For more use cases, please refer to the file's [docstrings](https://github.com/microsoft/qlib/blob/main/examples/run_all_model.py).
      - **NOTE**: Each baseline has different environment dependencies, please make sure that your python version aligns with the requirements(e.g. TFT only supports Python 3.6~3.7 due to the limitation of `tensorflow==1.15.0`)
---
