---
name: NVIDIA/cudf
kind: repo
url: 'https://github.com/NVIDIA/cudf'
area: Data science
addedOn: '2026-12-23'
description: cuDF - GPU DataFrame Library
tags:
  - arrow
  - cpp
  - cuda
  - cudf
  - dask
whyUseful: |
  **9.8k stars** on GitHub, written mostly in C++, Apache-2.0 license, last updated 2026-12-23.

  Topics: `arrow`, `cpp`, `cuda`, `cudf`, `dask`, `data-analysis`, `data-science`, `dataframe`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **System Requirements**
  Operating System, GPU driver, and supported CUDA version information can be found at the [system requirements](https://docs.nvidia.com/datascience/install/#system-req)

  **pip**
  A stable release of each cudf library is available on PyPI. You will need to match the major version number of your installed CUDA version with a `-cu##` suffix when installing from PyPI.

  A development version of each library is available as a nightly release by including the `-i https://pypi.anaconda.org/rapidsai-wheels-nightly/simple/` index.

  ```bash
  **CUDA 13**
  pip install libcudf-cu13
  pip install pylibcudf-cu13
  pip install cudf-cu13
  pip install cudf-polars-cu13
  pip install dask-cudf-cu13

  **CUDA 12**
  pip install libcudf-cu12
  pip install pylibcudf-cu12
  pip install cudf-cu12
  pip install cudf-polars-cu12
  pip install dask-cudf-cu12
  ```

  **conda**
  A stable release of each cudf library is available to be installed with the conda package manager by specifying the `-c rapidsai` channel.

  A development version of each library is available as a nightly release by specifying the `-c rapidsai-nightly` channel instead.

  ```bash
  conda install -c rapidsai libcudf
  conda install -c rapidsai pylibcudf
  conda install -c rapidsai cudf
  conda install -c rapidsai cudf-polars
  conda install -c rapidsai dask-cudf
  ```

  **source**
  To install cuDF from source, please follow [the contribution guide](https://github.com/NVIDIA/cudf/blob/main/CONTRIBUTING.md#setting-up-your-build-environment) detailing

  Full and current steps are in the [README](https://github.com/NVIDIA/cudf#readme).
usage: |
  The following examples showcase reading a parquet file, dropping missing rows with a null value,
  and performing a groupby aggregation on the data.

  **cudf**
  `import cudf` and the APIs are largely similar to pandas.

  ```python
  import cudf

  df = cudf.read_parquet("data.parquet")
  df.dropna().groupby(["A", "B"]).mean()
  ```

  **cudf.pandas**
  With a Python file containing pandas code:

  ```python
  import pandas as pd

  df = pd.read_parquet("data.parquet")
  df.dropna().groupby(["A", "B"]).mean()
  ```

  Use cudf.pandas by invoking `python` with `-m cudf.pandas`

  ```bash
  $ python -m cudf.pandas script.py
  ```

  If running the pandas code in an interactive Jupyter environment, call `%load_ext cudf.pandas` before
  importing pandas.

  ```python
  In [1]: %load_ext cudf.pandas

  In [2]: import pandas as pd

  In [3]: df = pd.read_parquet("data.parquet")

  In [4]: df.dropna().groupby(["A", "B"]).mean()
  ```
---
