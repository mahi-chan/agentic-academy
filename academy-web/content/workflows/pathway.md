---
name: pathwaycom/pathway
kind: repo
url: 'https://github.com/pathwaycom/pathway'
area: Data science
addedOn: '2026-12-19'
description: 'Python ETL framework for stream processing, real-time analytics, LLM pipelines, and RAG.'
tags:
  - batch-processing
  - data-analytics
  - data-pipelines
  - data-processing
  - dataflow
whyUseful: |
  **62k stars** on GitHub, written mostly in Python, last updated 2026-12-23.

  Topics: `batch-processing`, `data-analytics`, `data-pipelines`, `data-processing`, `dataflow`, `etl`, `etl-framework`, `iot-analytics`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Installation**
  Pathway Live Data Framework requires Python 3.10 or above.

  You can install the current release of Pathway Live Data Framework using `pip`:

  ```
  $ pip install -U pathway
  ```

  To get new features and fixes before the next release, you can install the latest nightly build:

  ```
  $ pip install --pre -U --no-cache-dir --extra-index-url https://packages.pathway.com/966431ef6ba pathway
  ```

  Nightly builds are produced from the development branch and may be less stable than releases.

  ⚠️ Pathway Live Data Framework is available on MacOS and Linux. Users of other systems should run Pathway Live Data Framework on a Virtual Machine.

  **Example: computing the sum of positive values in real time.**
  ```python
  import pathway as pw

  **Define the schema of your data (Optional)**
  class InputSchema(pw.Schema):
    value: int

  **Connect to your data using connectors**
  input_table = pw.io.csv.read(
    "./input/",
    schema=InputSchema
  )

  #Define your operations on the data
  filtered_table = input_table.filter(input_table.value>=0)
  result_table = filtered_table.reduce(
    sum_value = pw.reducers.sum(filtered_table.value)
  )

  **Load your results to external systems**
  pw.io.jsonlines.write(result_table, "output.jsonl")

  **Run the computation**
  pw.run()
  ```

  Full and current steps are in the [README](https://github.com/pathwaycom/pathway#readme).
usage: |
  ```python
  import pathway as pw

  **Define the schema of your data (Optional)**
  class InputSchema(pw.Schema):
    value: int

  **Connect to your data using connectors**
  input_table = pw.io.csv.read(
    "./input/",
    schema=InputSchema
  )

  #Define your operations on the data
  filtered_table = input_table.filter(input_table.value>=0)
  result_table = filtered_table.reduce(
    sum_value = pw.reducers.sum(filtered_table.value)
  )

  **Load your results to external systems**
  pw.io.jsonlines.write(result_table, "output.jsonl")

  **Run the computation**
  pw.run()
  ```

  Run Pathway Live Data Framework [in Google Colab](https://colab.research.google.com/drive/1aBIJ2HCng-YEUOMrr0qtj0NeZMEyRz55?usp=sharing).

  You can find more examples [here](https://github.com/pathwaycom/pathway/tree/main/examples).
---
