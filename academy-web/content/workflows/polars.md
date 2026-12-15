---
name: pola-rs/polars
kind: repo
url: 'https://github.com/pola-rs/polars'
area: Data science
addedOn: '2026-12-15'
description: 'A very fast DataFrame library written in Rust, with Python bindings and a lazy query engine.'
tags:
  - dataframes
  - python
  - rust
whyUseful: |
  When pandas gets slow or runs out of memory, Polars' lazy API plans the whole query first and runs it
  in parallel on all your cores, often with far less memory.
setup: |
  ```bash
  pip install polars
  ```
usage: |
  Read a Parquet file lazily, filter, group and sort, then run it with `collect()`:

  ```python
  import polars as pl

  top = (
      pl.scan_parquet("orders.parquet")
      .filter(pl.col("status") == "shipped")
      .group_by("customer_id")
      .agg(pl.col("amount").sum().alias("total"))
      .sort("total", descending=True)
      .collect()
  )
  print(top)
  ```
---
