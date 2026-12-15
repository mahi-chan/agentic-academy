---
name: duckdb/duckdb
kind: repo
url: 'https://github.com/duckdb/duckdb'
area: Data science
addedOn: '2026-12-15'
description: An in-process analytical SQL database that queries CSV and Parquet files directly.
tags:
  - sql
  - analytics
  - parquet
whyUseful: |
  Lets you run fast SQL over local files on a laptop with no server, which makes it a good fit for
  exploring datasets before you load them anywhere else.
setup: |
  ```bash
  # Command-line tool on Linux and macOS
  curl https://install.duckdb.org | bash

  # Python package
  pip install duckdb
  ```

  On Windows, install the command-line tool with `winget install DuckDB.cli`.
usage: |
  Point a query at a file in the `FROM` clause:

  ```sql
  SELECT * FROM 'myfile.csv';
  SELECT status, count(*) AS n FROM 'orders.parquet' GROUP BY status;
  ```

  From Python: `import duckdb; duckdb.sql("SELECT * FROM 'orders.parquet'").show()`
---
