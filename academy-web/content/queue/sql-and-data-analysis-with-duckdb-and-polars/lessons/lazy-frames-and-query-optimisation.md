---
title: "Lazy frames and query optimisation"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Build lazy queries with scan_parquet and run them with collect"
  - "Read an optimised plan and recognise projection and predicate pushdown"
  - "Move data between DuckDB and Polars without copying"
resources:
  - title: "Polars lazy API"
    url: "https://docs.pola.rs/user-guide/lazy/"
    type: documentation
    source: "Polars"
    note: "Lazy frames, optimisations, the query plan and the streaming engine."
  - title: "DuckDB and Polars integration"
    url: "https://duckdb.org/docs/stable/guides/python/polars"
    type: documentation
    source: "DuckDB"
    note: "Querying Polars frames with SQL and returning results as Polars."
videos:
  - youtubeId: "Cl7Lkca0gzE"
    title: "Polars Eager API and Lazy API"
    channel: "Super Data Science: ML & AI Podcast with Jon Krohn"
  - youtubeId: "jGUQtWgUiVc"
    title: "Query Profiling in Polars"
    channel: "PyCharm, a JetBrains IDE"
quiz:
  - question: "What does pl.scan_parquet(path) read from disk?"
    options:
      - "The whole file, immediately"
      - "Nothing yet, apart from the file's schema; it returns a LazyFrame plan"
      - "Only the first 1,000 rows"
    answer: 1
    explanation: "A LazyFrame is a plan. Data is read only when you call collect(), and then only what the optimised plan needs."
  - question: "In the plan, 'PROJECT 2/5 COLUMNS' means:"
    options:
      - "Two of the five columns will be read from the file"
      - "The result will have two rows"
      - "Two files out of five are scanned"
    answer: 0
    explanation: "This is projection pushdown. The query uses only device and event, so the other three columns are never read."
  - question: "Why can a lazy query be faster than the same eager code, even on one file?"
    options:
      - "Lazy mode uses a GPU"
      - "The optimiser reads fewer columns, filters during the scan and avoids building intermediate frames"
      - "Lazy mode skips the group_by"
    answer: 1
    explanation: "Eager code materialises each step in full. The optimiser sees the whole query and does only the work the final result needs."
exercises:
  - title: "Read a plan before you run it"
    prompt: |
      Write a lazy query on `events.parquet` that counts the distinct customers with at least
      one mobile event. Print its `explain()` before collecting it. How many columns will be
      read, and where does the filter happen? Then collect it. What does the answer tell you
      about how customers use the shop?
    hint: "pl.scan_parquet(...).filter(pl.col('device') == 'mobile').select(pl.col('customer_id').n_unique())"
    solution: |
      ```python
      q = (pl.scan_parquet("data/raw/events.parquet")
             .filter(pl.col("device") == "mobile")
             .select(pl.col("customer_id").n_unique()))
      print(q.explain())
      print(q.collect())
      ```
      The plan shows `PROJECT 2/5 COLUMNS` (device and customer_id) and
      `SELECTION: col("device") == "mobile"` inside the Parquet scan, so the filter runs
      while the file is read. The answer is 19,992 of the 20,000 customers: almost everyone has
      used the shop on a phone at least once. A problem with mobile checkout therefore touches
      nearly the whole customer base, which matters for the next lesson.
---

So far every Polars line ran as soon as Python reached it. That is called **eager**
execution. Polars also has a **lazy** mode, where you describe the whole query first and let an
optimiser plan it. For files of any real size, lazy is the mode to use.

## Eager and lazy

```python
df = pl.read_parquet(path)        # eager: reads the whole file into memory now
lf = pl.scan_parquet(path)        # lazy: reads only the schema and returns a LazyFrame
```

A `LazyFrame` has the same methods as a `DataFrame`: `filter`, `with_columns`, `group_by`,
`join` and so on. Each one adds a step to a plan instead of doing work. `collect()` hands the
plan to the optimiser and runs it. You can turn an eager frame into a lazy one with `.lazy()`,
and `explain()` prints the plan the optimiser chose.

## What the optimiser does

- **Projection pushdown:** read only the columns the query uses.
- **Predicate pushdown:** apply filters while scanning the file, and skip whole blocks of a
  Parquet file whose stored minimum and maximum values cannot match.
- **Simplifying expressions** and removing steps whose results are never used.
- **Reordering joins and filters** so that less data flows through expensive steps.
- **Common subexpression elimination:** compute a repeated expression once.

DuckDB does all of these for SQL too. That is why both tools can be fast without you
writing clever code.

## Measuring it

`lazy.py` runs the same question three ways: how many purchase events came from each device?

```python title="lazy.py"
"""Lazy Polars: let the query optimiser read only what it needs, and compare with eager and DuckDB."""
import time

import duckdb
import polars as pl

PATH = "data/raw/events.parquet"


def timed(label, fn, repeat=5):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    print(f"{label:<28} {best * 1000:7.1f} ms")
    return out


def eager():
    df = pl.read_parquet(PATH)                       # reads every column and row first
    return (df.filter(pl.col("event") == "purchase")
              .group_by("device").agg(purchases=pl.len()).sort("device"))


def lazy():
    return (pl.scan_parquet(PATH)                    # builds a plan, reads nothing yet
              .filter(pl.col("event") == "purchase")
              .group_by("device").agg(purchases=pl.len()).sort("device")
              .collect())


def with_duckdb():
    return duckdb.sql(f"""
        SELECT device, count(*) AS purchases FROM read_parquet('{PATH}')
        WHERE event = 'purchase' GROUP BY device ORDER BY device
    """).pl()                                        # results straight into a Polars frame


print(timed("eager read_parquet", eager))
timed("lazy scan_parquet", lazy)
timed("DuckDB on the same file", with_duckdb)

print("\nOptimised plan:")
print(pl.scan_parquet(PATH)
        .filter(pl.col("event") == "purchase")
        .group_by("device").agg(purchases=pl.len())
        .explain())

# DuckDB can also query a Polars DataFrame in memory by its variable name.
events = pl.read_parquet(PATH, columns=["session_id", "device"])
print(duckdb.sql("SELECT device, count(DISTINCT session_id) AS sessions FROM events GROUP BY device ORDER BY device"))
```

`timed` runs each version five times and keeps the fastest, which removes most of the noise
from file caching and other programs. The last part shows the two tools working together.
`duckdb.sql(...).pl()` returns a Polars frame. DuckDB can also query a Polars frame directly,
and finds `events` by its Python variable name. Both use the Arrow memory layout, so neither
direction copies the data.

```bash title="terminal"
uv run lazy.py
```

```text title="output"
eager read_parquet              18.8 ms
shape: (2, 2)
┌─────────┬───────────┐
│ device  ┆ purchases │
│ ---     ┆ ---       │
│ str     ┆ u32       │
╞═════════╪═══════════╡
│ desktop ┆ 19396     │
│ mobile  ┆ 12154     │
└─────────┴───────────┘
lazy scan_parquet                3.8 ms
DuckDB on the same file          6.8 ms

Optimised plan:
AGGREGATE[maintain_order: false]
  [len().alias("purchases")] BY [col("device")]
  FROM
  simple π 1/1 ["device"]
    Parquet SCAN [data/raw/events.parquet]
    PROJECT 2/5 COLUMNS
    SELECTION: col("event") == "purchase"
    ESTIMATED ROWS: 1076951
┌─────────┬──────────┐
│ device  │ sessions │
│ varchar │  int64   │
├─────────┼──────────┤
│ desktop │   135201 │
│ mobile  │   164799 │
└─────────┴──────────┘
```

Your times will differ, but the pattern should hold: the lazy query takes about a fifth of the
eager time, and DuckDB is close to lazy Polars. The eager version reads all five columns of
over a million rows and then filters. The lazy version reads two columns and filters during the
scan.

## Reading the plan

Plans read from the bottom up. At the bottom is the `Parquet SCAN`. Its two notes are the
optimisations at work:

- `PROJECT 2/5 COLUMNS`: only `event` and `device` are read.
- `SELECTION: col("event") == "purchase"`: the filter runs inside the scan.

Above that, `simple π 1/1 ["device"]` keeps only the device column after filtering, and
`AGGREGATE` counts per device. Compare it with the plan before optimisation, from
`explain(optimized=False)`:

```text title="unoptimised plan"
AGGREGATE[maintain_order: false]
  [len()] BY [col("device")]
  FROM
  FILTER col("event") == "purchase"
  FROM
    Parquet SCAN [data/raw/events.parquet]
    PROJECT */5 COLUMNS
    ESTIMATED ROWS: 1076951
```

Without optimisation, every column is read and the filter is a separate step. If a query is
slower than you expect, read its plan first. A filter that does not appear inside the scan
usually means it uses something the optimiser cannot push down, such as a Python function
called on each row.

## When data does not fit in memory

For files larger than your RAM, `collect(engine="streaming")` processes the data in batches,
and `sink_parquet(path)` writes the result straight to a file without ever holding it all in
memory. DuckDB does the same automatically, spilling to disk when it needs to. At ShopLens size
you will not need either, but it is good to know that the same code keeps working when the
data grows a hundred times.

## Mistakes that undo the optimiser

A few habits quietly turn a lazy query back into slow work:

- **Collecting early.** Calling `collect()` halfway through a chain, then `.lazy()` again,
  splits one plan into two, and the optimiser cannot push filters across the break.
- **Python functions on rows.** `map_elements` runs a Python function on each value, one at a
  time, and blocks pushdown. Look for a built-in expression first. There are hundreds, under
  `.str`, `.dt`, `.list` and the rest.
- **Reading CSV again and again.** A CSV has no column statistics and must be parsed every
  time. Convert large CSV files to Parquet once, with `pl.scan_csv(...).sink_parquet(...)`, and
  query the Parquet file from then on.

## A rule of thumb

Use `scan_*` and lazy queries in scripts and pipelines. Use eager frames for quick
exploration in a notebook, where seeing each step's result matters more than speed. Whichever
you use, keep the files in Parquet. The pushdown tricks only work fully on a columnar format
with statistics.
