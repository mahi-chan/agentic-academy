---
title: "Why DuckDB and Polars for data analysis"
type: concept
estimatedMinutes: 35
objectives:
  - "Explain the difference between transactional and analytical workloads"
  - "Describe what columnar, in-process engines do differently from a spreadsheet or pandas"
  - "Choose between SQL in DuckDB and expressions in Polars for a given question"
resources:
  - title: "Why DuckDB"
    url: "https://duckdb.org/why_duckdb"
    type: documentation
    source: "DuckDB"
    note: "The project's own short case for an in-process analytical database."
  - title: "Polars user guide"
    url: "https://docs.pola.rs/user-guide/getting-started/"
    type: documentation
    source: "Polars"
    note: "Start here for expressions, contexts and the lazy API."
videos:
  - youtubeId: "9OFzOvV-to4"
    title: "In-Process Analytical Data Management with DuckDB - posit::conf(2023)"
    channel: "Posit PBC"
quiz:
  - question: "Which query is an analytical workload rather than a transactional one?"
    options:
      - "Insert one new order when a customer pays"
      - "Total revenue per product category over the last 18 months"
      - "Update one customer's email address"
    answer: 1
    explanation: "Analytical queries read many rows and a few columns to compute aggregates. Transactional queries touch one or a few rows at a time."
  - question: "Why does a columnar file such as Parquet make 'sum of amount by month' fast?"
    options:
      - "It stores each column together, so the engine reads only the two columns it needs"
      - "It keeps every row in memory at all times"
      - "It sorts the data by every column"
    answer: 0
    explanation: "With columns stored together, a query that needs two of five columns reads roughly two fifths of the data, and similar values compress well."
  - question: "What does 'in-process' mean for DuckDB?"
    options:
      - "It needs a separate database server running on another machine"
      - "It runs inside your Python program, like a library, with no server to install"
      - "It can only read data that fits in a spreadsheet"
    answer: 1
    explanation: "DuckDB is imported like any Python package. Queries run in your own process, on your own files."
exercises:
  - title: "Pick the tool"
    prompt: |
      For each task, say whether you would start in DuckDB SQL or in Polars, and why:
      1. A colleague sends you a SQL query that worked on the company warehouse and asks
         whether it gives the same answer on last month's Parquet export.
      2. You need to add ten derived columns, each a small formula, and pass the result to
         a plotting library.
      3. You want to join five tables and filter on a date range, then share the query in a
         pull request so a reviewer can read it.
    hint: "Both tools can do all three. Think about who reads the code and where it came from."
    solution: |
      1. DuckDB: the query is already SQL, and DuckDB's dialect is close to PostgreSQL, so you
         can run it almost unchanged against the Parquet file.
      2. Polars: with_columns takes a list of expressions, each one short and testable, and
         the DataFrame goes straight to Matplotlib or another library.
      3. Either works. SQL is often easier for a mixed audience to review because most
         analysts read it. Polars is a good choice if the rest of the project is Python.
      There is no single right answer: the course uses both, and moves data between them
      without copying.
---

Most real data work is not machine learning. It is answering questions: how much did we sell,
who comes back, where do people give up. This course teaches you to answer those questions
quickly and correctly with two modern tools, DuckDB and Polars, on data that is big enough to
need them but small enough to live on your laptop.

## Two kinds of database work

Databases do two very different jobs.

A **transactional** workload (often called OLTP) handles many small reads and writes: insert an
order, update an address, look up one customer by id. Systems such as PostgreSQL and MySQL are
built for this. They store each row together, so fetching or changing one row is cheap.

An **analytical** workload (OLAP) reads a lot of rows but only a few columns, and computes
aggregates: revenue per month, the median gap between orders, retention by cohort. Here the
row layout works against you, because the engine has to read every column of every row just to
sum one of them.

Analytical engines store data **by column**. All the order dates sit together, then all the
statuses, then all the amounts. A query that needs two columns out of five reads about two
fifths of the data. Values in a column look alike, so they compress well, and the engine can
process them in batches of thousands at a time with fast CPU instructions. This is called
vectorised execution, and it is why both tools in this course can scan a million rows in a few
milliseconds.

## DuckDB: SQL that runs inside your program

DuckDB is an analytical SQL database that runs **in-process**. You install it with
`uv add duckdb`, import it, and query. There is no server, no user accounts and no network.
It reads CSV, Parquet and JSON files directly, it can save a database to a single file, and it
can query a pandas or Polars DataFrame that is already in memory by using the variable's name.

Its SQL dialect is close to PostgreSQL, with useful additions you will meet in this course:
`GROUP BY ALL`, `QUALIFY` for filtering on window functions, `PIVOT`, `ANTI JOIN`, and
`FILTER` clauses on aggregates. SQL is worth learning well because it is the shared language of
analysts, data engineers and almost every warehouse, from BigQuery to Snowflake.

## Polars: a DataFrame library built around expressions

Polars is a DataFrame library written in Rust with a Python interface. Instead of indexing
columns and looping, you write **expressions** such as
`(pl.col("quantity") * pl.col("unit_price")).sum()` and hand them to a **context** such as
`select`, `with_columns`, `filter` or `group_by`. Polars runs independent expressions in
parallel on all your CPU cores.

Polars also has a **lazy** mode. You describe the whole query first, then call `collect()`.
Before running anything, the optimiser rewrites the plan: it reads only the columns you use,
pushes filters into the file scan, and reorders steps. You will measure the effect in module 4.

## Which one when?

You will use both throughout the course, and switch between them freely:

- Reach for **DuckDB** when the question is naturally a query: joins, grouping, window
  functions, and anything you want analysts or a warehouse to run unchanged.
- Reach for **Polars** when the work is a sequence of transformations in Python: many derived
  columns, conditional logic, reshaping, or handing data to plotting and modelling code.
- Move between them freely. `duckdb.sql(...).pl()` returns a Polars DataFrame, and DuckDB can
  query a Polars DataFrame by name. Both use the Apache Arrow memory format, so these handoffs
  usually need no copying.

Pandas is still everywhere and worth knowing. For analysis at this scale, though, DuckDB and
Polars are usually much faster and use less memory, and their APIs push you toward code that
is easier to reason about.

## The project: ShopLens

You will analyse **ShopLens**, an online shop with customers in six countries. A script in the
next lesson generates the data, so everyone gets identical numbers and you can check yours
against the lessons:

- `customers`: 20,000 sign-ups with an acquisition channel and a country
- `products`: 300 products in six categories
- `orders` and `order_items`: about 46,000 orders over 18 months
- `events`: about a million website events from 300,000 browsing sessions

The data has real patterns hidden in it, like a November sale, channels that retain very
differently, and a checkout problem on one device. It also has deliberate quality problems,
just like data at work. By the end you will have found all of them and built a pipeline that
turns the raw files into clean tables, a chart and a report you could hand to a manager.

The talk below, from posit::conf 2023, explains the thinking behind in-process analytics.
Watch it now or after the next lesson.
