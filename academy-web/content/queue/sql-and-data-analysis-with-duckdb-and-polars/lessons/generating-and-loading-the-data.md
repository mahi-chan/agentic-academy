---
title: "Generating and loading the ShopLens data"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Set up a uv project with DuckDB and Polars"
  - "Generate a reproducible synthetic dataset and save it as CSV and Parquet"
  - "Load raw files into a DuckDB database file and inspect tables and types"
resources:
  - title: "DuckDB Python API"
    url: "https://duckdb.org/docs/stable/clients/python/overview"
    type: documentation
    source: "DuckDB"
    note: "Connections, con.sql versus con.execute, and converting results."
  - title: "Apache Parquet"
    url: "https://parquet.apache.org/docs/"
    type: documentation
    source: "Apache Software Foundation"
    note: "How the columnar file format used throughout the course works."
quiz:
  - question: "Why does make_data.py create its random generator with a fixed seed?"
    options:
      - "It makes the script run faster"
      - "So every run, and every learner, gets exactly the same data and numbers"
      - "Parquet files require a seed"
    answer: 1
    explanation: "A seeded generator produces the same sequence every time, so your results can be checked against the lessons and against yourself next week."
  - question: "What does read_parquet('data/raw/orders.parquet') do inside a DuckDB query?"
    options:
      - "Converts the file to CSV first"
      - "Reads the file directly as if it were a table"
      - "Uploads the file to a server"
    answer: 1
    explanation: "DuckDB treats files as tables. You can even write FROM 'data/raw/orders.parquet' without the function."
  - question: "Why does load.py use CREATE OR REPLACE TABLE?"
    options:
      - "So the script can be run again without failing because the tables already exist"
      - "Because CREATE TABLE is not supported in DuckDB"
      - "To make the tables read-only"
    answer: 0
    explanation: "A script you can rerun safely is called idempotent. Every step in this course is written that way."
exercises:
  - title: "Query a file without loading it"
    prompt: |
      Without using the database file, count the events and the customers with no country
      straight from the raw files. Write one query against `data/raw/events.parquet` and one
      against `data/raw/customers.csv`, using `duckdb.sql(...)`.
    hint: "In DuckDB a quoted file path can stand where a table name goes."
    solution: |
      ```python
      import duckdb
      print(duckdb.sql("SELECT count(*) FROM 'data/raw/events.parquet'"))
      print(duckdb.sql("SELECT count(*) FROM 'data/raw/customers.csv' WHERE country IS NULL"))
      ```
      The first prints 1,076,951 and the second 204, which is about 1% of the 20,000
      customers. Querying files directly is handy for a quick look. A database file is better
      when you will run many queries, because the data is parsed and typed once.
---

In this lesson you create the project, generate the ShopLens data and load it into a DuckDB
database file. By the end you will have five tables and a first look at each.

## Set up the project

Make one folder for the whole course with [uv](https://docs.astral.sh/uv/):

```bash title="terminal"
uv init shoplens && cd shoplens
uv add duckdb polars pyarrow numpy matplotlib
```

PyArrow lets DuckDB hand results to Polars. NumPy is used only by the data generator, and
Matplotlib draws the chart in module 6. The code was tested with Python 3.13, DuckDB 2.0
and Polars 2.2. It should also run on DuckDB 1.1 and Polars 1.0 or newer, though those were not tested.

## Generate the data

Real company data cannot be shared, and public datasets rarely have every pattern this course
needs. So you generate your own. The script below builds the five tables with NumPy, seeded so
that everyone gets the same rows. Read the comments, because they tell you what you will
later discover with SQL. Treat them as spoilers you are allowed to forget.

```python title="make_data.py"
"""Generate a realistic online shop: customers, products, orders, order items and web events.

The data has patterns to discover (channels that retain better, a November sale, a mobile
checkout problem) and a few deliberate quality problems to catch.
"""
from pathlib import Path

import numpy as np
import polars as pl

rng = np.random.default_rng(7)
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

START, END = np.datetime64("2025-01-01"), np.datetime64("2026-07-01")
DAYS = int((END - START) / np.timedelta64(1, "D"))

# ---------------- customers
N_CUST = 20_000
channels = np.array(["organic", "paid_search", "social", "referral"])
channel = rng.choice(channels, N_CUST, p=[0.40, 0.30, 0.20, 0.10])
countries = np.array(["BD", "IN", "US", "GB", "DE", "AE"])
country = rng.choice(countries, N_CUST, p=[0.30, 0.25, 0.20, 0.10, 0.08, 0.07]).astype(object)
country[rng.random(N_CUST) < 0.01] = None                      # quality issue: missing country
signup_day = np.sort(rng.integers(0, DAYS - 30, N_CUST))
customers = pl.DataFrame({
    "customer_id": np.arange(1, N_CUST + 1),
    "signup_date": START + signup_day.astype("timedelta64[D]"),
    "channel": channel,
    "country": country,
})

# ---------------- products
categories = {"electronics": (60, 400), "home": (15, 120), "fashion": (10, 90),
              "beauty": (5, 50), "books": (5, 40), "sports": (15, 150)}
prod_rows = []
pid = 1
for cat, (lo, hi) in categories.items():
    for _ in range(50):
        prod_rows.append((pid, f"{cat[:3].upper()}-{pid:04d}", cat, round(float(rng.uniform(lo, hi)), 2)))
        pid += 1
products = pl.DataFrame(prod_rows, schema=["product_id", "sku", "category", "list_price"], orient="row")
prices = products["list_price"].to_numpy()
cat_of = products["category"].to_numpy()

# ---------------- orders and items
# Each customer buys in a burst after signup, then churns. Referral customers stay longest.
stay_mean = {"organic": 120, "paid_search": 60, "social": 45, "referral": 220}
order_rows, item_rows = [], []
oid = 1
for cid, sday, ch in zip(customers["customer_id"], signup_day, channel):
    if rng.random() < 0.35:                                    # signed up, never bought
        continue
    stay = rng.exponential(stay_mean[ch])
    day = sday + rng.exponential(5)
    while day < min(sday + stay, DAYS - 1):
        date = START + np.timedelta64(int(day), "D")
        month = int(str(date)[5:7])
        sale = month == 11                                     # November sale: 20% off, more orders
        status = rng.choice(["completed", "cancelled", "refunded"], p=[0.90, 0.06, 0.04])
        order_rows.append((oid, int(cid), (np.datetime64(date) + np.timedelta64(int(rng.integers(0, 86400)), "s")).item(), status))
        for _ in range(int(rng.integers(1, 5))):
            p = int(rng.integers(0, len(prices)))
            qty = int(rng.choice([1, 1, 1, 2, 3]))
            price = round(prices[p] * (0.8 if sale else 1.0), 2)
            item_rows.append((oid, p + 1, qty, price))
        oid += 1
        gap = rng.exponential(30) * (0.5 if sale else 1.0)
        day += max(gap, 1.0)

orders = pl.DataFrame(order_rows, schema=["order_id", "customer_id", "ordered_at", "status"], orient="row")
items = pl.DataFrame(item_rows, schema=["order_id", "product_id", "quantity", "unit_price"], orient="row")

# quality issues: 40 duplicated orders, 25 items with a negative quantity
dups = orders.sample(40, seed=1)
orders = pl.concat([orders, dups]).sort("ordered_at")
bad = rng.choice(len(items), 25, replace=False)
qty = items["quantity"].to_numpy().copy()
qty[bad] = -qty[bad]
items = items.with_columns(pl.Series("quantity", qty))

# ---------------- web events: sessions that may end in a purchase
N_SESS = 300_000
sess_cust = rng.integers(1, N_CUST + 1, N_SESS)
device = rng.choice(["desktop", "mobile"], N_SESS, p=[0.45, 0.55])
sess_start = START + rng.integers(0, DAYS * 86400, N_SESS).astype("timedelta64[s]")
# step-through probabilities: view -> add_to_cart -> checkout -> purchase
p_cart = np.where(device == "mobile", 0.30, 0.32)
p_checkout = np.where(device == "mobile", 0.55, 0.60)
p_purchase = np.where(device == "mobile", 0.45, 0.75)          # the mobile checkout problem
reach = np.ones((N_SESS, 4), dtype=bool)
reach[:, 1] = rng.random(N_SESS) < p_cart
reach[:, 2] = reach[:, 1] & (rng.random(N_SESS) < p_checkout)
reach[:, 3] = reach[:, 2] & (rng.random(N_SESS) < p_purchase)
names = np.array(["view", "add_to_cart", "checkout", "purchase"])
n_views = rng.integers(1, 6, N_SESS)
ev_sess, ev_name, ev_offset = [], [], []
for step in range(4):
    idx = np.nonzero(reach[:, step])[0]
    reps = n_views[idx] if step == 0 else np.ones(len(idx), dtype=int)
    ev_sess.append(np.repeat(idx, reps))
    ev_name.append(np.repeat(names[step], reps.sum()))
    base = step * 120
    ev_offset.append(base + rng.integers(0, 120, reps.sum()))
ev_sess = np.concatenate(ev_sess)
events = pl.DataFrame({
    "session_id": ev_sess + 1,
    "customer_id": sess_cust[ev_sess],
    "device": device[ev_sess],
    "event": np.concatenate(ev_name),
    "event_at": (sess_start[ev_sess] + np.concatenate(ev_offset).astype("timedelta64[s]")).astype("datetime64[ms]"),
}).sort("event_at")

customers.write_csv(OUT / "customers.csv")
products.write_csv(OUT / "products.csv")
orders.write_parquet(OUT / "orders.parquet")
items.write_parquet(OUT / "order_items.parquet")
events.write_parquet(OUT / "events.parquet")
for name, df in [("customers", customers), ("products", products), ("orders", orders),
                 ("order_items", items), ("events", events)]:
    print(f"{name:<12} {df.height:>9,} rows")
```

A few design choices are worth noticing, because they make the data behave like a real shop:

- **Customers churn.** Each buyer orders for a random time after signing up, drawn from an
  exponential distribution whose average depends on the acquisition channel. Referral
  customers stay longest and social media customers leave soonest.
- **About 35% never buy.** Plenty of people sign up and do nothing, as in any shop.
- **The November sale** cuts prices by 20% and shortens the gap between orders.
- **Web events** walk each session through view, add to cart, checkout and purchase, with a
  lower chance of finishing checkout on mobile.
- **Quality problems are planted on purpose:** 40 orders appear twice, 25 order lines have a
  negative quantity, and about 1% of customers have no country.

Customers and products are saved as CSV, which is what you usually receive from colleagues.
The three larger tables are saved as Parquet, the columnar format you met in the last lesson.
Run it:

```bash title="terminal"
uv run make_data.py
```

```text title="output"
customers       20,000 rows
products           300 rows
orders          46,288 rows
order_items    115,271 rows
events       1,076,951 rows
```

It takes a few seconds. The events file holds about a million rows but is only a few
megabytes, because Parquet compresses each column.

## Load everything into DuckDB

You could query the files directly every time, but loading them once into a database file
saves parsing and type detection on every query. `load.py` creates `data/shop.duckdb` with one
table per file:

```python title="load.py"
"""Load the raw files into one DuckDB database file and take a first look."""
import duckdb

con = duckdb.connect("data/shop.duckdb")
con.sql("""
    CREATE OR REPLACE TABLE customers AS SELECT * FROM read_csv('data/raw/customers.csv');
    CREATE OR REPLACE TABLE products  AS SELECT * FROM read_csv('data/raw/products.csv');
    CREATE OR REPLACE TABLE orders    AS SELECT * FROM read_parquet('data/raw/orders.parquet');
    CREATE OR REPLACE TABLE order_items AS SELECT * FROM read_parquet('data/raw/order_items.parquet');
    CREATE OR REPLACE TABLE events    AS SELECT * FROM read_parquet('data/raw/events.parquet');
""")

print(con.sql("""
    SELECT table_name, estimated_size AS rows, column_count AS columns
    FROM duckdb_tables() ORDER BY table_name
"""))
print(con.sql("DESCRIBE customers"))
print(con.sql("SELECT * FROM orders ORDER BY ordered_at LIMIT 5"))
```

`con.sql(...)` returns a **relation**, a lazy description of a query. Printing it runs the
query and shows the first rows as a table. Several statements separated by semicolons run in
order. `read_csv` detects the delimiter, the header and the column types itself. Notice that
`signup_date` arrives as a `DATE`, not as text.

```bash title="terminal"
uv run load.py
```

```text title="output"
┌─────────────┬─────────┬─────────┐
│ table_name  │  rows   │ columns │
│   varchar   │  int64  │  int64  │
├─────────────┼─────────┼─────────┤
│ customers   │   20000 │       4 │
│ events      │ 1076951 │       5 │
│ order_items │  115271 │       4 │
│ orders      │   46288 │       4 │
│ products    │     300 │       4 │
└─────────────┴─────────┴─────────┘

┌─────────────┬─────────────┬─────────┬─────────┬─────────┬─────────┐
│ column_name │ column_type │  null   │   key   │ default │  extra  │
│   varchar   │   varchar   │ varchar │ varchar │ varchar │ varchar │
├─────────────┼─────────────┼─────────┼─────────┼─────────┼─────────┤
│ customer_id │ BIGINT      │ YES     │ NULL    │ NULL    │ NULL    │
│ signup_date │ DATE        │ YES     │ NULL    │ NULL    │ NULL    │
│ channel     │ VARCHAR     │ YES     │ NULL    │ NULL    │ NULL    │
│ country     │ VARCHAR     │ YES     │ NULL    │ NULL    │ NULL    │
└─────────────┴─────────────┴─────────┴─────────┴─────────┴─────────┘

┌──────────┬─────────────┬─────────────────────┬───────────┐
│ order_id │ customer_id │     ordered_at      │  status   │
│  int64   │    int64    │      timestamp      │  varchar  │
├──────────┼─────────────┼─────────────────────┼───────────┤
│       15 │           8 │ 2025-01-01 01:09:54 │ completed │
│       76 │          32 │ 2025-01-01 11:52:35 │ completed │
│       77 │          33 │ 2025-01-01 21:57:21 │ completed │
│      124 │          43 │ 2025-01-02 01:14:13 │ completed │
│      189 │          55 │ 2025-01-02 03:50:10 │ completed │
└──────────┴─────────────┴─────────────────────┴───────────┘
```

Three things to check every time you load data:

1. **Row counts** match what the source said. Here they match the generator's output exactly.
2. **Types** are what you expect. Dates are dates, ids are integers, and money is a float or a
   decimal, never text.
3. **A sample of rows** looks sensible. The first orders are on 1 January 2025, at different
   times of day, mostly completed.

`estimated_size` is DuckDB's stored row count for each table. For tables you have just
created it is exact. For a table that has had many deletes, use `count(*)` instead.

## Connections and read-only mode

From the next lesson on, every script opens the database with
`duckdb.connect("data/shop.duckdb", read_only=True)`. Only one process can hold a DuckDB file
open for writing at a time. Several processes can read it at once, and a read-only analysis
script can never change the data by accident. If a query reports that the database is locked,
look for another Python process or notebook that still holds it open for writing.

You now have the raw material for the rest of the course. Keep `make_data.py` and `load.py`:
if you ever damage the database, two commands rebuild it exactly.
