---
title: "A reproducible pipeline"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Structure analysis code as staging, a quality gate, marts and outputs"
  - "Write clean tables to Parquet and produce a chart and a Markdown report"
  - "Make a pipeline safe to rerun and easy for someone else to run"
resources:
  - title: "DuckDB COPY statement"
    url: "https://duckdb.org/docs/stable/sql/statements/copy"
    type: documentation
    source: "DuckDB"
    note: "Writing query results to Parquet, CSV and JSON, including partitioned output."
  - title: "Matplotlib quick start"
    url: "https://matplotlib.org/stable/users/explain/quick_start.html"
    type: documentation
    source: "Matplotlib"
    note: "Figures, axes and saving charts, used for the report."
quiz:
  - question: "Why does the pipeline check quality after staging and before writing any marts?"
    options:
      - "So that bad data stops the run before anything is published, instead of reaching a report"
      - "Because DuckDB cannot check data after writing it"
      - "It makes the pipeline faster"
    answer: 0
    explanation: "A gate in the middle turns a silent data problem into a loud failure. Publishing nothing is better than publishing wrong numbers."
  - question: "What makes this pipeline safe to rerun?"
    options:
      - "It reads only the raw files, rebuilds every table from scratch and overwrites its outputs"
      - "It appends new rows to existing marts on each run"
      - "It deletes the raw files after reading them"
    answer: 0
    explanation: "A run that starts from the same inputs and rebuilds everything gives the same outputs every time. Engineers call this idempotent."
  - question: "Why are the staging steps views rather than tables?"
    options:
      - "Views cost nothing until they are queried and always reflect the raw files"
      - "Views are faster to write to disk"
      - "Tables cannot use DISTINCT"
    answer: 0
    explanation: "Staging is a set of rules for reading raw data. Keeping it as views means the rules live in one place and nothing is stored twice."
exercises:
  - title: "Add a category mart"
    prompt: |
      Add a `mart_category` table to the pipeline with revenue and distinct orders per
      category, write it to Parquet with the others, and compare electronics revenue with the
      raw figure from the SQL basics lesson. Then run the pipeline twice and confirm the report
      is identical both times.
    hint: "Build it from fct_sales with GROUP BY ALL, and add it to the list of tables that are copied."
    solution: |
      ```sql
      CREATE TABLE mart_category AS
      SELECT category, round(sum(amount)) AS revenue, count(DISTINCT order_id) AS orders
      FROM fct_sales GROUP BY ALL ORDER BY revenue DESC;
      ```
      Add `"mart_category"` to the `for table in [...]` list. Electronics comes to 6,341,962
      from 14,871 orders, against 6,344,790 on the raw data: the duplicates and negative lines
      had inflated it by 2,828. Every category drops a little, by between 566 (books) and 3,258
      (sports). Running `uv run pipeline.py` twice and comparing `report/report.md` with
      `diff` shows no change, because each run rebuilds everything from the same raw files.
---

You have answers spread across ten scripts, each reading raw data in its own way. That is
normal while exploring, but it is not something you can hand over. In this last lesson you turn
the work into one pipeline that anyone can run with one command, and that refuses to publish
bad data.

## Layers

Most analytics pipelines use the same layers, whatever tools they use:

1. **Raw:** files exactly as they arrived. Never edit them, so you can always start again.
2. **Staging:** one view per source with types fixed, names tidied and known bad rows removed.
   All cleaning rules live here, in one place.
3. **Gate:** checks that must pass before anything is published.
4. **Marts:** tables shaped for the questions people ask, such as one fact table and a few
   summaries.
5. **Outputs:** charts, reports and files for other people or tools.

Teams that use dbt or a warehouse would recognise this layout. Here it is about 100 lines of
Python with DuckDB.

## The pipeline

```python title="pipeline.py"
"""A reproducible pipeline: raw files in, clean marts, a chart and a report out.

Run it end to end with:  python pipeline.py
Every step reads only from the step before, so a rerun gives the same answer.
"""
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")                    # no screen needed
import matplotlib.pyplot as plt

RAW, MART, REPORT = Path("data/raw"), Path("data/mart"), Path("report")
MART.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(exist_ok=True)
con = duckdb.connect()                   # in memory: the files are the source of truth

# 1. Staging: read raw files once, fix types, and drop the known bad rows.
con.execute(f"""
    CREATE VIEW stg_orders AS
    SELECT DISTINCT order_id, customer_id, ordered_at, status
    FROM read_parquet('{RAW}/orders.parquet');

    CREATE VIEW stg_items AS
    SELECT * FROM read_parquet('{RAW}/order_items.parquet') WHERE quantity > 0;

    CREATE VIEW stg_customers AS
    SELECT customer_id, signup_date, channel, coalesce(country, 'unknown') AS country
    FROM read_csv('{RAW}/customers.csv');

    CREATE VIEW stg_products AS SELECT * FROM read_csv('{RAW}/products.csv');
""")

# 2. Gate: stop before writing anything if the cleaned data still has problems.
gate = con.execute("""
    SELECT (SELECT count(*) - count(DISTINCT order_id) FROM stg_orders)       AS dup_orders,
           (SELECT count(*) FROM stg_items WHERE quantity <= 0)              AS bad_qty,
           (SELECT count(*) FROM stg_orders ANTI JOIN stg_customers USING (customer_id)) AS orphans
""").fetchall()[0]
assert gate == (0, 0, 0), f"quality gate failed: {gate}"
print("quality gate passed")

# 3. Marts: the tables people actually query.
con.execute("""
    CREATE TABLE fct_sales AS
    SELECT o.order_id, o.customer_id, o.ordered_at, i.product_id, p.category,
           i.quantity, i.unit_price, i.quantity * i.unit_price AS amount
    FROM stg_orders o
    JOIN stg_items i USING (order_id)
    JOIN stg_products p USING (product_id)
    WHERE o.status = 'completed';

    CREATE TABLE mart_monthly AS
    SELECT date_trunc('month', ordered_at)::DATE AS month,
           count(DISTINCT order_id)              AS orders,
           count(DISTINCT customer_id)           AS buyers,
           round(sum(amount), 2)                 AS revenue,
           round(sum(amount) / count(DISTINCT order_id), 2) AS avg_order_value
    FROM fct_sales GROUP BY ALL ORDER BY month;

    CREATE TABLE mart_channel AS
    SELECT c.channel, count(*) AS customers,
           round(100 * avg((s.revenue IS NOT NULL)::INT), 1) AS pct_buyers,
           round(avg(coalesce(s.revenue, 0)), 2)              AS revenue_per_customer
    FROM stg_customers c
    LEFT JOIN (SELECT customer_id, sum(amount) AS revenue FROM fct_sales GROUP BY ALL) s
      USING (customer_id)
    GROUP BY ALL ORDER BY revenue_per_customer DESC;
""")
for table in ["fct_sales", "mart_monthly", "mart_channel"]:
    con.execute(f"COPY {table} TO '{MART}/{table}.parquet' (FORMAT parquet)")
    n = con.execute(f"SELECT count(*) FROM {table}").fetchall()[0][0]
    print(f"wrote {MART}/{table}.parquet  {n:,} rows")

# 4. Chart and report.
monthly = con.sql("SELECT * FROM mart_monthly").pl()
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(monthly["month"], monthly["revenue"], width=20, color="#4C72B0")
ax.set_title("Completed revenue by month")
ax.set_ylabel("Revenue")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(REPORT / "monthly_revenue.png", dpi=120)

total = con.execute("SELECT round(sum(amount)), count(DISTINCT order_id) FROM fct_sales").fetchall()[0]
best = con.execute("SELECT strftime(month, '%B %Y'), revenue FROM mart_monthly ORDER BY revenue DESC LIMIT 1").fetchall()[0]
channels = con.sql("SELECT * FROM mart_channel").pl()
rows = "\n".join(f"| {r['channel']} | {r['customers']:,} | {r['pct_buyers']}% | {r['revenue_per_customer']:,.2f} |"
                 for r in channels.iter_rows(named=True))
(REPORT / "report.md").write_text(f"""# Shop report

- Completed revenue: {total[0]:,.0f} from {total[1]:,} orders
- Best month: {best[0]} ({best[1]:,.0f})

![Monthly revenue](monthly_revenue.png)

| Channel | Customers | Buyers | Revenue per customer |
| --- | ---: | ---: | ---: |
{rows}
""")
print((REPORT / "report.md").read_text())
```

How it maps to the layers:

- `duckdb.connect()` with no file opens an **in-memory** database. The raw files are the
  source of truth and the marts are written to Parquet, so nothing needs to be kept in a
  database file between runs.
- **Staging views** apply the cleaning decisions from the last lesson: `DISTINCT` orders, lines
  with a positive quantity, and `coalesce(country, 'unknown')`. Order items are deliberately
  *not* deduplicated, for the reason the last exercise showed.
- **The gate** re-runs the checks that failed before, now against staging. `assert` stops the
  script with a message if any count is not zero, so no marts are written from bad data.
- **Marts:** `fct_sales` holds one row per completed order line with its category and amount.
  `mart_monthly` and `mart_channel` are the summaries that the report needs. `COPY ... TO ...
  (FORMAT parquet)` writes each table out.
- **Outputs:** `.pl()` hands the monthly mart to Polars, and its columns go straight into
  Matplotlib. `matplotlib.use("Agg")` lets the chart render on a server with no screen. The
  report is a Markdown file built with an f-string, so it can go into a repository, a wiki or an
  email unchanged.

```bash title="terminal"
uv run pipeline.py
```

```text title="output"
quality gate passed
wrote data/mart/fct_sales.parquet  104,104 rows
wrote data/mart/mart_monthly.parquet  18 rows
wrote data/mart/mart_channel.parquet  4 rows
# Shop report

- Completed revenue: 13,040,141 from 41,820 orders
- Best month: December 2025 (995,148)

![Monthly revenue](monthly_revenue.png)

| Channel | Customers | Buyers | Revenue per customer |
| --- | ---: | ---: | ---: |
| referral | 2,031 | 61.4% | 1,090.47 |
| organic | 8,029 | 61.6% | 771.95 |
| paid_search | 5,883 | 57.7% | 497.42 |
| social | 4,057 | 57.2% | 419.30 |
```

## Checking the result

Compare the outputs with what you found earlier:

- **Revenue** is 13,040,141 from 41,820 orders, a little less than the raw total, by exactly the
  duplicates and negative lines.
- **The best month** is still December 2025.
- **The channel table** matches the joins lesson to within one currency unit per customer, because the
  same customers are counted with slightly cleaner revenue.

When a pipeline's numbers agree with the exploration that came before it, you can trust both.
When they disagree, one of them has a bug, and finding it is part of the job.

## Making it easy to run

A pipeline is finished when someone else can run it without asking you anything. Add these and
it is ready to share:

- **A README** with the two commands that matter: `uv run make_data.py` (or where the raw files
  come from) and `uv run pipeline.py`.
- **Locked dependencies.** uv writes `uv.lock`. Commit it, and `uv sync` rebuilds the exact
  environment on any machine.
- **No hidden state.** Every step reads from the step before and writes its outputs, so a
  rerun from raw gives the same answer.
- **Fast failure.** The gate fails loudly, and the script exits with an error code that a
  scheduler or a CI job can notice.

To run it every night, a cron job or a scheduled GitHub Action that calls `uv run pipeline.py`
is enough at this size. Tools like Airflow, Dagster or Prefect become worth their complexity
when you have many pipelines that depend on each other.

## What you have built

ShopLens now has a reproducible path from five raw files to clean Parquet marts, a chart and
a report. On the way you answered real questions: which channel brings valuable customers, how
retention fades, where mobile shoppers give up, and which customers deserve attention first.
The capstone asks you to do the same on data of your own choosing.
