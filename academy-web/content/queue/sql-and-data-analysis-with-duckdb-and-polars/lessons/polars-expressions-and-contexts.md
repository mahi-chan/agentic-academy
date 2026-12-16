---
title: "Polars expressions and contexts"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Write Polars expressions and run them in select, with_columns, filter and group_by"
  - "Use window expressions with over() and joins in Polars"
  - "Reproduce a SQL analysis in Polars and explain small numeric differences"
resources:
  - title: "Polars expressions and contexts"
    url: "https://docs.pola.rs/user-guide/concepts/expressions-and-contexts/"
    type: documentation
    source: "Polars"
    note: "The two ideas the whole library is built on."
  - title: "Coming from pandas"
    url: "https://docs.pola.rs/user-guide/migration/pandas/"
    type: documentation
    source: "Polars"
    note: "How Polars differs from pandas, if you already know pandas."
videos:
  - youtubeId: "NJbBWDzZuWs"
    title: "Ritchie Vink - Polars and a peek into the expression engine | PyData Amsterdam 2023"
    channel: "PyData"
quiz:
  - question: "What does pl.col('quantity') * pl.col('unit_price') do on its own?"
    options:
      - "Multiplies the columns immediately and returns a Series"
      - "Describes a computation; nothing runs until a context such as select or with_columns uses it"
      - "Raises an error because no DataFrame was given"
    answer: 1
    explanation: "An expression is a recipe. The context decides which DataFrame it runs on and what happens to the result."
  - question: "Which context keeps all existing columns and adds new ones?"
    options:
      - "select"
      - "with_columns"
      - "group_by(...).agg"
    answer: 1
    explanation: "select returns only the expressions you list. with_columns returns the frame with your expressions added or replaced."
  - question: "Polars reports April revenue as 564,494 and DuckDB as 564,493. What is the best explanation?"
    options:
      - "One of the tools has a bug"
      - "The true sum is very close to 564,493.5, and adding the same floats in a different order lands on different sides of .5"
      - "Polars counts cancelled orders"
    answer: 1
    explanation: "Floating-point addition is not exactly associative. The exact total is 564,493.50; DuckDB's float sum is 564,493.4999999937 and rounds down, while Polars's is exactly 564,493.5 and rounds up. For money that must match to the cent, use DECIMAL or integer cents."
exercises:
  - title: "Does country matter?"
    prompt: |
      In Polars, compute the number of completed orders and the average order value
      (revenue divided by distinct orders) for each country, including the customers with no
      country. Sort by average order value. What do you conclude?
    hint: "Join the order lines to customers, then group_by('country').agg(...) with n_unique() for orders."
    solution: |
      ```python
      aov = (
          lines.join(customers, on="customer_id")
          .group_by("country")
          .agg(
              orders=pl.col("order_id").n_unique(),
              aov=(pl.col("amount").sum() / pl.col("order_id").n_unique()).round(2),
          )
          .sort("aov", descending=True)
      )
      print(aov)
      ```
      Every country averages between 308 and 315: the US 314.43, the UAE 312.85, Germany
      312.68, Bangladesh 311.70, India 311.50, missing 310.94 and Britain 308.39. Country
      makes no real difference to basket size in this data. A finding that something does not
      matter is still a finding. It tells the team not to spend effort on country-specific
      pricing.
---

You now have a set of answers in SQL. In this module you get the same answers with Polars, so
you can see how the two tools think and choose the right one for each job.

## Expressions and contexts

Polars is built on two ideas.

An **expression** describes a computation on columns: `pl.col("amount").sum()`,
`pl.col("status") == "completed"`, `pl.col("ordered_at").dt.truncate("1mo")`. Expressions are
values. You can store them in variables, pass them to functions and combine them, and nothing
runs until they are used.

A **context** runs expressions against a DataFrame:

- `df.select(...)` returns only the expressions you give it.
- `df.with_columns(...)` returns the frame with the new or replaced columns.
- `df.filter(...)` keeps rows where a boolean expression is true.
- `df.group_by(...).agg(...)` evaluates expressions once per group.

Inside one context, Polars runs independent expressions in parallel. Naming works with
keywords: `agg(revenue=pl.col("amount").sum())` names the result `revenue`. You can also use
`.alias("revenue")`.

## The analysis in Polars

Here is `polars_basics.py`. It reads the raw files directly, with no database involved:

```python title="polars_basics.py"
"""The same analysis in Polars: expressions, contexts and joins."""
import polars as pl

pl.Config.set_fmt_float("full")

customers = pl.read_csv("data/raw/customers.csv", try_parse_dates=True)
products = pl.read_csv("data/raw/products.csv")
orders = pl.read_parquet("data/raw/orders.parquet")
items = pl.read_parquet("data/raw/order_items.parquet")

# Expressions describe a computation; contexts (select, with_columns, filter, group_by) run them.
lines = (
    orders.filter(pl.col("status") == "completed")
    .join(items, on="order_id")
    .with_columns(amount=pl.col("quantity") * pl.col("unit_price"))
)
print(lines.select(pl.len().alias("rows"), pl.col("amount").sum().round(0).alias("revenue")))

print("Revenue by month (first 6)")
print(
    lines.group_by(month=pl.col("ordered_at").dt.truncate("1mo").dt.date())
    .agg(orders=pl.col("order_id").n_unique(), revenue=pl.col("amount").sum().round(0))
    .sort("month")
    .head(6)
)

print("Revenue per customer by channel")
spend = lines.group_by("customer_id").agg(revenue=pl.col("amount").sum())
print(
    customers.join(spend, on="customer_id", how="left")
    .group_by("channel")
    .agg(
        customers=pl.len(),
        pct_buyers=(pl.col("revenue").is_not_null().mean() * 100).round(1),
        revenue_per_customer=(pl.col("revenue").fill_null(0).mean()).round(2),
    )
    .sort("revenue_per_customer", descending=True)
)

print("Share of each category's revenue from its top 5 products")
print(
    lines.join(products, on="product_id")
    .group_by("category", "sku")
    .agg(revenue=pl.col("amount").sum())
    .with_columns(rank=pl.col("revenue").rank("ordinal", descending=True).over("category"))
    .group_by("category")
    .agg(top5_share=(pl.col("revenue").filter(pl.col("rank") <= 5).sum() / pl.col("revenue").sum() * 100).round(1))
    .sort("top5_share", descending=True)
)
```

Compare each block with its SQL version:

- **lines:** `filter`, `join` and `with_columns` match `WHERE`, `JOIN ... USING` and a computed
  column. The method chain reads top to bottom in the order the work happens, which many people
  find easier to follow than SQL's evaluation order.
- **Revenue by month:** `group_by(month=...)` groups by an expression and names it in one step.
  `n_unique()` plays the part of `count(DISTINCT ...)`.
- **Revenue per customer:** a left join of customers to per-customer spend, as in SQL.
  `is_not_null().mean()` gives the share of customers who bought, because booleans average to
  the fraction that are true. `fill_null(0)` plays the part of `coalesce`.
- **Top-5 share:** `rank(...).over("category")` is a window expression, the Polars version of
  `rank() OVER (PARTITION BY category ...)`. Then `.filter(...)` inside `agg` sums only the top
  five rows of each group, which in SQL would need a `FILTER` clause or a `CASE`.

`pl.Config.set_fmt_float("full")` at the top only changes how numbers print, so large revenues
show as `13049739` rather than `1.3049739e7`.

```bash title="terminal"
uv run polars_basics.py
```

```text title="output"
shape: (1, 2)
┌────────┬──────────┐
│ rows   ┆ revenue  │
│ ---    ┆ ---      │
│ u32    ┆ f64      │
╞════════╪══════════╡
│ 104214 ┆ 13049739 │
└────────┴──────────┘
Revenue by month (first 6)
shape: (6, 3)
┌────────────┬────────┬─────────┐
│ month      ┆ orders ┆ revenue │
│ ---        ┆ ---    ┆ ---     │
│ date       ┆ u32    ┆ f64     │
╞════════════╪════════╪═════════╡
│ 2025-01-01 ┆ 807    ┆ 261323  │
│ 2025-02-01 ┆ 1175   ┆ 372248  │
│ 2025-03-01 ┆ 1631   ┆ 516926  │
│ 2025-04-01 ┆ 1806   ┆ 564494  │
│ 2025-05-01 ┆ 2181   ┆ 698151  │
│ 2025-06-01 ┆ 2190   ┆ 689190  │
└────────────┴────────┴─────────┘
Revenue per customer by channel
shape: (4, 4)
┌─────────────┬───────────┬────────────┬──────────────────────┐
│ channel     ┆ customers ┆ pct_buyers ┆ revenue_per_customer │
│ ---         ┆ ---       ┆ ---        ┆ ---                  │
│ str         ┆ u32       ┆ f64        ┆ f64                  │
╞═════════════╪═══════════╪════════════╪══════════════════════╡
│ referral    ┆ 2031      ┆ 61.4       ┆ 1091.17              │
│ organic     ┆ 8029      ┆ 61.6       ┆ 772.55               │
│ paid_search ┆ 5883      ┆ 57.7       ┆ 497.71               │
│ social      ┆ 4057      ┆ 57.2       ┆ 419.71               │
└─────────────┴───────────┴────────────┴──────────────────────┘
Share of each category's revenue from its top 5 products
shape: (6, 2)
┌─────────────┬────────────┐
│ category    ┆ top5_share │
│ ---         ┆ ---        │
│ str         ┆ f64        │
╞═════════════╪════════════╡
│ sports      ┆ 17.9       │
│ fashion     ┆ 17.7       │
│ books       ┆ 17.6       │
│ beauty      ┆ 17.2       │
│ electronics ┆ 16.4       │
│ home        ┆ 16         │
└─────────────┴────────────┘
```

## Do the answers match?

The channel table matches DuckDB to the cent. The monthly revenue matches too, except April:
Polars says 564,494 and DuckDB 564,493. Computed exactly with `DECIMAL`, the total is
564,493.50, right on the half. Polars's grouped sum comes out as exactly 564,493.5 and rounds
up. DuckDB's comes out as 564,493.4999999937, a hair below, and rounds down. The two tools
added the same numbers in a different order across CPU threads, so their tiny floating-point
errors differ, and on a value that sits exactly on .5 that is enough to change the rounding.

Two lessons follow from that. When you compare results from two systems, compare with a small
tolerance rather than exact equality. And when money has to agree to the cent, store it as
`DECIMAL` in DuckDB or `pl.Decimal` in Polars, or as an integer number of cents.

The top-5 table adds something new: in every category, the five best products bring in only 16%
to 18% of revenue. Sales are spread widely across the range, which fits what you found with
window functions.

## When Polars feels better than SQL

- **Many derived columns:** one `with_columns` call with a list of named expressions.
- **Reusable logic:** an expression in a Python variable or function can be applied to many
  frames or columns. The RFM lesson in module 5 builds a scoring function this way.
- **Conditional logic:** `pl.when(...).then(...).otherwise(...)` chains read clearly.
- **Handing off to Python:** a Polars frame goes straight into plotting, scikit-learn or a
  web app.

When a step is easier to say in SQL, say it in SQL: `duckdb.sql("...").pl()` returns a
Polars frame, as the next lesson shows.
