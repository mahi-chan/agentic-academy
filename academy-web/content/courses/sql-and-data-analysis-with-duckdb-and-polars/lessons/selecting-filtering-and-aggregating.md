---
title: "Selecting, filtering and aggregating"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Write SELECT queries with WHERE, GROUP BY, HAVING and ORDER BY"
  - "Know the order in which SQL evaluates the parts of a query"
  - "Compute shares, monthly totals and averages, and read the results critically"
resources:
  - title: "DuckDB SQL introduction"
    url: "https://duckdb.org/docs/stable/sql/introduction"
    type: documentation
    source: "DuckDB"
    note: "A tour of the SQL statements DuckDB supports."
  - title: "DuckDB friendly SQL"
    url: "https://duckdb.org/docs/stable/sql/dialect/friendly_sql"
    type: documentation
    source: "DuckDB"
    note: "GROUP BY ALL, column aliases in WHERE and other conveniences used in this course."
quiz:
  - question: "Which clause is evaluated first?"
    options:
      - "SELECT"
      - "FROM (with its joins)"
      - "ORDER BY"
    answer: 1
    explanation: "SQL works out which rows exist (FROM, then WHERE), then groups them, then computes the SELECT list, then sorts. That is why standard SQL cannot use a SELECT alias in WHERE."
  - question: "You want only categories whose revenue is above 1,000,000. Where does that condition go?"
    options:
      - "WHERE revenue > 1000000"
      - "HAVING sum(quantity * unit_price) > 1000000"
      - "ORDER BY revenue > 1000000"
    answer: 1
    explanation: "WHERE filters rows before grouping; HAVING filters groups after the aggregates are computed."
  - question: "November has the most orders but less revenue than December. What is the most likely reason in this data?"
    options:
      - "A bug in date_trunc"
      - "The November sale lowered prices by 20%, so each order brought in less"
      - "Cancelled orders were counted twice"
    answer: 1
    explanation: "Volume and value can move in opposite directions. Always look at orders and revenue together before calling a month good or bad."
exercises:
  - title: "Where are the customers?"
    prompt: |
      Write a query that counts customers by country, shows missing countries as
      '(missing)', and sorts from the largest country down. Then find the average, lowest and
      highest list price of electronics products.
    hint: "coalesce(country, '(missing)') replaces NULL with a label. Use GROUP BY ALL."
    solution: |
      ```sql
      SELECT coalesce(country, '(missing)') AS country, count(*) AS customers
      FROM customers
      GROUP BY ALL
      ORDER BY customers DESC;

      SELECT round(avg(list_price), 2) AS avg_price, min(list_price), max(list_price)
      FROM products
      WHERE category = 'electronics';
      ```
      Bangladesh has 5,883 customers, then India 4,970, the US 3,914, Britain 1,954,
      Germany 1,618 and the UAE 1,457, with 204 missing. Electronics list prices average
      229.95 and range from 63.90 to 386.21.
---

Every analysis starts with the same few clauses. In this lesson you answer three business
questions about ShopLens and learn the rules that make SQL results trustworthy.

## The shape of a query

A query reads like a sentence, but SQL evaluates it in a different order from the one you
write it in:

1. `FROM` and `JOIN`: which tables, and how rows are matched
2. `WHERE`: which rows to keep
3. `GROUP BY`: which rows form a group
4. `HAVING`: which groups to keep
5. `SELECT`: which columns and aggregates to compute
6. `ORDER BY` and `LIMIT`: how to sort, and how many rows to return

Keeping this order in mind explains most beginner errors. You cannot use `sum(...)` in
`WHERE`, because the groups do not exist yet. Every column in `SELECT` must either be grouped
or be inside an aggregate, because each output row stands for a whole group. DuckDB adds
`GROUP BY ALL`, which groups by every selected column that is not an aggregate, so you never
forget one.

Create `sql_basics.py` and open the database read-only at the top:

```python title="sql_basics.py"
import duckdb

con = duckdb.connect("data/shop.duckdb", read_only=True)
```

## How many orders actually completed?

Before summing revenue, find out what the `status` column holds:

```sql
SELECT status, count(*) AS orders, round(100 * count(*) / sum(count(*)) OVER (), 1) AS pct
FROM orders
GROUP BY status
ORDER BY orders DESC
```

```text title="output"
┌───────────┬────────┬────────┐
│  status   │ orders │  pct   │
│  varchar  │ int64  │ double │
├───────────┼────────┼────────┤
│ completed │  41860 │   90.4 │
│ cancelled │   2629 │    5.7 │
│ refunded  │   1799 │    3.9 │
└───────────┴────────┴────────┘
```

`sum(count(*)) OVER ()` is a window function, which you will meet properly in module 3. Here it
adds up the counts of all groups, so each group's count can be divided by the total. The
result matters: one order in ten was cancelled or refunded. From now on, revenue means
**completed orders only**. Write that definition down. Teams argue for weeks over numbers that
differ only because one person included refunds.

## Revenue by month

Revenue lives in `order_items`, as quantity times unit price, while dates and statuses live in
`orders`. So this query needs a join, which the next lesson covers in depth. For now, read
`JOIN order_items i USING (order_id)` as "attach each order's lines to it".

```sql
SELECT date_trunc('month', o.ordered_at)::DATE AS month,
       count(DISTINCT o.order_id)              AS orders,
       round(sum(i.quantity * i.unit_price))   AS revenue
FROM orders o
JOIN order_items i USING (order_id)
WHERE o.status = 'completed'
GROUP BY month
ORDER BY month
```

```text title="output"
┌────────────┬────────┬──────────┐
│   month    │ orders │ revenue  │
│    date    │ int64  │  double  │
├────────────┼────────┼──────────┤
│ 2025-01-01 │    807 │ 261323.0 │
│ 2025-02-01 │   1175 │ 372248.0 │
│ 2025-03-01 │   1631 │ 516926.0 │
│ 2025-04-01 │   1806 │ 564493.0 │
│ 2025-05-01 │   2181 │ 698151.0 │
│ 2025-06-01 │   2190 │ 689190.0 │
│ 2025-07-01 │   2464 │ 780183.0 │
│ 2025-08-01 │   2636 │ 831196.0 │
│ 2025-09-01 │   2458 │ 772590.0 │
│ 2025-10-01 │   2594 │ 820482.0 │
│ 2025-11-01 │   3445 │ 863010.0 │
│ 2025-12-01 │   3169 │ 997111.0 │
│ 2026-01-01 │   2785 │ 883472.0 │
│ 2026-02-01 │   2497 │ 809519.0 │
│ 2026-03-01 │   2737 │ 867391.0 │
│ 2026-04-01 │   2600 │ 836183.0 │
│ 2026-05-01 │   2801 │ 907385.0 │
│ 2026-06-01 │   1846 │ 578887.0 │
└────────────┴────────┴──────────┘
  18 rows              3 columns
```

`date_trunc('month', ...)` rounds a timestamp down to the first of its month, and `::DATE`
casts the result to a date. `count(DISTINCT o.order_id)` counts orders, not lines. A plain
`count(*)` here would count order lines, and you would report about two and a half times too
many orders.

Read the table like an analyst:

- Revenue grows through 2025 as more customers sign up, then flattens.
- **November 2025 has the most orders (3,445) but less revenue than December.** That is the
  20% sale: more orders, each one cheaper.
- **June 2026 drops sharply.** Is the shop in trouble? No. The generator stops new sign-ups a
  month before the data ends, so the last month has fewer new buyers. When the last period in
  a chart drops, always check whether it is complete before you report the drop.

## Revenue by category

```sql
SELECT p.category,
       round(sum(i.quantity * i.unit_price)) AS revenue,
       round(avg(i.unit_price), 2)           AS avg_price,
       sum(i.quantity)                       AS units
FROM order_items i
JOIN products p USING (product_id)
JOIN orders o USING (order_id)
WHERE o.status = 'completed'
GROUP BY ALL
ORDER BY revenue DESC
```

```text title="output"
┌─────────────┬───────────┬───────────┬────────┐
│  category   │  revenue  │ avg_price │ units  │
│   varchar   │  double   │  double   │ int128 │
├─────────────┼───────────┼───────────┼────────┤
│ electronics │ 6344790.0 │    224.64 │  28221 │
│ sports      │ 2139973.0 │      77.2 │  27724 │
│ home        │ 1916889.0 │      69.7 │  27482 │
│ fashion     │ 1276768.0 │     45.74 │  27860 │
│ beauty      │  776995.0 │     28.26 │  27498 │
│ books       │  594324.0 │     21.11 │  28086 │
└─────────────┴───────────┴───────────┴────────┘
```

Electronics brings in half the revenue with about the same number of units as books, because
its average price is ten times higher. If the shop's goal is revenue, electronics matters most.
If the goal is getting new customers to place a first order, cheap categories may matter more.
The query cannot tell you which goal is right, but it gives the people who decide the numbers
they need.

Notice the `units` column has type `int128`. DuckDB widens integer sums so they cannot
overflow, which is one less thing for you to worry about.

## Filtering groups with HAVING

To keep only big categories, filter after aggregating:

```sql
SELECT p.category, round(sum(i.quantity * i.unit_price)) AS revenue
FROM order_items i
JOIN products p USING (product_id)
JOIN orders o USING (order_id)
WHERE o.status = 'completed'
GROUP BY ALL
HAVING sum(i.quantity * i.unit_price) > 1000000
ORDER BY revenue DESC;
```

This returns electronics, sports, home and fashion. `WHERE` removed the cancelled and refunded
rows first, then `HAVING` removed the small groups.

## A habit worth keeping

Each query in this lesson ended with an `ORDER BY`. Without one, SQL makes no promise about row
order, and DuckDB runs in parallel, so the order can change between runs. Sort every result
you print or save, and your outputs will be easy to compare from one run to the next.
