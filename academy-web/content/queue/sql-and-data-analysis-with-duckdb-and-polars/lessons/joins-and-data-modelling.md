---
title: "Joins and data modelling"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Describe a shop's data as facts and dimensions joined by keys"
  - "Choose between inner, left, semi and anti joins"
  - "Spot and avoid fan-out, the most common way joins give wrong totals"
resources:
  - title: "DuckDB FROM and JOIN clauses"
    url: "https://duckdb.org/docs/stable/sql/query_syntax/from"
    type: documentation
    source: "DuckDB"
    note: "Every join type DuckDB supports, including SEMI, ANTI, ASOF and POSITIONAL."
  - title: "Star schema"
    url: "https://en.wikipedia.org/wiki/Star_schema"
    type: article
    source: "Wikipedia"
    note: "The classic fact-and-dimension layout used by most analytics teams."
videos:
  - youtubeId: "aY7z4HcHm5M"
    title: "SQL Joins Basics (Visually Explained) | INNER, LEFT, RIGHT, FULL | #SQL Course 8"
    channel: "Data with Baraa"
quiz:
  - question: "You want every customer, with their revenue if they have any. Which join?"
    options:
      - "INNER JOIN customers to spend"
      - "customers LEFT JOIN spend"
      - "customers ANTI JOIN spend"
    answer: 1
    explanation: "A left join keeps every row of the left table and fills the right side with NULL where there is no match. An inner join would silently drop the 7,717 customers who never bought."
  - question: "After joining orders to order_items, count(*) is 115,367. How many orders is that?"
    options:
      - "115,367"
      - "Count them with count(DISTINCT order_id), because each order now appears once per line"
      - "115,367 divided by 4"
    answer: 1
    explanation: "Joining a table to one on its many side repeats each row once per match. This is called fan-out. Count distinct keys, or aggregate the many side first."
  - question: "What does an ANTI JOIN return?"
    options:
      - "Rows of the left table that have no match in the right table"
      - "Rows that match in both tables"
      - "All rows of both tables"
    answer: 0
    explanation: "It is the clean way to ask 'which customers never ordered?' or 'which order lines point to a product that does not exist?'"
exercises:
  - title: "Measure the fan-out"
    prompt: |
      Join `orders` to `order_items` and compare `count(*)` with `count(DISTINCT order_id)`.
      Then use an ANTI JOIN to count customers who never placed any order, and orders that
      have no lines at all. What do the numbers tell you?
    hint: "SELECT count(*) FROM customers c ANTI JOIN orders o USING (customer_id)"
    solution: |
      ```sql
      SELECT count(*) AS rows, count(DISTINCT o.order_id) AS orders
      FROM orders o JOIN order_items i USING (order_id);

      SELECT count(*) FROM customers c ANTI JOIN orders o USING (customer_id);
      SELECT count(*) FROM orders o ANTI JOIN order_items i USING (order_id);
      ```
      The join has 115,367 rows but only 46,248 distinct orders. 7,717 customers never
      ordered, and no order is missing its lines. One detail is a clue for module 6: there
      are 115,271 order lines, yet the join returns 96 more rows. That happens because some
      orders appear twice in `orders`, so their lines are matched twice.
---

Real data is spread across tables, and almost every question needs more than one of them.
Joins are where most silent errors in analysis come from, so this lesson is about getting them
right, not just getting them to run.

## Facts and dimensions

ShopLens is laid out the way most analytics teams lay out data:

- **Facts** record events that happened and carry the numbers: `order_items` (one row per
  product in an order, with quantity and price) and `events` (one row per website action).
- **Dimensions** describe the things involved: `customers` (channel, country, sign-up date) and
  `products` (category, list price).
- `orders` sits in between. It is a fact (an order happened) that also describes its lines
  (who placed it, when, with what status).

Each table has a **key** that identifies a row: `customer_id`, `product_id`, `order_id`. A
fact row holds **foreign keys** that point to dimension rows. Drawn out, the fact sits in the
middle with dimensions around it, which is why this layout is called a star schema.

The key question for every join is its **cardinality**: for one row on the left, how many rows
can match on the right? A customer has many orders, an order has many lines, and a line has
exactly one product.

## The join types you need

`USING (order_id)` joins on a column with the same name in both tables and keeps one copy of
it. Use `ON a.x = b.y` when the names differ.

- `JOIN` (inner) keeps only rows that match on both sides.
- `LEFT JOIN` keeps every left row, with NULLs where nothing matches. Use it whenever the left
  table defines who you are counting, such as all customers.
- `SEMI JOIN` keeps left rows that have at least one match, without repeating them.
- `ANTI JOIN` keeps left rows that have no match. It is ideal for finding orphans and gaps.
- `FULL JOIN` keeps everything from both sides. It is mostly used to compare two versions of
  a table.

## Fan-out: the silent total-wrecker

Join `orders` to `order_items` and each order appears once per line. That is correct and
necessary for summing line amounts. But anything stored on the order, such as a shipping fee,
would now be counted once per line. Summing it would overstate it by about two and a half
times, and the query would run without any warning.

Two rules keep you safe:

1. **Count keys, not rows,** after a join: `count(DISTINCT order_id)`.
2. **Aggregate before you join** when the two sides are at different grains. Grain means what
   one row stands for. The channel query below sums spend per customer first, then joins one
   row per customer to the customer table.

## Revenue per customer by channel

Marketing wants to know which acquisition channel brings the most valuable customers. Here is
the full `sql_basics.py`, with the fourth query added:

```python title="sql_basics.py"
"""Filtering, aggregating and joining with DuckDB SQL."""
import duckdb

con = duckdb.connect("data/shop.duckdb", read_only=True)

print("1. Orders by status")
print(con.sql("""
    SELECT status, count(*) AS orders, round(100 * count(*) / sum(count(*)) OVER (), 1) AS pct
    FROM orders
    GROUP BY status
    ORDER BY orders DESC
"""))

print("2. Revenue by month, completed orders only")
print(con.sql("""
    SELECT date_trunc('month', o.ordered_at)::DATE AS month,
           count(DISTINCT o.order_id)              AS orders,
           round(sum(i.quantity * i.unit_price))   AS revenue
    FROM orders o
    JOIN order_items i USING (order_id)
    WHERE o.status = 'completed'
    GROUP BY month
    ORDER BY month
""").limit(18))

print("3. Revenue and average item price by category")
print(con.sql("""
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
"""))

print("4. Customers, buyers and revenue per customer by acquisition channel")
print(con.sql("""
    WITH spend AS (
        SELECT o.customer_id, sum(i.quantity * i.unit_price) AS revenue
        FROM orders o JOIN order_items i USING (order_id)
        WHERE o.status = 'completed'
        GROUP BY o.customer_id
    )
    SELECT c.channel,
           count(*)                                         AS customers,
           round(100 * count(s.customer_id) / count(*), 1)  AS pct_buyers,
           round(sum(coalesce(s.revenue, 0)) / count(*), 2) AS revenue_per_customer
    FROM customers c
    LEFT JOIN spend s USING (customer_id)
    GROUP BY c.channel
    ORDER BY revenue_per_customer DESC
"""))
```

The fourth query works in two steps. The `WITH spend AS (...)` part is a common table
expression (CTE), which names a subquery so the main query can use it like a table. You will
use CTEs heavily in module 3. Then `customers LEFT JOIN spend` keeps all 20,000 customers.
`count(s.customer_id)` counts only those with a match, because `count` of a column skips
NULLs, and that gives the share who bought. `coalesce(s.revenue, 0)` turns "no purchases" into
zero, so non-buyers pull the average down as they should.

```bash title="terminal"
uv run sql_basics.py
```

```text title="output"
┌─────────────┬───────────┬────────────┬──────────────────────┐
│   channel   │ customers │ pct_buyers │ revenue_per_customer │
│   varchar   │   int64   │   double   │        double        │
├─────────────┼───────────┼────────────┼──────────────────────┤
│ referral    │      2031 │       61.4 │              1091.17 │
│ organic     │      8029 │       61.6 │               772.55 │
│ paid_search │      5883 │       57.7 │               497.71 │
│ social      │      4057 │       57.2 │               419.71 │
└─────────────┴───────────┴────────────┴──────────────────────┘
```

The result: buyers make up about 60% of every channel, but **a referral customer is worth more
than twice a social media customer**, 1,091 against 420. Referral customers do not convert
much better. They stay longer and keep ordering, and module 3 measures exactly that.

Had you used an inner join, every channel would show revenue per buyer instead of per
customer, and the 40% who never bought would disappear from the denominator. Both numbers are
useful, but they answer different questions. Always say which one you report.

## Checking a join

Before trusting any joined result, run three quick checks:

- **Row counts before and after.** A join to a dimension should not change the number of fact
  rows. If it does, the dimension has duplicate keys.
- **Orphans in both directions,** with ANTI JOIN: facts pointing at missing dimension rows, and
  dimension rows with no facts.
- **One total, reached two ways.** For example, total revenue from `order_items` alone should
  equal the sum of the category totals.

The exercise below finds a mismatch in the row counts. Hold on to it: it is your first clue to
the data quality problems you will deal with in module 6.
