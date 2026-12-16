---
title: "Window functions"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Explain how a window function differs from GROUP BY"
  - "Use PARTITION BY, ORDER BY and frames with rank, lag and running sums"
  - "Filter on a window result with QUALIFY"
resources:
  - title: "DuckDB window functions"
    url: "https://duckdb.org/docs/stable/sql/functions/window_functions"
    type: documentation
    source: "DuckDB"
    note: "Every window function, frame option and the QUALIFY clause."
  - title: "Window functions in SQL"
    url: "https://mode.com/sql-tutorial/sql-window-functions"
    type: article
    source: "Mode"
    note: "A second explanation with many small examples."
videos:
  - youtubeId: "o666k19mZwE"
    title: "SQL Window Functions Basics (Visually Explained) | PARTITION BY, ORDER BY, FRAME | #SQL Course 22"
    channel: "Data with Baraa"
quiz:
  - question: "How does sum(x) OVER (PARTITION BY category) differ from sum(x) ... GROUP BY category?"
    options:
      - "They are identical"
      - "The window version keeps every row and adds the category total to each one"
      - "The window version only works on dates"
    answer: 1
    explanation: "GROUP BY collapses each group to one row. A window function computes over a group of rows but returns a value for every row."
  - question: "Two products tie for second place in a category. What do rank() and row_number() return for the next product?"
    options:
      - "Both return 3"
      - "rank() returns 4, row_number() returns 3"
      - "rank() returns 3, row_number() returns 4"
    answer: 1
    explanation: "rank() gives tied rows the same number and then skips. row_number() numbers rows 1, 2, 3 with no gaps, breaking ties arbitrarily. dense_rank() gives ties the same number without skipping."
  - question: "Why can't you write WHERE rnk <= 2 for a rank computed in the same SELECT?"
    options:
      - "Because WHERE runs before window functions are computed"
      - "Because rank is a reserved word"
      - "You can; it works everywhere"
    answer: 0
    explanation: "Window functions are evaluated after WHERE, GROUP BY and HAVING. QUALIFY is the filter that runs after them. Without QUALIFY you would wrap the query in a subquery."
exercises:
  - title: "How dominant is each category's best seller?"
    prompt: |
      For each category, find the single best-selling product and the share of the category's
      revenue it brings in, as a percentage with two decimals. Use one window function to
      compute the category total and another to pick the top product.
    hint: "sum(r) OVER (PARTITION BY category) gives the category total on every row. QUALIFY row_number() ... = 1 keeps one row."
    solution: |
      ```sql
      WITH s AS (
          SELECT p.category, p.sku, sum(i.quantity * i.unit_price) AS r
          FROM orders o
          JOIN order_items i USING (order_id)
          JOIN products p USING (product_id)
          WHERE o.status = 'completed'
          GROUP BY ALL
      )
      SELECT category, sku, round(100 * r / sum(r) OVER (PARTITION BY category), 2) AS share
      FROM s
      QUALIFY row_number() OVER (PARTITION BY category ORDER BY r DESC) = 1
      ORDER BY share DESC;
      ```
      Every best seller brings in between 3.4% and 3.9% of its category: SPO-0276 leads with
      3.92% and ELE-0027 is lowest at 3.40%. With 50 products per category, an even split
      would be 2% each, so no single product dominates. That is useful to know before anyone
      proposes a campaign built around one hero product.
---

Some questions need a value from other rows: the previous month's revenue, a customer's
previous order, a product's rank within its category. `GROUP BY` cannot do this, because it
collapses rows. Window functions can, and they are the most useful tool in analytical SQL.

## A window is a set of rows around each row

A window function looks like an aggregate followed by `OVER (...)`:

```sql
sum(amount) OVER (PARTITION BY category ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
```

The `OVER` clause has three optional parts:

- `PARTITION BY` splits the rows into groups, like `GROUP BY`, but keeps every row.
- `ORDER BY` sorts the rows inside each partition. Ranking and `lag` need it, and so does any
  running total.
- A **frame** picks which sorted rows count for the current row. With `ORDER BY` and no
  frame, the default runs from the start of the partition to the current row, which is why
  `sum(...) OVER (ORDER BY month)` is a running total. `ROWS BETWEEN 2 PRECEDING AND CURRENT
  ROW` gives a three-month moving sum.

Window functions run after `WHERE`, `GROUP BY` and `HAVING`, so you can put an aggregate
inside a window, as in `rank() OVER (ORDER BY sum(amount) DESC)`. To filter on the result,
DuckDB offers `QUALIFY`, which runs after the windows.

Start `windows.py` with a temporary view, so the queries can share the completed order lines
without repeating the join:

```sql
CREATE TEMP VIEW lines AS
SELECT o.order_id, o.customer_id, o.ordered_at, i.product_id, i.quantity * i.unit_price AS amount
FROM orders o JOIN order_items i USING (order_id)
WHERE o.status = 'completed'
```

A temp view is just a saved query. It disappears when the connection closes and works even on
a read-only database.

## Ranking within groups

Which two products earn the most in each category?

```sql
SELECT p.category, p.sku, round(sum(l.amount)) AS revenue,
       rank() OVER (PARTITION BY p.category ORDER BY sum(l.amount) DESC) AS rnk
FROM lines l JOIN products p USING (product_id)
GROUP BY p.category, p.sku
QUALIFY rnk <= 2
ORDER BY p.category, rnk
```

```text title="output"
┌─────────────┬──────────┬──────────┬───────┐
│  category   │   sku    │ revenue  │  rnk  │
│   varchar   │ varchar  │  double  │ int64 │
├─────────────┼──────────┼──────────┼───────┤
│ beauty      │ BEA-0179 │  28586.0 │     1 │
│ beauty      │ BEA-0155 │  28069.0 │     2 │
│ books       │ BOO-0229 │  21704.0 │     1 │
│ books       │ BOO-0243 │  20971.0 │     2 │
│ electronics │ ELE-0027 │ 215993.0 │     1 │
│ electronics │ ELE-0043 │ 210878.0 │     2 │
│ fashion     │ FAS-0150 │  47685.0 │     1 │
│ fashion     │ FAS-0113 │  46350.0 │     2 │
│ home        │ HOM-0067 │  66469.0 │     1 │
│ home        │ HOM-0058 │  62320.0 │     2 │
│ sports      │ SPO-0276 │  83816.0 │     1 │
│ sports      │ SPO-0256 │  81037.0 │     2 │
└─────────────┴──────────┴──────────┴───────┘
  12 rows                         4 columns
```

The ranking runs per category, on the grouped revenue, and `QUALIFY` keeps the top two. In
electronics the top two are worth about 210,000 each, while in books they bring in about
21,000. Ranks only compare products within one category, which is exactly what a category
manager wants.

## Comparing with the previous row

How fast is revenue growing?

```sql
WITH monthly AS (
    SELECT date_trunc('month', ordered_at)::DATE AS month, sum(amount) AS revenue
    FROM lines GROUP BY month
)
SELECT month,
       round(revenue) AS revenue,
       round(100 * (revenue / lag(revenue) OVER (ORDER BY month) - 1), 1) AS growth_pct,
       round(sum(revenue) OVER (ORDER BY month)) AS running_total
FROM monthly
ORDER BY month
```

```text title="output"
┌────────────┬──────────┬────────────┬───────────────┐
│   month    │ revenue  │ growth_pct │ running_total │
│    date    │  double  │   double   │    double     │
├────────────┼──────────┼────────────┼───────────────┤
│ 2025-01-01 │ 261323.0 │       NULL │      261323.0 │
│ 2025-02-01 │ 372248.0 │       42.4 │      633571.0 │
│ 2025-03-01 │ 516926.0 │       38.9 │     1150497.0 │
│ 2025-04-01 │ 564493.0 │        9.2 │     1714990.0 │
│ 2025-05-01 │ 698151.0 │       23.7 │     2413141.0 │
│ 2025-06-01 │ 689190.0 │       -1.3 │     3102331.0 │
│ 2025-07-01 │ 780183.0 │       13.2 │     3882514.0 │
│ 2025-08-01 │ 831196.0 │        6.5 │     4713710.0 │
│ 2025-09-01 │ 772590.0 │       -7.1 │     5486299.0 │
│ 2025-10-01 │ 820482.0 │        6.2 │     6306782.0 │
│ 2025-11-01 │ 863010.0 │        5.2 │     7169792.0 │
│ 2025-12-01 │ 997111.0 │       15.5 │     8166903.0 │
│ 2026-01-01 │ 883472.0 │      -11.4 │     9050375.0 │
│ 2026-02-01 │ 809519.0 │       -8.4 │     9859894.0 │
└────────────┴──────────┴────────────┴───────────────┘
  14 rows                                  4 columns
```

`lag(revenue)` is the value one row earlier in the window's order, and NULL for the first row.
Dividing by it gives month-over-month growth. The running total uses `sum` over the default
frame. Notice the shape: early growth of 40% a month is the shop filling up with customers.
The December rise of 15.5% and the January fall of 11.4% are the end-of-year peak and the
quiet month after it.

`lead()` looks forward instead. `first_value()`, `last_value()` and `nth_value()` pick a
particular row of the frame.

## Gaps between a customer's orders

How long do customers wait between orders, and does it differ by channel?

```sql
WITH o AS (
    SELECT DISTINCT o.order_id, o.customer_id, o.ordered_at, c.channel
    FROM orders o JOIN customers c USING (customer_id)
    WHERE o.status = 'completed'
), gaps AS (
    SELECT channel,
           date_diff('day', lag(ordered_at) OVER (PARTITION BY customer_id ORDER BY ordered_at),
                     ordered_at) AS gap_days
    FROM o
)
SELECT channel, count(gap_days) AS repeat_orders,
       median(gap_days) AS median_gap, round(avg(gap_days), 1) AS mean_gap
FROM gaps
GROUP BY channel
ORDER BY median_gap
```

```text title="output"
┌─────────────┬───────────────┬────────────┬──────────┐
│   channel   │ repeat_orders │ median_gap │ mean_gap │
│   varchar   │     int64     │   double   │  double  │
├─────────────┼───────────────┼────────────┼──────────┤
│ social      │          3128 │       12.0 │     17.7 │
│ paid_search │          5979 │       14.0 │     19.9 │
│ organic     │         15096 │       16.0 │     23.5 │
│ referral    │          5710 │       17.0 │     25.5 │
└─────────────┴───────────────┴────────────┴──────────┘
```

The `o` step takes `DISTINCT` orders, because the 40 duplicated orders would otherwise create
gaps of zero days. Then `lag(ordered_at) OVER (PARTITION BY customer_id ORDER BY ordered_at)`
gives each order the date of the same customer's previous order. A customer's first order has
no previous order, so its gap is NULL, and `count(gap_days)` skips it.

The median gap is 12 to 17 days in every channel. **The gap between orders is not what
separates the channels.** In the data generator, the gap is drawn the same way for everyone.
Social media customers even show a slightly shorter gap, because only customers who reorder
quickly manage a second order before they leave. The real difference is how long customers
keep ordering at all, which is the subject of the next lesson.

This is a pattern worth remembering. A statistic computed only on customers who survive long
enough to show it, such as "time between orders", is biased toward fast customers. Analysts
call this survivorship bias.

## Window functions in one line each

| Function | Returns |
| --- | --- |
| `row_number()` | 1, 2, 3 … with ties broken arbitrarily |
| `rank()`, `dense_rank()` | position with ties equal; rank skips after ties, dense_rank does not |
| `ntile(n)` | which of n equal buckets the row falls in |
| `lag(x, k)`, `lead(x, k)` | x from k rows before or after |
| `sum`, `avg`, `count`, `min`, `max` over a frame | running or moving aggregates |
| `percent_rank()`, `cume_dist()` | relative position between 0 and 1 |
