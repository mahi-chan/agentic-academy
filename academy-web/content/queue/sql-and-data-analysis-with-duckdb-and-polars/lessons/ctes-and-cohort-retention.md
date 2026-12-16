---
title: "CTEs and cohort retention"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Break a long query into named steps with common table expressions"
  - "Build a monthly cohort retention table from raw orders"
  - "Reshape long results into a wide table with PIVOT"
resources:
  - title: "DuckDB WITH clause"
    url: "https://duckdb.org/docs/stable/sql/query_syntax/with"
    type: documentation
    source: "DuckDB"
    note: "CTEs, including materialised and recursive ones."
  - title: "DuckDB PIVOT statement"
    url: "https://duckdb.org/docs/stable/sql/statements/pivot"
    type: documentation
    source: "DuckDB"
    note: "PIVOT and UNPIVOT, with the simplified syntax used here."
videos:
  - youtubeId: "_SanZ41uTlw"
    title: "SQL WITH Statements (Common Table Expressions - CTE)"
    channel: "Becoming a Data Scientist"
quiz:
  - question: "What is the main benefit of writing a query as a chain of CTEs?"
    options:
      - "It always runs faster than subqueries"
      - "Each step has a name and can be read, checked and reused on its own"
      - "It lets you skip GROUP BY"
    answer: 1
    explanation: "Speed is usually the same, because the optimiser sees through CTEs. The win is clarity: you can run any step alone to check it."
  - question: "In a cohort table, what does the value in row 2025-03 and column 2 mean?"
    options:
      - "The share of customers who first ordered in March 2025 and ordered again in May 2025"
      - "Revenue in March 2025 divided by 2"
      - "The number of customers who signed up in March and February"
    answer: 0
    explanation: "Rows are cohorts, defined by the first order month. Columns count months since that first order."
  - question: "Why does the query keep only cohorts before July 2025 and months 0 to 6?"
    options:
      - "Later cohorts have not had six months yet, so their right-hand cells would be empty or misleading"
      - "DuckDB cannot pivot more than seven columns"
      - "Those cohorts have no customers"
    answer: 0
    explanation: "A cohort from May 2026 can only show months 0 and 1. Restricting to cohorts that have all seven months makes every row comparable."
exercises:
  - title: "Retention by channel"
    prompt: |
      Reuse the cohort logic, but instead of grouping by cohort month, group by the
      customer's acquisition channel. For cohorts before July 2025, what share of each
      channel's customers ordered in month 3 and in month 6 after their first order?
    hint: "Count customers with month_n = 0 as the base, then use count(*) FILTER (month_n = 3)."
    solution: |
      ```sql
      WITH lines AS (
          SELECT DISTINCT o.customer_id, o.ordered_at
          FROM orders o JOIN order_items i USING (order_id)
          WHERE o.status = 'completed'
      ), firsts AS (
          SELECT customer_id, date_trunc('month', min(ordered_at))::DATE AS cohort
          FROM lines GROUP BY ALL
      ), act AS (
          SELECT DISTINCT l.customer_id,
                 date_diff('month', f.cohort, date_trunc('month', l.ordered_at)::DATE) AS m
          FROM lines l JOIN firsts f USING (customer_id)
          WHERE f.cohort < DATE '2025-07-01'
      )
      SELECT c.channel,
             round(100 * count(*) FILTER (m = 3) / count(*) FILTER (m = 0), 1) AS month_3,
             round(100 * count(*) FILTER (m = 6) / count(*) FILTER (m = 0), 1) AS month_6
      FROM act JOIN customers c USING (customer_id)
      GROUP BY ALL
      ORDER BY month_3 DESC;
      ```
      Referral keeps 40.2% in month 3 and 26.0% in month 6. Organic keeps 29.7% and 13.6%,
      paid search 16.0% and 2.9%, and social only 9.8% and 1.2%. This is the real reason a
      referral customer is worth more than twice a social one: they keep ordering for much
      longer.
---

Retention is the question every subscription and shop business asks: of the customers we won,
how many are still here? Answering it needs several steps, and CTEs let you write those steps
as one readable query.

## Common table expressions

A CTE names a subquery at the top of a query:

```sql
WITH monthly AS (
    SELECT date_trunc('month', ordered_at)::DATE AS month, sum(amount) AS revenue
    FROM lines GROUP BY month
)
SELECT * FROM monthly WHERE revenue > 800000;
```

You can chain as many as you like, separated by commas, and each one can use the ones before
it. Write long queries this way: each CTE does one thing, its name says what, and you can check
any step by temporarily ending the query with `SELECT * FROM that_step`. The optimiser treats
CTEs much like subqueries, so they rarely cost speed.

## What a cohort table shows

A **cohort** is a group of customers who started at the same time. Here, a customer belongs to
the cohort of the month of their first completed order. For each cohort you then ask: what
share of these customers placed an order 1 month later, 2 months later, and so on?

The result is a triangle-shaped table, with one row per cohort and one column per month since
the start. Read across a row to see one cohort fade. Read down a column to see whether newer
cohorts retain better or worse than older ones.

## Building it in four steps

Here is the full `windows.py`, with the cohort query at the end:

```python title="windows.py"
"""Window functions and CTEs: rankings, gaps between orders, growth and cohort retention."""
import duckdb

con = duckdb.connect("data/shop.duckdb", read_only=True)
con.sql("""
    CREATE TEMP VIEW lines AS
    SELECT o.order_id, o.customer_id, o.ordered_at, i.product_id, i.quantity * i.unit_price AS amount
    FROM orders o JOIN order_items i USING (order_id)
    WHERE o.status = 'completed'
""")

print("1. Top 2 products by revenue in each category")
print(con.sql("""
    SELECT p.category, p.sku, round(sum(l.amount)) AS revenue,
           rank() OVER (PARTITION BY p.category ORDER BY sum(l.amount) DESC) AS rnk
    FROM lines l JOIN products p USING (product_id)
    GROUP BY p.category, p.sku
    QUALIFY rnk <= 2
    ORDER BY p.category, rnk
"""))

print("2. Month-over-month revenue growth with a running total")
print(con.sql("""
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
""").limit(14))

print("3. Days between a customer's consecutive orders, by channel")
print(con.sql("""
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
"""))

print("4. Monthly cohort retention: % of each first-order cohort still ordering")
print(con.sql("""
    WITH firsts AS (
        SELECT customer_id, date_trunc('month', min(ordered_at))::DATE AS cohort
        FROM lines GROUP BY customer_id
    ), activity AS (
        SELECT DISTINCT l.customer_id, f.cohort,
               date_diff('month', f.cohort, date_trunc('month', l.ordered_at)::DATE) AS month_n
        FROM lines l JOIN firsts f USING (customer_id)
    ), sizes AS (
        SELECT cohort, count(*) AS size FROM firsts GROUP BY cohort
    ), table_long AS (
        SELECT a.cohort, s.size, a.month_n, round(100 * count(*) / s.size) AS pct
        FROM activity a JOIN sizes s USING (cohort)
        WHERE a.month_n <= 6 AND a.cohort < DATE '2025-07-01'
        GROUP BY a.cohort, s.size, a.month_n
    )
    PIVOT table_long ON month_n USING first(pct) GROUP BY cohort, size ORDER BY cohort
"""))
```

The cohort query is built in four steps:

1. **firsts:** each customer's first order month, which defines their cohort.
2. **activity:** every month in which each customer ordered, as a number of months since their
   cohort. `DISTINCT` makes a customer count once per month, however many orders they placed.
   `date_diff('month', a, b)` counts month boundaries crossed, so January to March is 2.
3. **sizes:** how many customers are in each cohort.
4. **table_long:** for each cohort and month number, the percentage still active. It keeps
   cohorts that have had at least six months and month numbers up to 6.

The final statement turns `table_long` from one row per cohort and month into one row per
cohort with a column per month. `PIVOT table_long ON month_n USING first(pct)` creates a column
for each distinct `month_n`, filled with that cell's percentage. In standard SQL you would
write one `max(CASE WHEN month_n = 1 THEN pct END)` per column. PIVOT does that for you.

One detail cost the author a few minutes and may cost you one too. DuckDB will not pivot a
subquery that mixes aggregates with plain columns in some layouts, and reports "Cannot mix
aggregates with non-aggregated columns". Pivoting a named CTE, as here, avoids the problem and
reads better anyway.

```bash title="terminal"
uv run windows.py
```

```text title="output"
┌────────────┬───────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┐
│   cohort   │ size  │   0    │   1    │   2    │   3    │   4    │   5    │   6    │
│    date    │ int64 │ double │ double │ double │ double │ double │ double │ double │
├────────────┼───────┼────────┼────────┼────────┼────────┼────────┼────────┼────────┤
│ 2025-01-01 │   585 │  100.0 │   40.0 │   31.0 │   25.0 │   18.0 │   11.0 │    9.0 │
│ 2025-02-01 │   612 │  100.0 │   42.0 │   27.0 │   22.0 │   15.0 │   13.0 │    9.0 │
│ 2025-03-01 │   712 │  100.0 │   40.0 │   31.0 │   21.0 │   17.0 │   13.0 │    8.0 │
│ 2025-04-01 │   683 │  100.0 │   42.0 │   32.0 │   24.0 │   16.0 │   12.0 │   10.0 │
│ 2025-05-01 │   732 │  100.0 │   40.0 │   28.0 │   24.0 │   16.0 │   13.0 │    8.0 │
│ 2025-06-01 │   697 │  100.0 │   44.0 │   32.0 │   23.0 │   16.0 │   12.0 │   12.0 │
└────────────┴───────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘
```

## Reading the table

- **Month 0 is always 100%.** Everyone in a cohort ordered in their first month, by definition.
- **Month 1 is 40% to 44%.** More than half of new buyers never come back the next month. For
  most shops, this first drop is where the most improvement is possible.
- **Month 6 is 8% to 12%.** The curve keeps falling, with no flat part that would show a loyal
  core of customers. The generator's churn is exponential, so this is expected here. In real
  data, a curve that levels off tells you the shop has a group of regular customers.
- **The rows look alike.** Cohorts from January to June 2025 retain about equally well. If a
  change to the product had helped retention, later rows would sit higher.

The exercise splits the same retention by acquisition channel, and that split explains the
revenue gap you found in the joins lesson.

## When to use a cohort table

Cohorts separate two effects that a plain monthly chart mixes up: how many new customers you
win, and how long each one stays. Monthly revenue can rise while retention gets worse, as long
as enough new customers arrive. Only a cohort view shows that problem early, while there is
still time to act on it.
