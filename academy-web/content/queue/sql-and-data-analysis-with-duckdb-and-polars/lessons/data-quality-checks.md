---
title: "Data quality checks"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Write checks for uniqueness, valid values, referential integrity and business rules"
  - "Set tolerances for problems that are acceptable in small amounts"
  - "Decide, with evidence, whether an odd pattern is an error or real behaviour"
resources:
  - title: "Data quality dimensions"
    url: "https://en.wikipedia.org/wiki/Data_quality"
    type: article
    source: "Wikipedia"
    note: "Accuracy, completeness, consistency, timeliness and the rest."
  - title: "dbt data tests"
    url: "https://docs.getdbt.com/docs/build/data-tests"
    type: documentation
    source: "dbt Labs"
    note: "The same idea as this lesson's checks, built into a popular pipeline tool."
videos:
  - youtubeId: "7UQ91Ib7PtU"
    title: "How to test your Data Pipelines with Great Expectations"
    channel: "BI Insights Inc"
quiz:
  - question: "Each check in checks.py is a query that counts bad rows. Why count rather than return the rows?"
    options:
      - "A single number is easy to compare with zero or a limit, and the script can decide pass or fail automatically"
      - "DuckDB cannot return rows from a check"
      - "Counting is the only way to find duplicates"
    answer: 0
    explanation: "A count turns each rule into a pass or fail result. When a check fails, you then look at sample rows to understand why, as the script does for duplicates."
  - question: "Why does the missing-country check have a 2% limit while duplicate orders must be zero?"
    options:
      - "Missing countries are harmless in small numbers, but a duplicated order inflates revenue and order counts directly"
      - "Countries are less important than orders in every business"
      - "DuckDB cannot count NULLs exactly"
    answer: 0
    explanation: "Tolerances should follow the damage a problem does. A few unknown countries shift a country chart slightly. A duplicate order is counted as real revenue."
  - question: "What does ANTI JOIN check in 'orders: unknown customer_id'?"
    options:
      - "Orders whose customer_id does not exist in customers"
      - "Customers with no orders"
      - "Orders with a NULL status"
    answer: 0
    explanation: "This is referential integrity: every foreign key should point at a real row."
exercises:
  - title: "Error or real behaviour?"
    prompt: |
      Count the (order_id, product_id) pairs that appear more than once in `order_items`,
      and count how many rows `SELECT DISTINCT * FROM order_items` returns compared with the
      full table. Should the pipeline drop these repeated rows like it drops duplicate orders?
      Look at make_data.py before you answer.
    hint: "GROUP BY order_id, product_id HAVING count(*) > 1"
    solution: |
      ```sql
      SELECT count(*) FROM (
          SELECT order_id, product_id FROM order_items GROUP BY ALL HAVING count(*) > 1);
      SELECT count(*) FROM (SELECT DISTINCT * FROM order_items);
      SELECT count(*) FROM order_items;
      ```
      369 pairs repeat, and DISTINCT returns 115,095 rows against 115,271, so 176 rows are
      exact copies. But make_data.py picks each line's product independently, so the same
      product can be added twice to one order, sometimes with the same quantity. These are real
      lines, not copies, and dropping them would remove real revenue. The pipeline must not use
      DISTINCT on order items. In a real company you would ask the team that owns the source
      system whether repeated lines are possible. A check that flags this pattern is still
      useful, but as a warning to investigate rather than a failure.
---

Every number in the earlier lessons came from raw data that you had not checked. You found
hints of trouble along the way: a join that returned 96 extra rows, duplicate orders that would
have created zero-day gaps. In this lesson you check the data properly, as you would before
building anything others will rely on.

## What to check

Most data problems fall into a few families, and each has a standard check:

- **Uniqueness:** a key appears once. Duplicates usually come from retries, double loads or
  joins upstream.
- **Validity:** values come from an allowed set or range, such as status values, positive
  quantities or prices below a limit.
- **Completeness:** required fields are present, with tolerances where some gaps are acceptable.
- **Referential integrity:** foreign keys point at real rows.
- **Consistency and business rules:** facts agree with each other. An order should not come
  before the customer signed up. A purchase event should not appear without a checkout.

## The checks

`checks.py` writes each rule as a query that counts bad rows, then compares the count with
zero, or with a tolerance where one is set:

```python title="checks.py"
"""Data quality checks: find problems before they reach a dashboard."""
import duckdb

con = duckdb.connect("data/shop.duckdb", read_only=True)

CHECKS = {
    "orders: duplicate rows": """
        SELECT count(*) - count(DISTINCT order_id) FROM orders""",
    "orders: unknown customer_id": """
        SELECT count(*) FROM orders o ANTI JOIN customers c USING (customer_id)""",
    "orders: status outside the allowed set": """
        SELECT count(*) FROM orders WHERE status NOT IN ('completed', 'cancelled', 'refunded')""",
    "orders: placed before the customer signed up": """
        SELECT count(*) FROM orders o JOIN customers c USING (customer_id)
        WHERE o.ordered_at::DATE < c.signup_date""",
    "order_items: quantity <= 0": """
        SELECT count(*) FROM order_items WHERE quantity <= 0""",
    "order_items: unknown product_id": """
        SELECT count(*) FROM order_items i ANTI JOIN products p USING (product_id)""",
    "order_items: price above 1.0x list price": """
        SELECT count(*) FROM order_items i JOIN products p USING (product_id)
        WHERE i.unit_price > p.list_price + 0.005""",
    "customers: missing country": """
        SELECT count(*) FROM customers WHERE country IS NULL""",
    "events: purchase without a checkout in the session": """
        SELECT count(*) FROM (
            SELECT session_id FROM events GROUP BY session_id
            HAVING bool_or(event = 'purchase') AND NOT bool_or(event = 'checkout'))""",
}
# Some problems are tolerable in small amounts; anything over the limit fails the run.
LIMITS = {"customers: missing country": 0.02}       # as a share of rows
TOTALS = {"customers: missing country": "SELECT count(*) FROM customers"}

failed = 0
for name, sql in CHECKS.items():
    bad = con.execute(sql).fetchall()[0][0]
    if name in LIMITS:
        share = bad / con.execute(TOTALS[name]).fetchall()[0][0]
        ok = share <= LIMITS[name]
        detail = f"{bad:,} ({share:.1%}, limit {LIMITS[name]:.0%})"
    else:
        ok = bad == 0
        detail = f"{bad:,}"
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name:<52} {detail}")
print(f"\n{failed} of {len(CHECKS)} checks failed")

print("\nA sample of the duplicated orders:")
print(con.sql("""
    SELECT order_id, customer_id, ordered_at, status, count(*) AS copies
    FROM orders GROUP BY ALL HAVING count(*) > 1 ORDER BY order_id LIMIT 3"""))
```

The design is deliberately simple. Checks are data: a dictionary from a readable name to a
query. Adding a check is one line, the output reads like a report, and the script could exit
with an error code when anything fails, which is what a scheduled pipeline needs. Tools such as
dbt tests and Great Expectations work on the same idea, with more features around it.

The price check allows half a cent above list price, because prices are floats and the sale
price is computed by multiplying, so an exact comparison could fail on rounding alone.

```bash title="terminal"
uv run checks.py
```

```text title="output"
FAIL  orders: duplicate rows                               40
PASS  orders: unknown customer_id                          0
PASS  orders: status outside the allowed set               0
PASS  orders: placed before the customer signed up         0
FAIL  order_items: quantity <= 0                           25
PASS  order_items: unknown product_id                      0
PASS  order_items: price above 1.0x list price             0
PASS  customers: missing country                           204 (1.0%, limit 2%)
PASS  events: purchase without a checkout in the session   0

2 of 9 checks failed

A sample of the duplicated orders:
┌──────────┬─────────────┬─────────────────────┬───────────┬────────┐
│ order_id │ customer_id │     ordered_at      │  status   │ copies │
│  int64   │    int64    │      timestamp      │  varchar  │ int64  │
├──────────┼─────────────┼─────────────────────┼───────────┼────────┤
│     3348 │        1287 │ 2025-02-06 14:29:43 │ completed │      2 │
│     4137 │        1612 │ 2025-04-19 13:10:32 │ completed │      2 │
│     4465 │        1753 │ 2025-03-25 10:33:53 │ completed │      2 │
└──────────┴─────────────┴─────────────────────┴───────────┴────────┘
```

## What the checks found

- **40 duplicate orders.** The sample shows each one appears twice with identical values,
  which is the typical result of a load that ran twice or an upstream retry. Including them
  overstates revenue. The fix is to keep one copy, which is safe here because the copies are
  identical in every column.
- **25 order lines with a negative quantity.** These might be returns recorded badly, or a
  sign error in an export. Without a way to ask, the safe choice is to exclude them from sales
  and count them separately, rather than letting them quietly reduce revenue.
- **1.0% of customers with no country**, below the 2% limit. The pipeline will label them
  `unknown` so they stay visible in country breakdowns.

Everything else passed: no orphans, no invalid statuses, no orders before sign-up, no lines
priced above list, and no purchases without a checkout. Passing checks matter too. They are why
you can trust the funnel and the joins you built earlier.

## How much did the problems matter?

The Polars lesson found completed revenue of 13,049,739 on the raw data. After removing
duplicates and negative lines, the pipeline in the next lesson finds 13,040,141, a difference of
about 0.07%. That small difference is a reason to keep checking, not to stop. These problems
were planted at a low rate. In real data, a double load can duplicate a whole day's orders, and
the same checks would catch it.

## Error or real behaviour?

Not everything odd is an error. The exercise shows a pattern that looks like duplication but
comes from how orders are built. Before you "fix" something, find out how the data is made: read
the code that writes it, or ask the people who own it. Cleaning away real behaviour is as
harmful as leaving errors in.

## Where checks belong

Run checks at three points: when data arrives (on raw files), before you publish results (on
the tables people query), and whenever an upstream system changes. The next lesson builds them
into the pipeline as a gate that stops publishing when a check fails.
