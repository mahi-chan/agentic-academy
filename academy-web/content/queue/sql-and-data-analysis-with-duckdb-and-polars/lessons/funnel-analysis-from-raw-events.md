---
title: "Funnel analysis from raw events"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Turn a raw event log into one row per session with the furthest step reached"
  - "Build a conversion funnel split by device and read step-by-step rates"
  - "Size a problem by estimating what fixing it would be worth"
resources:
  - title: "DuckDB aggregate functions"
    url: "https://duckdb.org/docs/stable/sql/functions/aggregates"
    type: documentation
    source: "DuckDB"
    note: "any_value, bool_or, FILTER clauses and the rest used in this lesson."
  - title: "Funnel analysis"
    url: "https://en.wikipedia.org/wiki/Funnel_analysis"
    type: article
    source: "Wikipedia"
    note: "A short overview of the method and its uses."
quiz:
  - question: "Why does the funnel query first reduce events to one row per session?"
    options:
      - "Because a session can have many view events, and the funnel counts sessions, not events"
      - "Because DuckDB cannot count more than a million rows"
      - "To remove the purchase events"
    answer: 0
    explanation: "Raw logs are at event grain. A funnel is at session grain. Reducing to the furthest step reached per session gives one clean row each."
  - question: "Mobile converts 7.38% of sessions overall and desktop 14.35%. Which step explains most of the gap?"
    options:
      - "View to cart (30.0% against 32.0%)"
      - "Cart to checkout (54.8% against 60.0%)"
      - "Checkout to purchase (44.8% against 74.8%)"
    answer: 2
    explanation: "The first two steps differ by a few points. The last step loses 30 points, so people on mobile reach checkout and then give up."
  - question: "What does count(*) FILTER (furthest >= 3) compute?"
    options:
      - "The number of rows where the session reached checkout or beyond"
      - "The third row of each group"
      - "Rows where furthest is exactly 3"
    answer: 0
    explanation: "FILTER restricts the rows that one aggregate sees, so several conditional counts fit in one pass over the data."
exercises:
  - title: "An outage or a lasting problem?"
    prompt: |
      Split the checkout-to-purchase rate by quarter and device. If the mobile problem came from
      one bad release, you would see it in one or two quarters. What do you see?
    hint: "Group sessions by date_trunc('quarter', min(event_at)) and use bool_or(event = 'checkout')."
    solution: |
      ```sql
      WITH s AS (
          SELECT session_id, any_value(device) AS device, min(event_at) AS started,
                 bool_or(event = 'checkout') AS co, bool_or(event = 'purchase') AS pu
          FROM events GROUP BY ALL
      )
      SELECT date_trunc('quarter', started)::DATE AS quarter, device,
             count(*) FILTER (co) AS checkouts,
             round(100 * count(*) FILTER (pu) / count(*) FILTER (co), 1) AS rate
      FROM s GROUP BY ALL ORDER BY quarter, device;
      ```
      Desktop finishes 74% to 76% of checkouts in every quarter, and mobile 44% to 45% in every
      quarter, from the start of 2025 to mid-2026. The gap is steady, so it is not an outage.
      It looks like a lasting problem with the mobile checkout itself, such as a long form or
      a payment step that is hard to use on a phone. That is where to look next, with session
      recordings or by testing the checkout on a phone.
---

Orders tell you what people bought. Events tell you what they tried to do. In this lesson you
turn about a million raw web events into a funnel and find a problem that the order data could
never show.

## The event log

Each row of `events` is one action in one session: a page view, an add to cart, a checkout or
a purchase, with the device and a timestamp. A session can have several views but at most one
of each later step. Event logs like this come from analytics tools on almost every website,
usually much messier than this one.

A funnel asks: of the sessions that started, how many reached each step? You need to change
grain from **one row per event** to **one row per session**, recording the furthest step the
session reached.

## From events to sessions

`funnel.py` does this in a CTE:

```python title="funnel.py"
"""A conversion funnel from raw web events, split by device."""
import duckdb

con = duckdb.connect("data/shop.duckdb", read_only=True)

funnel = con.sql("""
    WITH steps AS (                          -- one row per session: the furthest step reached
        SELECT session_id, any_value(device) AS device,
               max(CASE event WHEN 'view' THEN 1 WHEN 'add_to_cart' THEN 2
                              WHEN 'checkout' THEN 3 WHEN 'purchase' THEN 4 END) AS furthest
        FROM events
        GROUP BY session_id
    )
    SELECT device,
           count(*)                         AS sessions,
           count(*) FILTER (furthest >= 2)  AS carted,
           count(*) FILTER (furthest >= 3)  AS checked_out,
           count(*) FILTER (furthest >= 4)  AS purchased
    FROM steps
    GROUP BY device
    ORDER BY device
""")
print(funnel)

print(con.sql("""
    SELECT device,
           round(100 * carted / sessions, 1)       AS view_to_cart,
           round(100 * checked_out / carted, 1)    AS cart_to_checkout,
           round(100 * purchased / checked_out, 1) AS checkout_to_purchase,
           round(100 * purchased / sessions, 2)    AS overall
    FROM funnel
    ORDER BY device
"""))

# How many purchases would mobile gain at the desktop checkout rate?
gain = con.sql("""
    SELECT round(m.checked_out * (d.purchased / d.checked_out) - m.purchased) AS extra
    FROM funnel m, funnel d
    WHERE m.device = 'mobile' AND d.device = 'desktop'
""").fetchall()[0][0]
print(f"mobile purchases gained at the desktop checkout rate: {gain:,.0f}")
```

The `steps` CTE maps each event name to a number with `CASE` and takes the `max` per session,
which gives the furthest step reached. `any_value(device)` takes the device of any row, which
is safe because one session uses one device. (You could check that assumption with
`count(DISTINCT device)` per session. It is always 1 here.)

The main query then counts sessions reaching each step with `FILTER`. Writing `furthest >= 2`
rather than `= 2` is what makes it a funnel: a session that purchased also carted and checked
out.

The first result is a relation stored in the Python variable `funnel`. The second query reads
`FROM funnel`, and DuckDB finds that relation by its variable name, just as it found the Polars
frame in the last lesson. This lets you build an analysis step by step in Python while keeping
each step in SQL.

```bash title="terminal"
uv run funnel.py
```

```text title="output"
┌─────────┬──────────┬────────┬─────────────┬───────────┐
│ device  │ sessions │ carted │ checked_out │ purchased │
│ varchar │  int64   │ int64  │    int64    │   int64   │
├─────────┼──────────┼────────┼─────────────┼───────────┤
│ desktop │   135201 │  43251 │       25930 │     19396 │
│ mobile  │   164799 │  49503 │       27136 │     12154 │
└─────────┴──────────┴────────┴─────────────┴───────────┘

┌─────────┬──────────────┬──────────────────┬──────────────────────┬─────────┐
│ device  │ view_to_cart │ cart_to_checkout │ checkout_to_purchase │ overall │
│ varchar │    double    │      double      │        double        │ double  │
├─────────┼──────────────┼──────────────────┼──────────────────────┼─────────┤
│ desktop │         32.0 │             60.0 │                 74.8 │   14.35 │
│ mobile  │         30.0 │             54.8 │                 44.8 │    7.38 │
└─────────┴──────────────┴──────────────────┴──────────────────────┴─────────┘

mobile purchases gained at the desktop checkout rate: 8,144
```

## Reading the funnel

Read the step rates, not only the counts. Mobile has more sessions than desktop, 164,799
against 135,201, so mobile counts look large even where mobile performs worse.

- **View to cart:** 30.0% on mobile and 32.0% on desktop. Close.
- **Cart to checkout:** 54.8% and 60.0%. A small gap.
- **Checkout to purchase:** 44.8% and 74.8%. **A 30-point gap.**

People on mobile browse and fill carts nearly as well as people on desktop. Then, at the last
step, more than half of them give up. Overall, mobile converts 7.38% of sessions, about half
of desktop's 14.35%, and almost all of that difference comes from the last step.

## Sizing the problem

A finding is more useful with a number attached that says what it is worth. The last query
asks: if mobile checkouts finished at the desktop rate, how many extra purchases would there
have been?

27,136 mobile checkouts × 74.8% desktop rate − 12,154 actual purchases ≈ **8,144 extra
purchases** over the 18 months, an increase of about two thirds on mobile.

That estimate makes assumptions. It assumes mobile shoppers would behave like desktop
shoppers if checkout were equally easy, which may be optimistic because people on phones may
be browsing more casually. Present it as an upper bound and say what it assumes. A
quick calculation with its assumptions stated is still far more useful than "mobile conversion
is low".

## Funnels in practice

Real funnels need a few more decisions, which you should always state when you present one:

- **What starts a session,** and how long a gap ends it. Analytics tools often use 30 minutes
  of no activity.
- **Whether steps must happen in order.** Here they always do. In real logs, someone may open
  checkout directly from a saved link.
- **The time window:** a purchase three days after a cart might count for that session or not.
- **Which sessions to exclude,** such as bots and staff.

Each choice changes the rates, so write them down next to the chart.
