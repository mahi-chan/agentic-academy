---
title: "RFM segmentation in Polars"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Compute recency, frequency and monetary value for every buyer"
  - "Score them into quintiles with a reusable Polars expression, handling ties"
  - "Turn scores into named segments and compare segments across channels"
resources:
  - title: "RFM (market research)"
    url: "https://en.wikipedia.org/wiki/RFM_(market_research)"
    type: article
    source: "Wikipedia"
    note: "The origin of the method and common variants."
  - title: "Polars conditional expressions"
    url: "https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.when.html"
    type: documentation
    source: "Polars"
    note: "pl.when, then and otherwise, used to name the segments."
videos:
  - youtubeId: "un0xtp7uFrE"
    title: "Customer Segmentation using RFM Analysis Introductory Video - Part 1"
    channel: "Aspire Systems"
quiz:
  - question: "Why is the recency score reversed, so that 5 means the smallest number of days?"
    options:
      - "Because a customer who bought recently is more valuable, and a high score should mean better on every dimension"
      - "Because Polars sorts dates backwards"
      - "To make the averages smaller"
    answer: 0
    explanation: "For frequency and money, more is better. For recency, fewer days since the last order is better, so its scale is flipped."
  - question: "About 30% of buyers ordered exactly once. What goes wrong if you score frequency with rank('ordinal')?"
    options:
      - "Nothing; ordinal and average ranks give the same scores"
      - "Customers with the same frequency get different scores depending on row order, so identical customers land in different segments"
      - "The query fails on ties"
    answer: 1
    explanation: "Ordinal ranking breaks ties by position. Average ranking gives tied values the same rank, so every one-order customer gets the same F score."
  - question: "Champions are 18.1% of buyers. What share of revenue do they bring in?"
    options:
      - "About 18%"
      - "About 38%"
      - "About 80%"
    answer: 1
    explanation: "Revenue is concentrated: the best fifth of buyers brings in more than a third of revenue. That is typical, and it is why keeping them matters so much."
exercises:
  - title: "Where do champions come from?"
    prompt: |
      Using `data/rfm.parquet` from the script, find the share of champions that came from
      each acquisition channel, and compare it with each channel's share of all customers.
      Which channel is over-represented among champions, and by how much?
    hint: "Filter to champions, join customers on customer_id, count by channel and divide by the total."
    solution: |
      ```python
      rfm = pl.read_parquet("data/rfm.parquet")
      customers = pl.read_csv("data/raw/customers.csv")

      def share(df):
          return (df.group_by("channel").len()
                    .with_columns(pct=(pl.col("len") / pl.col("len").sum() * 100).round(1))
                    .sort("pct", descending=True))

      print(share(rfm.filter(pl.col("segment") == "champions").join(customers, on="customer_id")))
      print(share(customers))
      ```
      Referral customers are 10.2% of all customers but 23.3% of champions, more than twice
      their share. Organic is 40.1% of customers and 52.2% of champions. Paid search (29.4%
      of customers, 17.3% of champions) and social (20.3%, 7.3%) are under-represented. If
      marketing has money for one channel, referral is the strongest case.
---

Retention and funnels describe the shop as a whole. To act, teams need to know **which
customers** to talk to and what to say. RFM is a simple, well-tested way to sort customers into
groups, and it needs nothing but order history.

## Three numbers per customer

- **Recency:** days since the customer's last order. Recent buyers are more likely to buy again.
- **Frequency:** how many orders they have placed.
- **Monetary value:** how much they have spent in total.

Each is scored from 1 to 5 by quintile, and combinations of scores get names. RFM is easy to
explain to people outside data teams, and that is a large part of why it is still widely used
decades after it was invented.

## The script

`rfm.py` starts by cleaning the two problems you have already seen: `unique()` drops exact
duplicate orders, and the filter drops lines with a quantity of zero or less. Module 6 handles
these properly. Here they would only skew the numbers.

```python title="rfm.py"
"""RFM segmentation in Polars: recency, frequency and money for every buyer."""
import polars as pl

pl.Config.set_fmt_float("full")

orders = pl.read_parquet("data/raw/orders.parquet").unique()          # drop exact duplicate orders
items = pl.read_parquet("data/raw/order_items.parquet").filter(pl.col("quantity") > 0)
customers = pl.read_csv("data/raw/customers.csv")

lines = (
    orders.filter(pl.col("status") == "completed")
    .join(items, on="order_id")
    .with_columns(amount=pl.col("quantity") * pl.col("unit_price"))
)
as_of = lines["ordered_at"].max()
print(f"analysis date: {as_of:%Y-%m-%d}")

rfm = lines.group_by("customer_id").agg(
    recency_days=(pl.lit(as_of) - pl.col("ordered_at").max()).dt.total_days(),
    frequency=pl.col("order_id").n_unique(),
    monetary=pl.col("amount").sum().round(2),
).sort("customer_id")                         # group_by order varies run to run; fix it
print(f"buyers: {rfm.height:,}")
print(rfm.describe().select("statistic", pl.col("recency_days", "frequency", "monetary").round(1)))

# Score each dimension 1-5 by quintile. Low recency is good, so its scale is reversed.
def score(col: str, reverse: bool = False) -> pl.Expr:
    q = pl.col(col).rank("average") / pl.len()      # 0..1; tied values share a rank
    s = (q * 5).ceil().cast(pl.Int8).clip(1, 5)
    return (6 - s if reverse else s).alias(col[0].upper())

rfm = rfm.with_columns(score("recency_days", reverse=True), score("frequency"), score("monetary"))

segment = (
    pl.when((pl.col("R") >= 4) & (pl.col("F") >= 4)).then(pl.lit("champions"))
    .when((pl.col("R") >= 3) & (pl.col("F") >= 3)).then(pl.lit("loyal"))
    .when((pl.col("R") >= 4) & (pl.col("F") <= 2)).then(pl.lit("new"))
    .when((pl.col("R") <= 2) & (pl.col("F") >= 3)).then(pl.lit("at_risk"))
    .otherwise(pl.lit("hibernating"))
)
rfm = rfm.with_columns(segment=segment)

summary = (
    rfm.group_by("segment")
    .agg(
        buyers=pl.len(),
        avg_recency=pl.col("recency_days").mean().round(0),
        avg_orders=pl.col("frequency").mean().round(1),
        revenue=pl.col("monetary").sum().round(0),
    )
    .with_columns(
        pct_buyers=(pl.col("buyers") / pl.col("buyers").sum() * 100).round(1),
        pct_revenue=(pl.col("revenue") / pl.col("revenue").sum() * 100).round(1),
    )
    .sort("revenue", descending=True)
)
print(summary)

print("Segment mix by acquisition channel (% of that channel's buyers)")
print(
    rfm.join(customers.select("customer_id", "channel"), on="customer_id")
    .group_by("channel", "segment").len()
    .with_columns(pct=(pl.col("len") / pl.col("len").sum().over("channel") * 100).round(1))
    .pivot(on="segment", index="channel", values="pct")
    .select("channel", "champions", "loyal", "new", "at_risk", "hibernating")
    .sort("channel")
)
rfm.write_parquet("data/rfm.parquet")
```

Points worth slowing down for:

- **The analysis date** is the last order in the data, not today's date. If you used today, every
  customer would look long gone. Always measure recency from the end of your data.
- **`.sort("customer_id")` after `group_by`.** Polars does not promise any group order, and it
  can change from run to run because groups are built in parallel. Sorting makes the output, and
  anything computed from row order, the same every time.
- **`score` returns an expression.** It is a plain Python function that builds a Polars
  expression, so the same quintile logic applies to all three columns. This is the reusable logic
  that the last module promised.
- **Ties.** `rank("average")` gives tied values the same rank, the average of the positions they
  occupy. With `rank("ordinal")`, the 3,528 customers with exactly one order would be split
  across scores 1 and 2 by whatever order the rows happened to be in, and the segment counts
  would change between runs. With average ranks, every one-order customer scores F = 1, every
  two-order customer F = 2, and so on.
- **Segments** come from one `pl.when` chain, checked top to bottom. The first condition that
  matches wins, so the order of the conditions matters.

```bash title="terminal"
uv run rfm.py
```

```text title="output"
analysis date: 2026-06-29
buyers: 11,909
shape: (9, 4)
┌────────────┬──────────────┬───────────┬──────────┐
│ statistic  ┆ recency_days ┆ frequency ┆ monetary │
│ ---        ┆ ---          ┆ ---       ┆ ---      │
│ str        ┆ f64          ┆ f64       ┆ f64      │
╞════════════╪══════════════╪═══════════╪══════════╡
│ count      ┆ 11909        ┆ 11909     ┆ 11909    │
│ null_count ┆ 0            ┆ 0         ┆ 0        │
│ mean       ┆ 224.2        ┆ 3.5       ┆ 1095     │
│ std        ┆ 153.4        ┆ 3.1       ┆ 1091.5   │
│ min        ┆ 0            ┆ 1         ┆ 4.5      │
│ 25%        ┆ 83           ┆ 1         ┆ 326.5    │
│ 50%        ┆ 208          ┆ 2         ┆ 749.4    │
│ 75%        ┆ 351          ┆ 5         ┆ 1493.5   │
│ max        ┆ 544          ┆ 27        ┆ 10969    │
└────────────┴──────────────┴───────────┴──────────┘
shape: (5, 7)
┌─────────────┬────────┬─────────────┬────────────┬─────────┬────────────┬─────────────┐
│ segment     ┆ buyers ┆ avg_recency ┆ avg_orders ┆ revenue ┆ pct_buyers ┆ pct_revenue │
│ ---         ┆ ---    ┆ ---         ┆ ---        ┆ ---     ┆ ---        ┆ ---         │
│ str         ┆ u32    ┆ f64         ┆ f64        ┆ f64     ┆ f64        ┆ f64         │
╞═════════════╪════════╪═════════════╪════════════╪═════════╪════════════╪═════════════╡
│ champions   ┆ 2150   ┆ 60          ┆ 7.4        ┆ 4938115 ┆ 18.1       ┆ 37.9        │
│ loyal       ┆ 1961   ┆ 161         ┆ 4.7        ┆ 2804184 ┆ 16.5       ┆ 21.5        │
│ at_risk     ┆ 1816   ┆ 364         ┆ 4.6        ┆ 2646496 ┆ 15.2       ┆ 20.3        │
│ hibernating ┆ 4047   ┆ 349         ┆ 1.4        ┆ 1739553 ┆ 34         ┆ 13.3        │
│ new         ┆ 1935   ┆ 79          ┆ 1.5        ┆ 911794  ┆ 16.2       ┆ 7           │
└─────────────┴────────┴─────────────┴────────────┴─────────┴────────────┴─────────────┘
Segment mix by acquisition channel (% of that channel's buyers)
shape: (4, 6)
┌─────────────┬───────────┬───────┬──────┬─────────┬─────────────┐
│ channel     ┆ champions ┆ loyal ┆ new  ┆ at_risk ┆ hibernating │
│ ---         ┆ ---       ┆ ---   ┆ ---  ┆ ---     ┆ ---         │
│ str         ┆ f64       ┆ f64   ┆ f64  ┆ f64     ┆ f64         │
╞═════════════╪═══════════╪═══════╪══════╪═════════╪═════════════╡
│ organic     ┆ 22.7      ┆ 18.7  ┆ 14.3 ┆ 17.1    ┆ 27.3        │
│ paid_search ┆ 10.9      ┆ 14.8  ┆ 17.9 ┆ 15.1    ┆ 41.3        │
│ referral    ┆ 40.1      ┆ 17.8  ┆ 12.4 ┆ 13.5    ┆ 16.2        │
│ social      ┆ 6.7       ┆ 13.4  ┆ 20.1 ┆ 12.6    ┆ 47.2        │
└─────────────┴───────────┴───────┴──────┴─────────┴─────────────┘
```

## Reading the segments

The summary statistics already show a skewed shop. The median buyer has two orders and has
spent 749, but the top buyer has 27 orders and has spent nearly 11,000. Then the segments:

- **Champions** (recent and frequent): 18.1% of buyers, **37.9% of revenue**, 7.4 orders each.
  Keep them happy. Early access and thank-you offers fit them better than discounts.
- **Loyal:** 16.5% of buyers and 21.5% of revenue. They are steady and worth moving up.
- **At risk:** 15.2% of buyers who used to order often, 4.6 orders on average, but have not
  ordered for about a year. They bring in 20.3% of revenue so far. This is the group where a
  win-back email is most clearly worth sending.
- **Hibernating:** the largest group, 34.0%, with one or two orders each and almost a year since the last one.
  It is cheap to contact them, but do not expect much.
- **New:** recent first-time buyers, 16.2%. Their second order decides whether they stay, so
  the month-1 retention you measured in module 3 applies directly to them.

The channel mix ties the course together. Among referral customers, 40.1% are champions, and
among social customers 47.2% are hibernating. Referral customers are not slightly better: they
are a different kind of customer.

## Limits of RFM

RFM ranks customers against each other, so the scores move whenever the customer base changes.
It ignores what people buy and their margins, and it looks only backwards. For a forward-looking
view, the next step is to predict each customer's chance of ordering again, using these same
three numbers as model features. That is a natural project once you have taken the machine
learning course on Agentic Academy.
