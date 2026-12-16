---
title: "Exploring the data with pandas"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Check shape, types, missing values and the target rate before any modelling"
  - "Use groupby, cut and crosstab to find which columns move the churn rate"
  - "Spot non-linear patterns and interactions that a simple linear model will miss"
resources:
  - title: "10 minutes to pandas"
    url: "https://pandas.pydata.org/docs/user_guide/10min.html"
    type: documentation
    source: "pandas"
    note: "A fast tour of selection, groupby and plotting."
  - title: "Group by: split-apply-combine"
    url: "https://pandas.pydata.org/docs/user_guide/groupby.html"
    type: documentation
    source: "pandas"
    note: "Everything groupby can do, with examples."
exercises:
  - title: "Find the payment method effect"
    prompt: |
      Add a section to `explore.py` that prints the churn rate and the number of
      customers for each `payment_method`. Which method stands out? Then check whether
      the effect is still there inside month-to-month contracts only.
    hint: "Use `.agg(['mean', 'size'])` after the groupby, and filter with `df[df.contract == 'month-to-month']`."
    solution: |
      ```python
      print(df.groupby("payment_method").churned.agg(["mean", "size"]).round(3))
      m2m = df[df.contract == "month-to-month"]
      print(m2m.groupby("payment_method").churned.mean().round(3))
      ```
      Customers paying by e-check churn noticeably more than the others, and the gap
      remains inside month-to-month contracts. That suggests the effect is not just
      a side effect of e-check payers having shorter contracts.
quiz:
  - question: "Customers with 0 to 6 months of tenure churn at 65.5% and those with 49 to 72 months at 19.7%. What does this suggest for modelling?"
    options:
      - "Tenure is useless"
      - "Tenure matters, and the drop is steepest in the first months, so a straight-line effect may not fit well"
      - "Only new customers should be in the data"
    answer: 1
    explanation: "The rate falls fast at first and then slowly. A linear model gives tenure one slope, so it may underfit the first months. You will add a feature for that in module 5."
  - question: "Fiber customers with 3 or more support calls churn at 62.9%, while DSL customers with 3 or more calls churn at 38%. What is this called?"
    options:
      - "An interaction: the effect of one column depends on the value of another"
      - "Missing data"
      - "Class imbalance"
    answer: 0
    explanation: "Many support calls matter much more for fiber customers. Trees find interactions on their own; linear models need them added as features."
---

Before you train anything on all the columns, spend half an hour looking at the data.
Exploration tells you what needs cleaning, which columns are likely to matter, and where
a simple model will struggle. It also protects you from embarrassing mistakes, such as
a target column that is 99% one value or an identifier that leaks the answer.

## The first five checks

Run these on any new data set, in this order.

1. **Shape**: how many rows and columns. With 5,000 rows you can use cross-validation
   freely; with 500 you would need to be careful about variance.
2. **Types**: numbers, text and dates need different treatment. In pandas 3, text
   columns show the `str` type; older versions show `object`.
3. **Missing values**: which columns have gaps and how many. A column that is 60%
   empty needs a different plan from one that is 3% empty.
4. **The target rate**: for classification, what share of rows are positive. This sets
   the baseline and tells you whether accuracy will be misleading.
5. **Value ranges**: minimums and maximums that make no sense (negative ages, charges of
   zero) point to data errors.

## Write explore.py

```python title="explore.py"
"""Milestone 2a: a first look at the customers before any modelling."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/customers.csv")
print(df.shape)
print(df.dtypes.value_counts().to_string())
print("\nMissing values:")
print(df.isna().sum()[lambda s: s > 0].to_string())
print(f"\nChurn rate: {df.churned.mean():.1%}")

print("\nChurn rate by contract:")
print(df.groupby("contract").churned.mean().round(3).to_string())

tenure_band = pd.cut(df.tenure_months, [0, 6, 12, 24, 48, 72])
print("\nChurn rate by tenure band:")
print(df.groupby(tenure_band, observed=True).churned.mean().round(3).to_string())

print("\nChurn rate by internet and 3+ support calls:")
print(pd.crosstab(df.internet, df.support_calls >= 3, values=df.churned,
                  aggfunc="mean").round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
df.groupby("tenure_months").churned.mean().rolling(6, center=True).mean().plot(
    ax=axes[0], title="Churn rate by tenure (6-month rolling)")
df.boxplot(column="monthly_charges", by="churned", ax=axes[1])
axes[1].set_title("Monthly charges by churn")
fig.suptitle("")
fig.tight_layout()
fig.savefig("eda.png", dpi=120)
print("\nSaved eda.png")
```

```text title="output (abridged)"
(5000, 11)
Missing values:
monthly_charges     146
days_since_login    275

Churn rate: 31.7%

Churn rate by contract:
month-to-month    0.439
one-year          0.206
two-year          0.109

Churn rate by tenure band:
(0, 6]      0.655
(6, 12]     0.439
(12, 24]    0.389
(24, 48]    0.286
(48, 72]    0.197

Churn rate by internet and 3+ support calls:
support_calls  False  True
dsl            0.267  0.380
fiber          0.332  0.629
none           0.201  0.175
```

## What the numbers say

**Missing values are small but real.** About 3% of monthly charges and 6% of last-login
days are blank. Dropping those rows would throw away nearly 9% of customers, and in
production you would still have to score customers with gaps. The better plan is to
fill them in a way the model can learn from, which is what the next lesson does.

**Contract type is the strongest single signal.** Month-to-month customers churn four
times as often as two-year customers. That is not surprising, since leaving is easy
when nothing ties you in, but it means the model from the previous lesson, which did not
see contract type, was missing the most useful column.

**Tenure is not a straight line.** The churn rate falls from 65.5% in the first six
months to 43.9% in the next six, then much more slowly. A logistic regression gives
tenure a single slope, so it will underestimate churn for brand-new customers and
overestimate it a little in the middle. Keep this in mind for feature engineering in
module 5.

**There is an interaction.** Many support calls are a warning sign for DSL customers and
a much stronger one for fiber customers, while for customers without internet they mean
nothing. When the effect of one column depends on another, you have an interaction.
Tree-based models discover interactions by themselves. Linear models only see them if
you build a feature for them.

## Correlation is not a plan

Grouped rates show association, not cause. E-check payers churn more, but switching a
customer's payment method will not necessarily keep them. For prediction this does not
matter: the model only needs signals that are available at prediction time and that
hold in the future. For decisions it matters a great deal, and module 6 returns to it
when you explain the model to the marketing team.

## Plot to see shape

Tables are good for exact numbers; plots are good for shape. `explore.py` saves
`eda.png` with two panels: the churn rate by tenure, smoothed over six months, and
monthly charges for churners and stayers. The first makes the early drop obvious. The
second shows that churners pay a little more on average, with a lot of overlap, which
tells you monthly charges will help only a little on their own.

## A short checklist to keep

Write down what you found, in three lines, before moving on. For ChurnGuard: fill two
columns with gaps, encode three text columns, expect contract type and tenure to
dominate, and expect a linear model to miss the early-tenure drop and the fiber
interaction. That note becomes your hypothesis list. Every later module either confirms
or rejects one of these lines with a measured number.
