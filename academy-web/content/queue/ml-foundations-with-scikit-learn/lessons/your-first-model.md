---
title: "Your first model and the baseline it has to beat"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Set up a Python project with uv, scikit-learn and pandas"
  - "Generate the ChurnGuard data set and train a logistic regression in under 30 lines"
  - "Compare every model with a dummy baseline before believing its score"
resources:
  - title: "Installing uv"
    url: "https://docs.astral.sh/uv/getting-started/installation/"
    type: documentation
    source: "Astral"
    note: "Install options for macOS, Linux and Windows."
  - title: "DummyClassifier"
    url: "https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html"
    type: documentation
    source: "scikit-learn"
    note: "The strategies a baseline can use: most_frequent, stratified, prior and more."
exercises:
  - title: "Try another baseline"
    prompt: |
      Add a second dummy model to `baseline.py` with `strategy="stratified"`, which
      guesses churn at random at the same rate as the training data. Print its accuracy
      next to the others. Run it three times with different `random_state` values.
      Which baseline is harder to beat, and why?
    hint: "Work out the expected accuracy of random guessing when 32% of customers churn."
    solution: |
      ```python
      for seed in [0, 1, 2]:
          rnd = DummyClassifier(strategy="stratified", random_state=seed).fit(X_train, y_train)
          print(f"Random guess (seed {seed}): {rnd.score(X_test, y_test):.3f}")
      ```
      Random guessing scores about 0.32 × 0.32 + 0.68 × 0.68 ≈ 0.56, well below the
      0.68 of always saying "stays". Always predicting the majority class is the harder
      baseline for accuracy, which is exactly why accuracy flatters models on
      imbalanced data.
quiz:
  - question: "Your model scores 0.716 accuracy and always predicting 'stays' scores 0.683. What is the honest summary?"
    options:
      - "The model is 71.6% good"
      - "The model is only slightly better than doing nothing, so accuracy alone says little"
      - "The model is broken"
    answer: 1
    explanation: "Accuracy has to be read against the baseline. Three points above 'predict the majority class' is a start, not a result. Module 3 introduces metrics that show the difference better."
  - question: "Why does train_test_split get stratify=y?"
    options:
      - "It makes training faster"
      - "It keeps the churn rate the same in the training and test sets"
      - "It removes missing values"
    answer: 1
    explanation: "Stratifying keeps class proportions equal in both parts, so the test score is not distorted by an unlucky split with too few or too many churners."
---

In this lesson you set up the project you will grow for the rest of the course,
generate the customer data, and train your first model. It will not be a good model
yet. The point is to have something that runs end to end, and a baseline number that
every later improvement must beat.

## Set up the project

The course uses [uv](https://docs.astral.sh/uv/) to manage Python and packages because
it creates the virtual environment and lock file for you. If you prefer pip and venv,
the same package names work. The code was tested with Python 3.13, scikit-learn 1.10,
pandas 3.1, numpy 2.5 and scipy 1.18; scikit-learn 1.5 or newer is enough for
everything except one renamed argument, which the course handles for you.

```bash title="terminal"
uv init churnguard
cd churnguard
uv add scikit-learn pandas numpy scipy matplotlib joblib
```

## Generate the data

Real churn data is private, so you will make a realistic synthetic set. Read the script
before you run it: the `logit` expression is the true rule the model will try to
recover, plus noise it can never see. Knowing the answer lets you check later whether
your model found the right effects.

```python title="make_data.py"
"""Create data/customers.csv: 5,000 synthetic customers of a subscription service."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 5000

contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.20])
internet = rng.choice(["fiber", "dsl", "none"], n, p=[0.45, 0.40, 0.15])
payment = rng.choice(["card", "bank-transfer", "e-check", "mailed-check"], n, p=[0.35, 0.25, 0.25, 0.15])
tenure = rng.integers(1, 73, n)
senior = rng.random(n) < 0.16
products = rng.integers(1, 5, n)
base = np.select([internet == "fiber", internet == "dsl"], [70.0, 50.0], 20.0)
monthly = np.round(base + 8 * products + rng.normal(0, 6, n), 2)
support_calls = rng.poisson(np.where(internet == "fiber", 1.6, 0.9))
last_login = np.round(rng.exponential(np.where(contract == "month-to-month", 14, 7)))

# Churn depends on these columns plus noise the model can never see.
logit = (
    -2.0
    + 1.3 * (contract == "month-to-month")
    - 1.0 * (contract == "two-year")
    - 0.03 * tenure
    + 1.1 * (tenure <= 6)
    + 0.018 * (monthly - 60)
    + 0.3 * support_calls
    + 1.2 * ((internet == "fiber") & (support_calls >= 3))
    + 0.6 * (payment == "e-check")
    + 0.35 * senior
    + 0.03 * last_login
    + rng.normal(0, 0.8, n)
)
churned = rng.random(n) < 1 / (1 + np.exp(-logit))

df = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(n)],
    "tenure_months": tenure,
    "contract": contract,
    "internet": internet,
    "payment_method": payment,
    "monthly_charges": monthly,
    "num_products": products,
    "support_calls": support_calls,
    "days_since_login": last_login,
    "senior": senior.astype(int),
    "churned": churned.astype(int),
})
# Real data has gaps: blank out some values at random.
for col, frac in [("monthly_charges", 0.03), ("days_since_login", 0.06)]:
    df.loc[rng.random(n) < frac, col] = np.nan

Path("data").mkdir(exist_ok=True)
df.to_csv("data/customers.csv", index=False)
print(f"Wrote data/customers.csv: {len(df)} rows, churn rate {df.churned.mean():.1%}")
```

```bash title="terminal"
uv run make_data.py
# Wrote data/customers.csv: 5000 rows, churn rate 31.7%
```

Open `data/customers.csv` and look at a few rows. Each row is one customer. `churned`
is the target (1 means they cancelled). `customer_id` is an identifier, not a feature:
it carries no information about behaviour, and a model that used it would be learning
noise.

## Train a first model

Start with four numeric columns so that nothing needs converting yet, split the data
into a training set and a test set, and fit a logistic regression. Logistic regression
is a linear model for classification: it adds up the features with a weight each and
squashes the total into a probability between 0 and 1. It is fast, hard to break and
easy to read, which makes it the right first model for almost any tabular problem.

```python title="baseline.py"
"""Milestone 1: a first churn model and the baseline it has to beat."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/customers.csv")
numeric = ["tenure_months", "num_products", "support_calls", "senior"]
X = df[numeric]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)

print(f"Churn rate in test set: {y_test.mean():.1%}")
print(f"Always 'stays' baseline accuracy: {dummy.score(X_test, y_test):.3f}")
print(f"Logistic regression accuracy:     {model.score(X_test, y_test):.3f}")
for name, coef in zip(numeric, model.coef_[0]):
    print(f"  {name:>15}: {coef:+.3f}")
```

```text title="output"
Churn rate in test set: 31.7%
Always 'stays' baseline accuracy: 0.683
Logistic regression accuracy:     0.716
    tenure_months: -0.030
     num_products: +0.072
    support_calls: +0.406
           senior: +0.423
```

## Read the result like a data scientist

**Always compare with a baseline.** `DummyClassifier(strategy="most_frequent")` ignores
the features and predicts "stays" for everyone. Because 68% of customers stay, it is
right 68% of the time. Our model gets 71.6%, so the four features add only about three
points. A beginner might report "72% accurate" and stop. You now know that most of that
number comes for free.

**Hold data back.** `train_test_split` keeps 20% of customers out of training. The model
never sees them during `fit`, so the test score estimates how it will do on new
customers. `stratify=y` makes both parts have the same churn rate, and `random_state=42`
makes the split repeatable, so your numbers match the ones here.

**Look at the coefficients.** Each weight says how the log-odds of churn change when the
feature goes up by one. More support calls and being a senior raise churn; longer
tenure lowers it. The signs match the true rule in `make_data.py`, which is reassuring.
The sizes are not directly comparable yet, because tenure runs from 1 to 72 while
`senior` is 0 or 1. You will fix that with scaling in module 2.

**Notice what is missing.** Contract type, internet service and payment method are
text, and monthly charges and last login have missing values, so we left them out. The
true rule says contract type matters a lot. A model can only use what you give it,
which is why the next module is about preparing all of the data properly.

## Why start this small

It is tempting to load every column, try ten models and keep the best number. Starting
small gives you three things that the big-bang approach does not. You know the whole
path from raw file to prediction works. You have a baseline to measure every change
against. And you have a feeling for the data before complexity hides it. Keep
`baseline.py`; at the end of the course you will compare your final model with it.
