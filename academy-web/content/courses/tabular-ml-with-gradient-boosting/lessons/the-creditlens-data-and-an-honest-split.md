---
title: "The CreditLens data and an honest split"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Generate the CreditLens loan data and describe every column, including the one that leaks"
  - "Split loans by application date into train, validation and test windows"
  - "Measure a base-rate and a logistic-regression baseline with AUC, PR-AUC, log loss and Brier"
resources:
  - title: "Cross-validation: evaluating estimator performance"
    url: "https://scikit-learn.org/stable/modules/cross_validation.html"
    type: documentation
    source: "scikit-learn"
    note: "The section on time series explains why shuffled splits inflate scores on time-ordered data."
videos:
  - youtubeId: "dWhdWxgt5SU"
    title: "Yuriy Guts. TARGET LEAKAGE IN MACHINE LEARNING"
    channel: "AI Ukraine Conference"
    note: "A tour of the ways future information sneaks into training data."
exercises:
  - title: "Screen for leaks"
    prompt: |
      Leaks are often found by a simple screen: score every numeric column on its own and flag any
      that ranks defaults almost perfectly. Compute the single-column AUC of each numeric column and
      of recovery_amount on the training window, taking max(AUC, 1 - AUC) so that columns that
      predict by being low also count. Which column stands out?
    hint: "roc_auc_score(y, column) works with any numeric score; fill missing values with the median first."
    solution: |
      ```python title="leak_screen.py"
      from sklearn.metrics import roc_auc_score
      from data import LEAKY, NUMERIC, load, split_by_time

      train, _, _ = split_by_time(load())
      for col in NUMERIC + LEAKY:
          x = train[col].fillna(train[col].median())
          auc = roc_auc_score(train["default"], x)
          auc = max(auc, 1 - auc)                      # a column can also predict by being low
          print(f"{col:<20} {auc:.3f}{'   <-- suspicious' if auc > 0.9 else ''}")
      ```

      ```text title="output"
      age                  0.591
      income               0.523
      employment_years     0.550
      loan_amount          0.565
      term_months          0.522
      interest_rate        0.758
      credit_score         0.764
      credit_utilisation   0.664
      debt_to_income       0.545
      open_accounts        0.504
      delinquencies_2y     0.611
      inquiries_6m         0.526
      recovery_amount      0.932   <-- suspicious
      ```

      No honest single column comes near 0.93. The best real ones, credit score and interest rate,
      sit around 0.76. A screen like this does not prove a leak, but any column far above the rest
      deserves the question "when is this value recorded?"
quiz:
  - question: "Why does CreditLens split by application date instead of at random?"
    options:
      - "A model is used on loans made after it was trained, so it should be judged the same way"
      - "Random splits are slower"
      - "Random splits cannot be stratified"
    answer: 0
    explanation: "An out-of-time split mimics deployment: train on the past, score the future. It also exposes drift, such as the rise in defaults in the last half year."
  - question: "recovery_amount gives logistic regression an AUC of 0.97. Why must it be removed?"
    options:
      - "It is only known after a loan defaults, so it will not exist when a new application is scored"
      - "It has too many zeros"
      - "It is correlated with loan_amount"
    answer: 0
    explanation: "A feature recorded after the outcome encodes the outcome. The score looks superb in testing and collapses in production, where the column is empty for every applicant."
  - question: "Which metric tells you most directly whether the predicted probabilities are right on average?"
    options:
      - "AUC"
      - "Log loss and the Brier score"
      - "Accuracy at a 0.5 threshold"
    answer: 1
    explanation: "AUC only measures ranking and ignores the scale of the probabilities. Log loss and Brier punish probabilities that are too high or too low."
---

Before any boosting, you need data, a split you can trust and a bar to beat. This lesson builds all
three. The split matters most: almost every impressive tabular result that fails in production
failed here, through a shuffled split or a feature from the future.

## Set up the project

Make one folder for the whole course and keep every file in it. Every later script imports from
the files you write today.

```bash title="terminal"
mkdir creditlens && cd creditlens
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```text title="requirements.txt"
numpy==2.5.5
pandas==3.1.2
scikit-learn==1.10.0
xgboost==3.5.0
lightgbm==4.7.0
catboost==1.2.10
shap==0.54.1
optuna==5.1.0
joblib==1.6.0
```

The versions are the ones every output in this course was produced with, on Python 3.13. LightGBM
4.7 and scikit-learn 1.10 both changed APIs this course uses, and the lessons point out where.
Tree libraries can give slightly different results with a different number of CPU threads, so your
last digit may differ; the conclusions will not.

## Generate the loans

`make_data.py` writes three years of funded personal loans and a batch of new applications for the
final module. It is long because realistic data is: incomes depend on age, interest rates depend on
credit score, and the true risk mixes smooth effects, steps and interactions.

```python title="make_data.py"
"""Generate the CreditLens data: three years of funded personal loans and a batch of new applications."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
DATA = Path("data")
REGIONS = ["north", "south", "east", "west", "central"]
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "car",
            "medical", "small_business", "other"]
PURPOSE_RISK = dict(zip(PURPOSES, [0.0, -0.15, -0.25, -0.2, 0.25, 0.55, 0.1]))


def make_branches(rng, n=400):
    """400 branches of very different sizes, each in one region and with its own hidden risk."""
    size = 1.0 / np.arange(1, n + 1) ** 0.9
    return pd.DataFrame({
        "branch_id": [f"B{i:03d}" for i in range(n)],
        "region": rng.choice(REGIONS, n, p=[0.22, 0.18, 0.2, 0.25, 0.15]),
        "weight": size / size.sum(),
        "risk": rng.normal(0, 0.35, n),
    })


def make_loans(rng, branches, n, start, days):
    """n applications spread over `days` days from `start`, and the true log-odds of default."""
    day = np.sort(rng.integers(0, days, n))
    date = pd.Timestamp(start) + pd.to_timedelta(day, unit="D")
    b = branches.iloc[rng.choice(len(branches), n, p=branches["weight"])].reset_index(drop=True)

    age = np.clip(rng.normal(41, 12, n), 21, 75).round().astype(int)
    employment = np.clip(rng.exponential(6, n), 0, age - 18).round(1)
    employment[rng.random(n) < 0.06] = np.nan                 # not reported
    income = np.exp(rng.normal(np.log(52_000) + 0.012 * (age - 40) - 0.0003 * (age - 45) ** 2, 0.5, n))
    income = (income / 100).round() * 100
    p_own = np.clip(0.05 + 0.012 * (age - 21), 0.05, 0.6)
    home = np.where(rng.random(n) < p_own, "own", np.where(rng.random(n) < 0.55, "mortgage", "rent"))
    purpose = rng.choice(PURPOSES, n, p=[0.42, 0.18, 0.1, 0.1, 0.05, 0.05, 0.1])
    score = np.clip(rng.normal(688 + 0.8 * (age - 41), 55, n), 520, 850).round().astype(int)
    utilisation = np.clip(rng.beta(2, 3, n) + (700 - score) / 600, 0, 1).round(3)
    open_acc = rng.poisson(9, n)
    delinq = rng.poisson(np.where(score < 640, 0.6, 0.15))
    inquiries = rng.poisson(1.0, n)
    amount = np.clip(income * np.exp(rng.normal(np.log(0.22), 0.5, n)), 1_000, 40_000)
    amount = (amount / 100).round() * 100
    term = np.where(rng.random(n) < 0.7, 36, 60)
    dti = np.clip(rng.gamma(4, 4.5, n) + 30 * amount / income / term * 12, 0, 60).round(1)
    rate = np.clip(6 + (760 - score) / 12 + 1.5 * (term == 60) + rng.normal(0, 1.2, n), 5, 30).round(2)

    lti = amount / income
    logit = (-3.6
             + 0.6 * (680 - score) / 50 + 0.7 * np.maximum(640 - score, 0) / 50   # steeper below 640
             + 1.4 * (utilisation > 0.8)                                          # maxed-out cards
             + 2.2 * np.log1p(4 * lti) - 1.5                                      # loan size vs income
             + 0.4 * np.minimum(delinq, 3) + 0.15 * inquiries
             + 0.35 * (term == 60)
             + pd.Series(purpose).map(PURPOSE_RISK).to_numpy()
             + 0.6 * ((purpose == "small_business") & ~(employment >= 3))         # new businesses
             + 0.0016 * (age - 45) ** 2 - 0.25
             + 0.06 * np.maximum(dti - 25, 0) * (home == "rent")                  # stretched renters
             + np.where(np.isnan(employment), 0.45, np.where(employment < 1, 0.35, 0.0))
             + b["risk"].to_numpy())
    loans = pd.DataFrame({
        "application_id": np.arange(n),
        "application_date": date.strftime("%Y-%m-%d"),
        "branch_id": b["branch_id"], "region": b["region"],
        "age": age, "income": income, "employment_years": employment,
        "home_ownership": home, "purpose": purpose,
        "loan_amount": amount, "term_months": term, "interest_rate": rate,
        "credit_score": score, "credit_utilisation": utilisation, "debt_to_income": dti,
        "open_accounts": open_acc, "delinquencies_2y": delinq, "inquiries_6m": inquiries,
    })
    return loans, logit, day / days


def main():
    rng = np.random.default_rng(SEED)
    DATA.mkdir(exist_ok=True)
    branches = make_branches(rng)

    loans, logit, t = make_loans(rng, branches, 40_000, "2022-01-01", 3 * 365)
    logit = logit + 0.3 * (t > 5 / 6)                     # credit conditions worsen in the last half year
    default = rng.random(len(loans)) < 1 / (1 + np.exp(-logit))
    loans["default"] = default.astype(int)
    # Money collected after a default: known only after the outcome, so it must never be a feature
    recovered = loans["loan_amount"] * rng.beta(2, 5, len(loans)) * (rng.random(len(loans)) < 0.85)
    loans["recovery_amount"] = np.where(default, recovered, 0.0).round(2)
    loans.to_csv(DATA / "loans.csv", index=False)

    new, _, _ = make_loans(rng, branches, 2_000, "2025-01-01", 31)
    new["application_id"] += 1_000_000
    new.to_csv(DATA / "new_applications.csv", index=False)

    print(f"loans {len(loans):,}  from {loans.application_date.min()} to {loans.application_date.max()}")
    print(f"default rate {loans['default'].mean():.1%}  branches {loans.branch_id.nunique()}  "
          f"branches with under 30 loans {(loans.branch_id.value_counts() < 30).sum()}")
    print(f"new applications to score {len(new):,}")


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python make_data.py
```

```text title="output"
loans 40,000  from 2022-01-01 to 2024-12-30
default rate 7.6%  branches 400  branches with under 30 loans 129
new applications to score 2,000
```

Because you can read the generator, you know the truth behind the data, which real projects never
give you. Remember four facts, because later lessons check whether the models found them:

- risk **jumps** when credit utilisation passes 0.8, a step no straight line can draw;
- risk rises **steeply** below a credit score of 640;
- renters with a debt-to-income ratio above 25 carry **extra** risk, an interaction;
- each of the 400 branches has its own hidden risk, and a third of them have fewer than 30 loans.

## The columns

| Column | Meaning |
|---|---|
| `application_date` | day the loan was applied for; used to split, never as a feature |
| `branch_id`, `region` | where the loan was made: 400 branches in five regions |
| `age`, `income`, `employment_years` | applicant; employment is missing for about 6% |
| `home_ownership`, `purpose` | categorical: rent, mortgage or own; seven loan purposes |
| `loan_amount`, `term_months`, `interest_rate` | the loan; the rate was set from the credit score |
| `credit_score`, `credit_utilisation`, `debt_to_income` | bureau data at application time |
| `open_accounts`, `delinquencies_2y`, `inquiries_6m` | counts from the credit file |
| `default` | the target: 1 if the loan defaulted |
| `recovery_amount` | money collected **after** a default: a leak |

`interest_rate` deserves a note. It is a legitimate feature, known when the loan is offered, but it
is itself the output of an earlier risk model, the lender's pricing grid. Models will lean on it,
and in the SHAP lesson you will see it share credit with the credit score it was derived from.

## Load and split by time

`data.py` holds everything about the data in one place: the feature lists, the leak, the split
dates and two helpers. Every later file imports from it.

```python title="data.py"
"""Load the CreditLens loans, fix the column types and split them by application date."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
TARGET = "default"
NUMERIC = ["age", "income", "employment_years", "loan_amount", "term_months", "interest_rate",
           "credit_score", "credit_utilisation", "debt_to_income", "open_accounts",
           "delinquencies_2y", "inquiries_6m"]
CATEGORICAL = ["home_ownership", "purpose", "region", "branch_id"]
FEATURES = NUMERIC + CATEGORICAL
LEAKY = ["recovery_amount"]          # recorded after the outcome: never a feature
VALID_START = "2024-01-01"           # train: 2022-2023, valid: Jan-Jun 2024
TEST_START = "2024-07-01"            # test: Jul-Dec 2024, scored once at the end


def load(path=DATA / "loans.csv"):
    df = pd.read_csv(path, parse_dates=["application_date"])
    for col in CATEGORICAL:
        df[col] = df[col].astype("category")   # one set of categories shared by every split
    return df


def split_by_time(df):
    """Out-of-time split: the model is always judged on loans made after the ones it learned from."""
    date = df["application_date"]
    train = df[date < VALID_START]
    valid = df[(date >= VALID_START) & (date < TEST_START)]
    test = df[date >= TEST_START]
    return train, valid, test


def xy(df, features=FEATURES):
    return df[features], df[TARGET].to_numpy()


def to_matrix(df):
    """A plain float matrix for scikit-learn trees: numbers as they are, categories as integer codes."""
    cols = [df[c].to_numpy(dtype=float) for c in NUMERIC]
    cols += [df[c].cat.codes.to_numpy(dtype=float) for c in CATEGORICAL]
    return np.column_stack(cols)


if __name__ == "__main__":
    df = load()
    for name, part in zip(["train", "valid", "test"], split_by_time(df)):
        print(f"{name:<6} {len(part):>6,} loans  {part.application_date.min():%Y-%m-%d} to "
              f"{part.application_date.max():%Y-%m-%d}  default rate {part[TARGET].mean():.1%}")
```

The categorical columns become pandas `category` dtype once, on the whole file, so train,
validation and test share the same category codes. LightGBM, XGBoost and CatBoost all read that
dtype natively. `to_matrix` is for module 2, where scikit-learn trees need a plain float matrix.

```bash title="terminal"
python data.py
```

```text title="output"
train  26,532 loans  2022-01-01 to 2023-12-31  default rate 7.3%
valid   6,721 loans  2024-01-01 to 2024-06-30  default rate 7.2%
test    6,747 loans  2024-07-01 to 2024-12-30  default rate 8.9%
```

The split is **out of time**. A model approved in early 2025 will score applications from 2025, so
it should be judged on loans made after everything it learned from. The training window covers
2022 and 2023. The validation window, January to June 2024, is for every choice you make: early
stopping, encodings, tuning and calibration. The test window, July to December 2024, is scored
**once**, in the last lesson.

Look at the default rates. Something changed in the second half of 2024: the rate rose from about
7.2% to 8.9%. A random split would mix those loans into training and hide the change. The time
split shows it, and the final model card will have to deal with it.

## Four numbers for every model

`metrics.py` computes the four metrics from the first lesson. Every model in the course reports the
same line, so results stay comparable.

```python title="metrics.py"
"""The four numbers every CreditLens model is judged on."""
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def evaluate(y, p):
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p)}


def report(name, y, p):
    m = evaluate(y, p)
    print(f"{name:<22} AUC {m['auc']:.4f}  PR-AUC {m['pr_auc']:.4f}  "
          f"log loss {m['log_loss']:.4f}  Brier {m['brier']:.4f}")
    return m
```

With 7% defaults, accuracy is useless: predicting "no default" for everyone is 93% accurate. AUC
asks whether a random defaulter scores above a random good loan. PR-AUC, the average precision,
focuses on how cleanly the top of the ranking finds defaulters; a random model scores the base
rate, about 0.07. Log loss and Brier judge the probabilities themselves.

## Baselines, and a model that cheats

`baseline.py` sets the bar. The base-rate model predicts the training default rate for everyone. The
logistic regression is a proper pipeline: median imputation with missing-value flags, scaling, and
one-hot encoding that groups branches with fewer than 30 loans into one "infrequent" level. The
third model is the same logistic regression with `recovery_amount` added.

```python title="baseline.py"
"""Two baselines every boosted model has to beat, and one model that cheats."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORICAL, FEATURES, LEAKY, NUMERIC, TARGET, load, split_by_time, xy
from metrics import report


def logistic_baseline(numeric=NUMERIC):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30), CATEGORICAL),
    ])
    return make_pipeline(prep, LogisticRegression(max_iter=2000))


def main():
    train, valid, _ = split_by_time(load())
    X_train, y_train = xy(train)
    X_valid, y_valid = xy(valid)
    print(f"train {len(train):,} loans, valid {len(valid):,} loans")

    report("base rate", y_valid, np.full(len(y_valid), y_train.mean()))
    model = logistic_baseline().fit(X_train, y_train)
    report("logistic regression", y_valid, model.predict_proba(X_valid)[:, 1])

    leaky = logistic_baseline(NUMERIC + LEAKY)
    leaky.fit(train[FEATURES + LEAKY], train[TARGET])
    report("logistic + leak", y_valid, leaky.predict_proba(valid[FEATURES + LEAKY])[:, 1])


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python baseline.py
```

```text title="output"
train 26,532 loans, valid 6,721 loans
base rate              AUC 0.5000  PR-AUC 0.0716  log loss 0.2577  Brier 0.0664
logistic regression    AUC 0.8082  PR-AUC 0.3514  log loss 0.2079  Brier 0.0558
logistic + leak        AUC 0.9666  PR-AUC 0.9158  log loss 0.0582  Brier 0.0125
```

## Read the results

Logistic regression is a strong baseline here, with an AUC of 0.808 and log loss 0.208. Credit
scoring was built on linear models for decades, and many effects in this data are close to
monotone. Every boosted model in this course has to beat these numbers on the same validation
window to earn its complexity.

The leaky model looks spectacular: AUC 0.967 and log loss cut by three quarters. It is useless.
`recovery_amount` is filled in by the collections team after a borrower stops paying, so for every
new applicant it is zero or missing, and the model's best signal disappears. Leaks are rarely
labelled this clearly. Typical ones are a status field updated after the outcome, a "days past due"
snapshot taken at the wrong date, an ID that was assigned in order of the outcome, or an aggregate
computed over the whole dataset including the future. The exercise gives you a quick screen; the
real defence is asking, for every column, **when is this value known?**

### Key takeaways

- Keep data loading, feature lists, the leak list and split dates in one file that everything imports.
- Split by time: train on the past, tune on the next window, test once on the last.
- With rare positives, use AUC, PR-AUC, log loss and Brier, never accuracy.
- A suspiciously good feature is usually recorded after the outcome. Remove it before you start.
- Logistic regression at AUC 0.808 is the bar every boosted model must clear.
