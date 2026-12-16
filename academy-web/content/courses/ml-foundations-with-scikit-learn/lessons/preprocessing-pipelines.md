---
title: "Preprocessing with pipelines and column transformers"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Impute missing values, scale numbers and one-hot encode categories with scikit-learn transformers"
  - "Combine per-column preprocessing into one ColumnTransformer and one Pipeline"
  - "Explain why fitting preprocessing inside a pipeline prevents data leakage"
resources:
  - title: "Column Transformer with Mixed Types"
    url: "https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html"
    type: documentation
    source: "scikit-learn"
    note: "The official example this lesson's pipeline follows."
  - title: "Common pitfalls and recommended practices"
    url: "https://scikit-learn.org/stable/common_pitfalls.html"
    type: documentation
    source: "scikit-learn"
    note: "Data leakage and inconsistent preprocessing, with code."
exercises:
  - title: "See leakage happen"
    prompt: |
      Fit a `StandardScaler` on all 5,000 rows of `tenure_months`, then on the training
      split only, and print the two means it learned (`scaler.mean_`). They differ a
      little. Explain in two sentences why using the first scaler to evaluate a model
      on the test set is a small but real form of cheating.
    hint: "Think about what the scaler knows about test customers when it is fitted on all rows."
    solution: |
      ```python
      from sklearn.preprocessing import StandardScaler
      from evaluate import split  # or repeat train_test_split here
      X_train, X_test, y_train, y_test = split()
      print(StandardScaler().fit(X[["tenure_months"]]).mean_)
      print(StandardScaler().fit(X_train[["tenure_months"]]).mean_)
      ```
      The first scaler has seen the test customers, so information about them flows into
      the training features. With a scaler the effect is tiny, but with target encoding
      or feature selection the same mistake can add several points of fake accuracy.
quiz:
  - question: "Why use OneHotEncoder(handle_unknown='ignore')?"
    options:
      - "It drops rare categories from training"
      - "A category never seen in training, such as a new payment method, becomes all zeros instead of raising an error"
      - "It makes the encoding smaller"
    answer: 1
    explanation: "In production new categories appear. Ignoring them keeps scoring working; you can then monitor how often it happens."
  - question: "Which statement about pipeline.fit(X_train, y_train) is true?"
    options:
      - "Imputer medians and scaler means are learned from the training rows only"
      - "It fits the model on the training rows but the preprocessing on all rows"
      - "It has to be called once per column"
    answer: 0
    explanation: "Every step is fitted on the data passed to fit. When cross-validation calls fit on each fold, preprocessing is refitted on that fold too, so no test information leaks."
videos:
  - youtubeId: "NGq8wnH5VSo"
    title: "Use ColumnTransformer to apply different preprocessing to different columns"
    channel: "Data School"
---

The model from the first lesson used only four clean numeric columns. Real tables have
text categories, numbers on very different scales and missing values. In this lesson
you build one preprocessing object that handles all of that, and wrap it with the model
into a single pipeline. From now on every model in the course goes through it.

## Three jobs for preprocessing

**Imputation** fills missing values. `SimpleImputer(strategy="median")` replaces a blank
with the median of that column in the training data. The median is a safe default for
skewed columns like days since last login. Tree models in scikit-learn can handle
missing values natively, but a shared imputer keeps every model comparable.

**Scaling** puts numeric columns on a similar range. `StandardScaler` subtracts the mean
and divides by the standard deviation, so a value of 1 means "one standard deviation
above average". Linear models and anything based on distances need this, both to
converge and to make coefficients comparable. Trees do not care about scale, so the
course turns scaling off for them.

**Encoding** turns text categories into numbers. `OneHotEncoder` makes one 0/1 column
per category: `contract_month-to-month`, `contract_one-year`, `contract_two-year`. This
avoids inventing an order that does not exist, which is what happens if you map the
categories to 0, 1 and 2.

## Build prepare.py

`ColumnTransformer` applies different steps to different columns and joins the results
side by side. `Pipeline` chains the preprocessing and the model so that `fit` and
`predict` run every step in order.

```python title="prepare.py"
"""Milestone 2: load the data and build one preprocessing pipeline for every model."""
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure_months", "monthly_charges", "num_products", "support_calls",
           "days_since_login", "senior"]
CATEGORICAL = ["contract", "internet", "payment_method"]
TARGET = "churned"


def load_data(path: str = "data/customers.csv") -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    return df[NUMERIC + CATEGORICAL], df[TARGET]


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    numeric_steps = [SimpleImputer(strategy="median")]
    if scale:
        numeric_steps.append(StandardScaler())
    return ColumnTransformer([
        ("num", make_pipeline(*numeric_steps), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def make_logistic(alpha: float = 1.0) -> LogisticRegression:
    """Logistic regression with regularization strength alpha (bigger = simpler model).

    scikit-learn 1.10 renamed C to alpha (alpha = 1 / C); this works on both.
    """
    version = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
    if version >= (1, 10):
        return LogisticRegression(alpha=alpha, max_iter=1000)
    return LogisticRegression(C=1 / alpha, max_iter=1000)


def build_pipeline(model, scale: bool = True) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(scale)), ("model", model)])


if __name__ == "__main__":
    X, y = load_data()
    print(X.isna().sum()[lambda s: s > 0])
    prep = build_preprocessor().fit(X)
    print("Columns after preprocessing:", len(prep.get_feature_names_out()))
    print(list(prep.get_feature_names_out()))
```

```bash title="terminal"
uv run prepare.py
```

```text title="output (abridged)"
monthly_charges     146
days_since_login    275
Columns after preprocessing: 16
['num__tenure_months', 'num__monthly_charges', ..., 'cat__contract_month-to-month', ...]
```

Nine input columns became sixteen: six scaled numbers plus ten one-hot columns for the
three categories. `get_feature_names_out()` tells you which is which, and you will use
it in module 6 to label coefficients.

## Why the pipeline matters

You could do all of this by hand with pandas: fill the blanks with `df.median()`, scale
with your own arithmetic, and call `pd.get_dummies`. It would work in a notebook and
fail you in three ways later.

1. **Leakage.** If you compute the median or the mean on all rows before splitting, the
   training data carries information about the test rows. With a scaler the effect is
   tiny; with target encoding or feature selection it can add several points of fake
   accuracy. Inside a pipeline, each step is fitted only on the data passed to `fit`,
   and cross-validation refits it on every fold.
2. **Training and serving skew.** In production you must apply exactly the same steps,
   with exactly the same learned values, to each new customer. A fitted pipeline
   carries those values with it. Save it with `joblib` and you have one object that
   takes a raw row and returns a prediction.
3. **Unseen categories.** A new payment method appears next year. `pd.get_dummies` would
   silently make a different set of columns. `OneHotEncoder(handle_unknown="ignore")`
   encodes it as all zeros and keeps working.

## The renamed argument

`make_logistic` hides one change between versions. In scikit-learn 1.10 the
regularisation strength of `LogisticRegression` is set with `alpha`, where a larger
value means a simpler model. Older versions use `C`, which is `1 / alpha`, so a larger
value means a more complex model. The helper checks the installed version and passes the
right one, so the rest of the course works on both. You will see what regularisation
does in module 4.

## Use it

`build_pipeline(model)` is now the only way the course builds a model. Try it with the
first model from lesson 2 and all nine columns; you should already see the score move.

```python
from sklearn.model_selection import train_test_split
from prepare import build_pipeline, load_data, make_logistic

X, y = load_data()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
pipe = build_pipeline(make_logistic()).fit(X_train, y_train)
print(f"Accuracy with all columns: {pipe.score(X_test, y_test):.3f}")   # about 0.742
```

Adding contract type, internet, payment method and the two columns with gaps lifts test
accuracy from 0.716 to 0.742. Accuracy is still a blunt instrument, though, which is
the subject of the next module.
