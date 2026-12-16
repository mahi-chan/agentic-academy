---
title: "Hyperparameter search done properly"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Tell model parameters from hyperparameters, and know which hyperparameters matter for each model"
  - "Run grid and randomised searches over a whole pipeline with cross-validation"
  - "Avoid over-tuning: read the search results with their noise in mind"
resources:
  - title: "Tuning the hyper-parameters of an estimator"
    url: "https://scikit-learn.org/stable/modules/grid_search.html"
    type: documentation
    source: "scikit-learn"
    note: "GridSearchCV, RandomizedSearchCV and successive halving."
  - title: "Random Search for Hyper-Parameter Optimization"
    url: "https://www.jmlr.org/papers/v13/bergstra12a.html"
    type: paper
    source: "Bergstra and Bengio, JMLR 2012"
    note: "Why random search beats grid search when only a few settings matter."
exercises:
  - title: "Read the whole search, not just the winner"
    prompt: |
      After `search.fit(...)` in `tune.py`, turn `search.cv_results_` into a DataFrame
      and print the ten best rows with `mean_test_score`, `std_test_score` and the
      parameter columns. How many settings are within one standard deviation of the best?
      What do the good settings have in common?
    hint: "`pd.DataFrame(search.cv_results_).sort_values('rank_test_score')`"
    solution: |
      ```python
      import pandas as pd
      res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
      cols = ["mean_test_score", "std_test_score"] + [c for c in res if c.startswith("param_")]
      print(res[cols].head(10).round(4).to_string(index=False))
      best, sd = res.mean_test_score.iloc[0], res.std_test_score.iloc[0]
      print((res.mean_test_score >= best - sd).sum(), "settings within one std")
      ```
      Many settings tie with the winner. The good ones share small trees
      (few leaf nodes), large minimum leaf sizes and modest learning rates: all ways of
      making boosting simpler. That pattern is more useful than the exact winning numbers.
quiz:
  - question: "Which of these is a hyperparameter rather than a learned parameter?"
    options:
      - "The coefficients of a logistic regression"
      - "The learning rate of gradient boosting"
      - "The split thresholds inside a fitted tree"
    answer: 1
    explanation: "Hyperparameters are set before training and control how learning happens. Coefficients and split points are what training produces."
  - question: "Why prefix parameter names with model__ in the search?"
    options:
      - "It is a naming convention with no effect"
      - "It tells the pipeline which step the setting belongs to; 'model' is the step name"
      - "It turns on early stopping"
    answer: 1
    explanation: "Pipelines expose each step's parameters as <step>__<param>. You can tune preprocessing the same way, for example prep__num__simpleimputer__strategy."
---

In module 4 gradient boosting lost to a plain logistic regression. Before you conclude
anything, you owe it a fair chance: boosting has several settings that change its
behaviour a lot, and the ones used so far were a guess. This lesson tunes it with a
randomised search over the whole pipeline, and shows how to read the result without
fooling yourself.

## Parameters and hyperparameters

**Parameters** are what training learns: coefficients, split thresholds, leaf values.
**Hyperparameters** are choices you make before training that control how it learns:
regularisation strength, tree depth, learning rate, number of rounds. They cannot be
learned by `fit` on the training rows, because the training rows always prefer the most
flexible setting. You choose them by cross-validation instead.

The ones worth tuning, by model:

- **Logistic regression**: `alpha` (or `C`), and the penalty type. Usually one number.
- **Random forest**: `min_samples_leaf`, `max_features`. Defaults are often fine.
- **Gradient boosting**: `learning_rate`, `max_iter` (rounds), tree size
  (`max_leaf_nodes` or `max_depth`), `min_samples_leaf` and `l2_regularization`. These
  interact, so search them together.

## Grid or random?

`GridSearchCV` tries every combination of the values you list. With five settings and
five values each that is 3,125 fits per fold, and most of them vary a setting that
barely matters. `RandomizedSearchCV` samples a fixed number of combinations from
distributions you give it. Bergstra and Bengio showed that when only a few settings
matter, which is the usual case, random search finds good regions much faster. Use
log-uniform distributions for rates and strengths, because 0.01 to 0.1 matters as much
as 0.1 to 1.

## Write tune.py

The search wraps the whole pipeline, so preprocessing is refitted inside every fold, and
it optimises average precision, the metric chosen in module 3. The second half of the
file previews the next lesson by adding engineered features to both the logistic model
and the tuned booster.

```python title="tune.py"
"""Milestone 5: tune gradient boosting with a randomized search, then add features."""
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluate import cv_report, print_report, split
from features import EXTRA_NUMERIC, FEATURE_STEP
from prepare import CATEGORICAL, NUMERIC, build_pipeline, make_logistic


def with_features(model, scale=True) -> Pipeline:
    numeric = NUMERIC + EXTRA_NUMERIC
    steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    prep = ColumnTransformer([
        ("num", make_pipeline(*steps), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("features", FEATURE_STEP), ("prep", prep), ("model", model)])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        build_pipeline(HistGradientBoostingClassifier(random_state=42), scale=False),
        param_distributions={
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__max_iter": randint(50, 400),
            "model__max_leaf_nodes": randint(4, 32),
            "model__min_samples_leaf": randint(20, 200),
            "model__l2_regularization": loguniform(1e-3, 10),
        },
        n_iter=25, scoring="average_precision", cv=cv, random_state=42, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print("Best boosting params:", {k.split("__")[1]: round(v, 4) if isinstance(v, float) else v
                                    for k, v in search.best_params_.items()})
    print(f"Best CV average precision: {search.best_score_:.3f}")

    print_report("logistic + features", cv_report(with_features(make_logistic()), X_train, y_train))
    tuned = search.best_estimator_.named_steps["model"]
    print_report("boosting tuned + feat", cv_report(
        with_features(HistGradientBoostingClassifier(**tuned.get_params()), scale=False),
        X_train, y_train))
```

```bash title="terminal"
uv run tune.py   # about a minute on a laptop
```

```text title="output"
Best boosting params: {'l2_regularization': 0.0127, 'learning_rate': 0.0274, 'max_iter': 350, 'max_leaf_nodes': 4, 'min_samples_leaf': 108}
Best CV average precision: 0.672
logistic + features    roc_auc 0.810±0.017  average_precision 0.680±0.041  ...
boosting tuned + feat  roc_auc 0.804±0.017  average_precision 0.672±0.036  ...
```

`features.py` is the subject of the next lesson. If you are working in order, create it
now from that lesson's listing, or comment out the last four lines of `tune.py` until
then.

## Read the result

Tuning lifted boosting from 0.622 to 0.672 average precision, past the untuned logistic
model's 0.660. Look at what the search chose: trees with only four leaves, at least 108
customers per leaf and a small learning rate. Every one of those makes the model
simpler. On 4,000 rows with a mostly additive signal, boosting does best when it is held
back hard, which is what you would expect from the module 4 results.

Now the caution. 0.672 against 0.660 is a difference of 0.012 with fold standard
deviations around 0.04. The best score of 25 random tries is also biased upwards: some of
its lead is luck in the folds. Run the exercise and you will see many settings within one
standard deviation of the winner. The right conclusion is "tuned boosting is about as good
as logistic regression here", not "boosting wins".

## Avoid over-tuning

- **Search on the training set only**, with cross-validation. The test set stays sealed.
- **Spend tries where they matter.** 25 to 60 random tries over the important settings is
  plenty for most tabular models.
- **Prefer the simpler model when scores tie.** It is cheaper to run, easier to explain and
  usually more robust to change in the data.
- **For a truly unbiased estimate of a tuned model**, use nested cross-validation: an outer
  loop for evaluation, an inner search in each outer fold. It is slow, and worth doing
  once when a decision depends on a small difference.

The bigger gain in the output came from somewhere else: adding three engineered features
moved the logistic model from 0.660 to 0.680, more than tuning gave boosting. The next
lesson explains those features and the one trap that can make feature engineering look
far better than it is.
