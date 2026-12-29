---
title: "XGBoost and LightGBM in practice"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Train XGBoost 3 and LightGBM 4.7 with native categorical and missing-value handling and early stopping"
  - "Explain histogram binning, level-wise and leaf-wise growth, and partition-based categorical splits"
  - "Use the current APIs, including LightGBM's eval_X and eval_y and XGBoost's constructor-level early stopping"
resources:
  - title: "Categorical Data"
    url: "https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html"
    type: documentation
    source: "XGBoost"
    note: "enable_categorical, max_cat_to_onehot and how partition-based splits are found."
  - title: "Python Package Introduction"
    url: "https://xgboost.readthedocs.io/en/stable/python/python_intro.html"
    type: documentation
    source: "XGBoost"
    note: "Early stopping, best_iteration and predicting with the best round."
  - title: "lightgbm.LGBMClassifier"
    url: "https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html"
    type: documentation
    source: "LightGBM"
    note: "The 4.7 fit() signature with eval_X and eval_y, and predict(pred_contrib=True)."
videos:
  - youtubeId: "8b1JEDvenQU"
    title: "XGBoost Part 2 (of 4): Classification"
    channel: "StatQuest with Josh Starmer"
    note: "How XGBoost's similarity score and leaf output relate to the Newton step you coded."
  - youtubeId: "GrJP9FLV3FE"
    title: "XGBoost in Python from Start to Finish"
    channel: "StatQuest with Josh Starmer"
    note: "A full worked example; some API calls are older than XGBoost 3, so follow this lesson's code."
exercises:
  - title: "XGBoost without the branch"
    prompt: |
      XGBoost stopped after 61 trees with the weakest score of the three. Test the hypothesis that
      branch_id is the cause: train train_xgboost on every feature except branch_id and report it.
    hint: "Drop the column from both X_train and X_valid; models.py needs no change."
    solution: |
      ```python title="xgb_no_branch.py"
      from data import load, split_by_time, xy
      from metrics import report
      from models import train_xgboost

      train, valid, _ = split_by_time(load())
      X_train, y_train = xy(train)
      X_valid, y_valid = xy(valid)
      model = train_xgboost(X_train.drop(columns="branch_id"), y_train, X_valid.drop(columns="branch_id"), y_valid)
      report(f"XGBoost, no branch ({model.best_iteration + 1})", y_valid,
             model.predict_proba(X_valid.drop(columns="branch_id"))[:, 1])
      ```

      ```text title="output"
      XGBoost, no branch (153) AUC 0.8214  PR-AUC 0.3841  log loss 0.2003  Brier 0.0539
      ```

      Without the branch, XGBoost trains for 153 trees and jumps from AUC 0.778 to 0.821. The
      column with 400 levels was not useless; it was being used badly. The next lesson shows how to
      keep its signal without the overfitting.
quiz:
  - question: "What is the main practical difference between LightGBM's leaf-wise growth and XGBoost's default depth-wise growth?"
    options:
      - "Leaf-wise growth always splits the leaf with the largest loss reduction, so trees can be deep and lopsided; num_leaves is the main size control"
      - "Leaf-wise growth cannot handle missing values"
      - "Depth-wise growth is only available on GPUs"
    answer: 0
    explanation: "Depth-wise growth fills each level before going deeper. Leaf-wise growth goes where the gain is, which is efficient but can overfit; limit it with num_leaves and min_child_samples."
  - question: "In LightGBM 4.7, how should a validation set be passed to LGBMClassifier.fit?"
    options:
      - "eval_X=X_valid, eval_y=y_valid; the old eval_set list of tuples is deprecated"
      - "validation_data=(X_valid, y_valid)"
      - "It must be passed to the constructor"
    answer: 0
    explanation: "LightGBM 4.7.0 added eval_X and eval_y and deprecated eval_set, which still works but prints a warning."
  - question: "Why did both libraries overfit on branch_id with native categorical splits?"
    options:
      - "A partition split can put any subset of 400 branches on one side, so it can fit the noise of small branches"
      - "Categorical columns are ignored"
      - "The branch codes are strings"
    answer: 0
    explanation: "With many levels and few rows per level, the best subset on the training data is mostly noise. Regularising categorical splits, dropping the column or encoding it out-of-fold all help."
---

You now know what a boosting library computes. This lesson is about using two of them well:
XGBoost and LightGBM, with their current APIs, native handling of missing values and categories,
and early stopping. You will also meet the first real surprise of the project: the column with 400
branches.

## What the libraries add

Three engineering ideas make the libraries hundreds of times faster than your loop.

- **Histograms.** Before training, each numeric feature is cut into at most 255 bins (LightGBM's
  `max_bin`, XGBoost's `max_bin` with `tree_method="hist"`). Finding a split means scanning bins,
  not sorted values, and the gradient sums per bin can be built once per node. A child's histogram
  is the parent's minus its sibling's, which halves the work.
- **Growth strategy.** XGBoost grows trees **depth-wise** by default: every node at one level is
  split before the next level. LightGBM grows **leaf-wise**: it always splits the leaf with the
  largest gain anywhere in the tree, which reaches a lower loss with the same number of leaves but
  can grow deep, narrow branches. That is why LightGBM's main size control is `num_leaves`, not
  `max_depth`.
- **Missing values.** At each split, both libraries try sending missing values left and right and
  keep the better direction. A missing `employment_years` becomes a learned signal with no
  imputation.

## Native categorical features

Both libraries read pandas `category` columns directly. For a column with few levels, a split can
be one category against the rest. For many levels, they use **partition-based splits**: sort the
categories by their gradient statistics and search for the best cut in that order, so a split can
send any subset of categories left. It is efficient and powerful, and as you will see, easy to
overfit.

In XGBoost you opt in with `enable_categorical=True` and the `hist` method;
`max_cat_to_onehot` sets the level count below which one-vs-rest splits are used. LightGBM detects
`category` columns automatically and has its own controls: `cat_smooth`, `cat_l2`,
`min_data_per_group` and `max_cat_threshold`.

## Write models.py

One file trains all three libraries with the same budget: learning rate 0.05, up to 3,000 trees,
early stopping with a patience of 100, row and column sampling of 0.8, and L2 of 1. The CatBoost
function is for the next lesson; it is here so the comparison runs in one go.

```python title="models.py"
"""XGBoost, LightGBM and CatBoost on the same split, each with early stopping on the validation set."""
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from data import CATEGORICAL, load, split_by_time, xy
from metrics import report


def train_xgboost(X_train, y_train, X_valid, y_valid, **params):
    model = xgb.XGBClassifier(
        n_estimators=3000, learning_rate=0.05, max_depth=4, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=8,
        eval_metric="logloss", early_stopping_rounds=100, random_state=0, **params)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    return model


def train_lightgbm(X_train, y_train, X_valid=None, y_valid=None, **params):
    """Early stopping on (X_valid, y_valid) when given; otherwise exactly n_estimators trees."""
    settings = dict(n_estimators=3000, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=0, verbose=-1)
    model = lgb.LGBMClassifier(**(settings | params))
    if X_valid is None:
        return model.fit(X_train, y_train)
    model.fit(X_train, y_train, eval_X=X_valid, eval_y=y_valid, eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def train_catboost(X_train, y_train, X_valid, y_valid, **params):
    model = CatBoostClassifier(
        iterations=3000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
        loss_function="Logloss", early_stopping_rounds=100, random_seed=0, verbose=False,
        allow_writing_files=False, **params)
    model.fit(X_train, y_train, cat_features=CATEGORICAL, eval_set=(X_valid, y_valid))
    return model


def best_rounds(model):
    if isinstance(model, xgb.XGBClassifier):
        return model.best_iteration + 1
    if isinstance(model, lgb.LGBMClassifier):
        return model.best_iteration_
    return model.get_best_iteration() + 1


def main():
    train, valid, _ = split_by_time(load())
    X_train, y_train = xy(train)
    X_valid, y_valid = xy(valid)
    for name, fit in [("XGBoost", train_xgboost), ("LightGBM", train_lightgbm), ("CatBoost", train_catboost)]:
        model = fit(X_train, y_train, X_valid, y_valid)
        report(f"{name} ({best_rounds(model)} trees)", y_valid, model.predict_proba(X_valid)[:, 1])


if __name__ == "__main__":
    main()
```

Notes on the current APIs, because all three changed in recent years:

- **XGBoost 3.x:** `early_stopping_rounds` and `eval_metric` go in the **constructor**. Passing them
  to `fit` was removed in 2.0, and many older tutorials still show that. After early stopping,
  `best_iteration` is zero-based, and `predict_proba` uses the best round automatically.
- **LightGBM 4.7:** the validation data goes in `eval_X` and `eval_y`. The `eval_set` list of tuples
  is deprecated as of 4.7.0 and prints a warning. Early stopping is a callback,
  `lgb.early_stopping(100)`, and `best_iteration_` counts trees from one.
- **CatBoost 1.2:** `early_stopping_rounds` goes in the constructor; `cat_features` names the
  categorical columns at `fit`; `allow_writing_files=False` stops it creating a `catboost_info`
  folder.

`train_lightgbm` also accepts no validation set, in which case it trains exactly `n_estimators`
trees. Module 5 needs that for a model where early stopping would mislead.

## Run the comparison

```bash title="terminal"
python models.py
```

```text title="output"
XGBoost (61 trees)     AUC 0.7775  PR-AUC 0.2979  log loss 0.2157  Brier 0.0578
LightGBM (121 trees)   AUC 0.8069  PR-AUC 0.3692  log loss 0.2049  Brier 0.0548
CatBoost (397 trees)   AUC 0.8276  PR-AUC 0.3844  log loss 0.1990  Brier 0.0538
```

This is not the ranking most blog posts would predict. With the same learning rate, XGBoost stops
after 61 trees and scores **below** logistic regression (0.808). LightGBM, at 0.807, merely ties
it. Your sixty-line booster from module 2, which treated branches as integer codes, did better than
both. Only CatBoost clearly improves, to 0.828.

## What went wrong: 400 branches

The early stop is the clue. Both XGBoost and LightGBM found that the validation loss started rising
very early, which means the trees learned something on training data that did not hold on new
loans. The suspect is `branch_id`: 400 levels, a third of them with fewer than 30 loans, and about
two defaults in a branch of 30.

A partition split can put any subset of branches on one side. On the training data, the best subset
is largely the set of small branches that happened to have a default or two, which is noise. Each
tree finds a slightly different noisy subset, the fit improves on training data, and generalisation
suffers. Your scratch booster was protected by accident: integer codes force branches into a fixed
order, so a split can only cut that order once, which is far less flexible.

The exercise checks the hypothesis by dropping the column: XGBoost then runs for 153 trees and
reaches AUC 0.821. CatBoost did well with the column included because it encodes categories in a
different way, designed to stop exactly this kind of target leakage. That is the subject of the
next lesson.

## A translation table

When you move between libraries, these are the names you will look for most:

| Idea | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| tree size | `max_depth` | `num_leaves` (and `max_depth`) | `depth` (symmetric trees) |
| minimum leaf evidence | `min_child_weight` | `min_child_samples` | `min_data_in_leaf` |
| L2 on leaves | `reg_lambda` | `reg_lambda` | `l2_leaf_reg` |
| row sampling | `subsample` | `subsample` + `subsample_freq` | `subsample` |
| column sampling | `colsample_bytree` | `colsample_bytree` | `rsm` |
| class weight | `scale_pos_weight` | `scale_pos_weight` | `scale_pos_weight`, `auto_class_weights` |
| best round | `best_iteration` (from 0) | `best_iteration_` (from 1) | `get_best_iteration()` (from 0) |

### Key takeaways

- Histograms, leaf-wise or depth-wise growth and learned missing-value directions make the libraries fast and robust.
- Use current APIs: early stopping in XGBoost's constructor, `eval_X`/`eval_y` in LightGBM 4.7.
- Give every library the same budget and stopping rule before comparing them.
- An early stop after a few dozen trees is a warning sign; here it points at a 400-level categorical column.
