---
title: "CatBoost, categorical features and target leakage"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Explain why naive target encoding leaks the label and how cross-fitting and ordered statistics prevent it"
  - "Compare five ways to feed a 400-level column to a boosted model"
  - "Choose an encoding for the CreditLens model and justify it"
resources:
  - title: "CatBoost: unbiased boosting with categorical features"
    url: "https://arxiv.org/abs/1706.09516"
    type: paper
    source: "Prokhorenkova et al., NeurIPS 2018"
    note: "Prediction shift from target leakage, ordered target statistics and ordered boosting."
  - title: "Transforming categorical features to numerical features"
    url: "https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic"
    type: documentation
    source: "CatBoost"
    note: "How CatBoost computes a category's statistic using only the rows before it in a random order."
  - title: "Preprocessing data: Target Encoder"
    url: "https://scikit-learn.org/stable/modules/preprocessing.html"
    type: documentation
    source: "scikit-learn"
    note: "Why fit_transform cross-fits and fit().transform() does not."
videos:
  - youtubeId: "jLU6kNRiZ5o"
    title: "CatBoost: unbiased boosting with categorical features"
    channel: "Yandex for ML"
    note: "The CatBoost authors on prediction shift and ordered statistics."
exercises:
  - title: "Fix XGBoost with the encoder"
    prompt: |
      Feed XGBoost the out-of-fold target encoding of branch_id from encoding.py instead of the native
      categorical column, using train_xgboost unchanged. Compare it with the 0.7775 AUC from the
      native version and the 0.8214 without the branch.
    hint: "oof_target_encode returns the encoded train and validation frames and the fitted encoder."
    solution: |
      ```python title="xgb_oof.py"
      from data import load, split_by_time, xy
      from encoding import oof_target_encode
      from metrics import report
      from models import train_xgboost

      train, valid, _ = split_by_time(load())
      X_train, y_train = xy(train)
      X_valid, y_valid = xy(valid)
      a, b, _ = oof_target_encode(X_train, y_train, X_valid)
      model = train_xgboost(a, y_train, b, y_valid)
      report(f"XGBoost + OOF encoding ({model.best_iteration + 1})", y_valid, model.predict_proba(b)[:, 1])
      ```

      ```text title="output"
      XGBoost + OOF encoding (245) AUC 0.8249  PR-AUC 0.3919  log loss 0.1988  Brier 0.0535
      ```

      The same XGBoost that was the worst model is now among the best, with log loss 0.1988. The
      library was never the problem; the representation of one column was.
quiz:
  - question: "Why does naive target encoding (each branch's default rate computed on the training rows) hurt?"
    options:
      - "Each row's own label is inside its feature, so in small branches the feature partly reveals the answer"
      - "It makes the feature categorical again"
      - "It needs the test labels"
    answer: 0
    explanation: "In a branch with 5 loans and 1 default, the defaulter's branch rate is 20% because of its own label. Trees learn to trust that feature more than they should, and it fails on new loans."
  - question: "How does CatBoost avoid that leak?"
    options:
      - "Each row's category statistic uses only rows that come before it in a random permutation, plus a prior"
      - "It drops categories with fewer than 30 rows"
      - "It one-hot encodes every category"
    answer: 0
    explanation: "Ordered target statistics never include a row's own label. CatBoost averages several permutations and applies the same idea to boosting itself (ordered boosting)."
  - question: "What does scikit-learn's TargetEncoder.fit_transform do differently from fit(X, y).transform(X)?"
    options:
      - "It cross-fits: each fold is encoded with statistics from the other folds"
      - "Nothing; they are the same"
      - "It drops rare categories"
    answer: 0
    explanation: "fit_transform uses k-fold cross-fitting for the training rows; fit learns one encoding on all rows, which leaks if you then transform the same rows. Use fit_transform on train and transform on new data."
---

The previous lesson ended with a puzzle: XGBoost and LightGBM overfit on `branch_id`, while
CatBoost did not. High-cardinality categorical columns are common in practice (shops, postcodes,
product codes, merchant IDs, employers), and handling them is one of the places where an
experienced practitioner clearly beats a default pipeline. This lesson compares the options on the
same data and explains the leak that the wrong option creates.

## The options

For a column like `branch_id` there are five common choices:

1. **Native categorical splits**, as in the last lesson.
2. **Native splits with regularisation**: require more data per category and smooth the
   statistics used to order categories.
3. **Drop the column** and keep only `region`, losing the branch-level signal.
4. **Target encoding**: replace each branch with its default rate, a single number.
5. **Out-of-fold target encoding**: the same, but each row's rate is computed without its own
   label.

CatBoost uses a sixth, built-in method, ordered target statistics, which we cover after the
experiment.

## Write encoding.py

```python title="encoding.py"
"""Four ways to feed 400 branches to LightGBM, and the one that leaks."""
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from data import load, split_by_time, xy
from metrics import evaluate
from models import train_lightgbm


def naive_target_encode(X_train, y_train, X_valid, col="branch_id"):
    """Default rate per branch, computed on the same rows the model then trains on. Leaks."""
    rates = y_train.groupby(X_train[col], observed=False).mean()
    X_train, X_valid = X_train.copy(), X_valid.copy()
    X_train[col] = X_train[col].map(rates).astype(float)
    X_valid[col] = X_valid[col].map(rates).astype(float).fillna(y_train.mean())
    return X_train, X_valid


def oof_target_encode(X_train, y_train, X_valid, col="branch_id"):
    """Cross-fitted encoding: each training row gets a rate computed without its own fold."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    enc = TargetEncoder(target_type="binary", smooth="auto", cv=folds)
    X_train, X_valid = X_train.copy(), X_valid.copy()
    X_train[col] = enc.fit_transform(X_train[[col]], y_train).ravel()
    X_valid[col] = enc.transform(X_valid[[col]]).ravel()
    return X_train, X_valid, enc


def fit_and_report(name, X_train, y_train, X_valid, y_valid, **params):
    model = train_lightgbm(X_train, y_train, X_valid, y_valid, **params)
    p_valid = model.predict_proba(X_valid)[:, 1]
    m = evaluate(y_valid, p_valid)
    print(f"{name:<28} trees {model.best_iteration_:>4}  "
          f"train AUC {roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]):.4f}  "
          f"valid AUC {m['auc']:.4f}  valid log loss {m['log_loss']:.4f}")
    return model


def main():
    train, valid, _ = split_by_time(load())
    X_train, y_train = xy(train)
    X_valid, y_valid = xy(valid)
    y_train_s = train["default"]

    fit_and_report("native categorical", X_train, y_train, X_valid, y_valid)
    fit_and_report("native, regularised", X_train, y_train, X_valid, y_valid,
                   cat_smooth=50, min_data_per_group=200, cat_l2=10, max_cat_threshold=16)
    fit_and_report("branch dropped", X_train.drop(columns="branch_id"), y_train,
                   X_valid.drop(columns="branch_id"), y_valid)
    a, b = naive_target_encode(X_train, y_train_s, X_valid)
    fit_and_report("naive target encoding", a, y_train, b, y_valid)
    a, b, _ = oof_target_encode(X_train, y_train, X_valid)
    fit_and_report("out-of-fold target encoding", a, y_train, b, y_valid)


if __name__ == "__main__":
    main()
```

The regularised native run sets four LightGBM parameters: `cat_smooth=50` reduces the effect of
noise in categories with few rows when LightGBM orders them, so a branch with five loans cannot look
extreme; `min_data_per_group=200` sets the minimum number of rows in a categorical group;
`cat_l2=10` adds L2 regularisation to categorical splits; `max_cat_threshold=16` limits the number
of split points considered for a categorical feature.

The out-of-fold encoder uses scikit-learn's `TargetEncoder`. Its `fit_transform` cross-fits: it cuts
the training rows into 5 folds and encodes each fold with rates learned from the other four, with
smoothing towards the global rate for rare branches. Then `transform` encodes the validation rows
with rates learned on all training rows. Note the current API: since scikit-learn 1.9 the
`shuffle` and `random_state` arguments are deprecated, so you pass a `StratifiedKFold` with its own
seed as `cv`.

## Run it

```bash title="terminal"
python encoding.py
```

```text title="output"
native categorical           trees  121  train AUC 0.9044  valid AUC 0.8069  valid log loss 0.2049
native, regularised          trees  213  train AUC 0.9024  valid AUC 0.8211  valid log loss 0.1998
branch dropped               trees  143  train AUC 0.8742  valid AUC 0.8203  valid log loss 0.2007
naive target encoding        trees  102  train AUC 0.8815  valid AUC 0.8020  valid log loss 0.2056
out-of-fold target encoding  trees  160  train AUC 0.8835  valid AUC 0.8230  valid log loss 0.1991
```

Read it row by row.

- **Native categorical** has the largest gap between training AUC (0.904) and validation AUC (0.807):
  classic overfitting.
- **Regularised native** keeps the training fit but generalises far better, 0.821 with 213 trees.
  Four parameters turned the weakest LightGBM into a competitive one.
- **Dropping the branch** gives 0.820. Simple and safe, but it throws away real signal: the
  generator gives every branch its own risk.
- **Naive target encoding** is worse than dropping the column, even though it adds information.
- **Out-of-fold encoding** is the best LightGBM, 0.823 and log loss 0.1991.

## Why naive target encoding leaks

Take a branch with five training loans, one of which defaulted. Its default rate is 20%. For the
defaulter, that 20% exists only because of its own label; without it, the branch rate would be 0%.
For the four good loans, the rate is pushed up by someone else's default. So in small branches the
encoded value correlates with each row's own outcome far more than it will for a new loan, whose
label is not yet in the statistic.

The trees see a feature that separates training defaulters unusually well and lean on it. On new
loans that relationship is weaker, so the model is overconfident in the wrong places. This is
**target leakage at the row level**, the same family of mistake as `recovery_amount`, only subtler:
nothing in the column is recorded after the outcome, but the column was computed from the outcome
of the very row it describes.

The fix is to make sure a row's encoding never includes its own label. Cross-fitting does that
fold by fold. Smoothing helps on top: a branch with few loans gets a value close to the global
rate, `(n · rate + m · global) / (n + m)`, so tiny branches cannot claim extreme rates.

## How CatBoost does it

CatBoost builds the same protection into training. It puts the training rows in a random order and
computes each row's category statistic from **only the rows before it** in that order, plus a
prior. The first loan of a branch gets the prior; the tenth gets a rate from the nine before it.
No row ever sees its own label. To reduce the noise of early rows, CatBoost uses several
permutations.

The CatBoost paper goes further. It shows that ordinary boosting has the same flaw in another form:
the residuals used to fit tree m are computed by a model that was trained on those very rows, which
shifts their distribution compared with residuals on new data. Its **ordered boosting** computes
each row's residual with a model that has not seen that row. Add symmetric (oblivious) trees, which
use the same split at every node of a level and act as a strong regulariser, and you get a library
that is hard to overfit on categorical data with default settings. That explains the 0.828 in the
last lesson.

## Choosing for CreditLens

| Option | Valid AUC | Valid log loss | Ships as |
|---|---|---|---|
| CatBoost, native ordered statistics | 0.8276 | 0.1990 | one model |
| LightGBM, out-of-fold encoding | 0.8230 | 0.1991 | encoder + model |
| LightGBM, regularised native | 0.8211 | 0.1998 | one model |
| LightGBM, branch dropped | 0.8203 | 0.2007 | one model |

The top three are close in log loss. For the rest of the course we use **LightGBM with regularised
native categoricals**. It ships as a single object with no encoder to keep in step, trains in about
a second, which makes the Optuna search in module 4 practical, and its categorical regularisation
parameters can be tuned with everything else. Module 4 closes most of the gap. CatBoost would be an
equally defensible choice; if your data has many categorical columns, try it first.

Whatever you choose, the rule is the same: **any statistic computed from the target must be
computed without the row it describes**, and inside cross-validation it must be refitted within
each fold. Module 4 comes back to that.

### Key takeaways

- High-cardinality categoricals overfit with unrestricted partition splits; watch the train-valid gap.
- Naive target encoding leaks each row's own label; cross-fit and smooth, or let CatBoost do it.
- `TargetEncoder.fit_transform` cross-fits; pass a CV splitter as `cv` in current scikit-learn.
- Regularised native categoricals in LightGBM are a simple, strong option that ships as one model.
