---
title: "Tuning with Optuna"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Write a define-by-run Optuna objective over LightGBM parameters with sensible log-scale ranges"
  - "Prune weak trials fold by fold with trial.report, should_prune and the MedianPruner"
  - "Read a study's result critically and save the best parameters for the rest of the project"
resources:
  - title: "Optuna tutorial"
    url: "https://optuna.readthedocs.io/en/stable/tutorial/index.html"
    type: documentation
    source: "Optuna 5.1"
    note: "Search spaces, samplers, pruning recipes, user attributes and re-using the best trial."
  - title: "optuna.pruners.MedianPruner"
    url: "https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.MedianPruner.html"
    type: documentation
    source: "Optuna"
    note: "What n_startup_trials and n_warmup_steps do."
videos:
  - youtubeId: "tcrcLRopTX0"
    title: "Optuna: A Define-by-Run Hyperparameter Optimization Framework | SciPy Japan | Shotaro Sano, et al"
    channel: "Enthought"
    note: "The Optuna authors on define-by-run search spaces, TPE and pruning."
exercises:
  - title: "Which parameters mattered?"
    prompt: |
      Run a fresh 20-trial study with the same objective (seed 1, no pruner) and print
      optuna.importance.get_param_importances(study). Which parameter explains most of the variation
      in cross-validated log loss, and does that match what you saw in module 2?
    hint: "Import objective from tune.py and pass it a lambda, as main() does."
    solution: |
      ```python title="importances.py"
      import optuna

      from data import load, split_by_time
      from tune import objective

      train, _, _ = split_by_time(load())
      optuna.logging.set_verbosity(optuna.logging.WARNING)
      study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1))
      study.optimize(lambda t: objective(t, train), n_trials=20)
      for name, share in optuna.importance.get_param_importances(study).items():
          print(f"{name:<20} {share:.2f}")
      ```

      ```text title="output"
      learning_rate        0.60
      min_child_samples    0.15
      reg_lambda           0.09
      num_leaves           0.06
      min_data_per_group   0.04
      cat_smooth           0.04
      subsample            0.02
      colsample_bytree     0.00
      ```

      The learning rate dominates, as in module 2, with leaf size next. Importances from 20
      trials are rough estimates, not facts: they say which ranges mattered in this search, and they
      change with the ranges you allow.
quiz:
  - question: "Why is learning_rate sampled with log=True between 0.01 and 0.2?"
    options:
      - "Its effect is multiplicative, so 0.01 to 0.02 matters as much as 0.1 to 0.2; a log scale samples both evenly"
      - "Optuna requires log scales for floats"
      - "It makes trials faster"
    answer: 0
    explanation: "On a linear scale, almost all samples would fall above 0.05. Scale-type parameters (rates, regularisation, leaf counts) are searched on a log scale."
  - question: "What does trial.report(value, step) followed by trial.should_prune() do in this objective?"
    options:
      - "After each fold it compares the running mean loss with other trials at the same fold and stops a clearly worse trial"
      - "It saves the model to disk"
      - "It restarts the trial with new parameters"
    answer: 0
    explanation: "With the MedianPruner, a trial whose running loss is worse than the median of earlier trials at that step is stopped by raising TrialPruned, saving the remaining folds."
  - question: "Tuning improved cross-validated log loss from 0.2049 to 0.2019. What is the right next step?"
    options:
      - "Confirm on the untouched validation window that the improvement holds before adopting the parameters"
      - "Run 1,000 more trials until the gain is larger"
      - "Report 0.2019 as the expected production log loss"
    answer: 0
    explanation: "The best of 40 trials is optimistic. The validation window was not used in the search, so it gives an honest check; it confirmed the gain, from 0.1998 to 0.1988."
---

With an honest cross-validation in place, tuning becomes safe to automate. Optuna is the most
widely used tuning library in Python: you write an objective function that samples parameters and
returns a score, and Optuna decides what to try next. This lesson tunes the CreditLens LightGBM
model on the time folds, prunes trials that start badly, and saves the result for the rest of the
course.

## Define-by-run

In Optuna the search space is not declared up front. It is defined by running code: each call such
as `trial.suggest_float("learning_rate", 0.01, 0.2, log=True)` both declares a parameter and
samples a value for this trial. That makes conditional spaces natural (sample `max_depth` only if
the growth policy needs it) and keeps the space next to the code that uses it.

The default sampler is **TPE**, the Tree-structured Parzen Estimator. After some trials it splits
past results into good and bad, models the distribution of parameter values in each group, and
proposes values that are likely under the good model and unlikely under the bad one. It is cheap,
handles mixed integer and float spaces, and beats random search after a few dozen trials.

## Choosing ranges

Good ranges matter more than the sampler. These follow from modules 2 and 3:

| Parameter | Range | Why |
|---|---|---|
| `learning_rate` | 0.01 to 0.2, log | early stopping picks the trees; very low rates are slow |
| `num_leaves` | 4 to 64, log | module 2 found shallow trees best |
| `min_child_samples` | 20 to 400, log | a leaf needs several defaulters to estimate a rate |
| `subsample`, `colsample_bytree` | 0.5 to 1.0 and 0.4 to 1.0 | sampling helped in module 2 |
| `reg_lambda` | 0.001 to 30, log | L2 on leaves |
| `cat_smooth`, `min_data_per_group` | 1 to 200, 20 to 500, log | the categorical regularisation from module 3 |

Parameters that scale things are searched on a **log scale**, so 0.01 to 0.02 gets as many samples
as 0.1 to 0.2. The number of trees is not tuned at all: each fold early-stops on its inner slice.

## Write tune.py

```python title="tune.py"
"""Tune LightGBM with Optuna on time-ordered folds, pruning trials that start badly."""
import json

import optuna

from cv import BASE_PARAMS, cv_lightgbm, time_folds
from data import FEATURES, load, split_by_time, xy
from metrics import report
from models import train_lightgbm

N_TRIALS = 40
PARAMS_FILE = "best_params.json"


def train_tuned(train, valid=None, features=FEATURES, **overrides):
    """The tuned LightGBM, early-stopped on `valid` (or a fixed n_estimators when valid is None)."""
    with open(PARAMS_FILE) as f:
        params = json.load(f)
    stop = xy(valid, features) if valid is not None else (None, None)
    return train_lightgbm(*xy(train, features), *stop, **(params | overrides))


def objective(trial, train):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 200.0, log=True),
        "min_data_per_group": trial.suggest_int("min_data_per_group", 20, 500, log=True),
    }

    def report_fold(k, mean_loss):
        trial.report(mean_loss, k)
        if trial.should_prune():
            raise optuna.TrialPruned()

    loss, auc, rounds = cv_lightgbm(train, time_folds(train), params, report=report_fold)
    trial.set_user_attr("auc", auc)
    trial.set_user_attr("trees", rounds)
    return loss


def main():
    df = load()
    train, valid, _ = split_by_time(df)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    study.enqueue_trial({"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 50,
                         "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
                         "cat_smooth": 50.0, "min_data_per_group": 200})   # today's settings as trial 0
    study.optimize(lambda t: objective(t, train), n_trials=N_TRIALS)

    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    print(f"{len(study.trials)} trials, {pruned} pruned")
    print(f"trial 0 (current settings): cv log loss {study.trials[0].value:.4f}")
    best = study.best_trial
    print(f"best trial {best.number}: cv log loss {best.value:.4f}  AUC {best.user_attrs['auc']:.4f}")
    for key, value in best.params.items():
        print(f"  {key:<20} {value:.4g}" if isinstance(value, float) else f"  {key:<20} {value}")

    with open(PARAMS_FILE, "w") as f:
        json.dump(BASE_PARAMS | best.params, f, indent=2)
    model = train_tuned(train, valid)
    report("tuned LightGBM, valid", valid["default"], model.predict_proba(xy(valid)[0])[:, 1])


if __name__ == "__main__":
    main()
```

How the pieces fit:

- `objective` samples eight parameters, runs `cv_lightgbm` on the four time folds and returns the
  mean log loss. It stores the AUC and the trees per fold as **user attributes**, so you can inspect
  them later without recomputing.
- `report_fold` is the pruning hook. After each fold, `cv_lightgbm` calls it with the running mean
  loss; `trial.report` records it as an intermediate value, and if `trial.should_prune()` says the
  trial is worse than the median of earlier trials at the same fold, raising `TrialPruned` stops it.
- The `MedianPruner` waits for 8 complete trials before pruning anything (`n_startup_trials`) and
  never prunes on the first fold (`n_warmup_steps=1`), because one quarter is too noisy to judge.
- `enqueue_trial` makes trial 0 the hand-picked settings from module 3, so the study reports how
  much tuning actually gained.
- `train_tuned` is the function every later module calls: it reads `best_params.json` and trains
  the model, early-stopped on the validation window, or with a fixed number of trees when no
  validation set is given. Its `features` argument lets module 6 train a variant without one column.

A note on versions: Optuna's ready-made LightGBM and XGBoost callbacks now live in the separate
`optuna-integration` package; the old `optuna.integration.lightgbm` import path has been deprecated
since Optuna 4.9 and is due to be removed in 6.0. This script uses only the core API (`report`, `should_prune`, `TrialPruned`), which works
with any library and needs nothing extra.

## Run it

```bash title="terminal"
python tune.py
```

It runs 40 trials of four folds each, a few minutes on a laptop.

```text title="output"
40 trials, 6 pruned
trial 0 (current settings): cv log loss 0.2049
best trial 32: cv log loss 0.2019  AUC 0.8237
  learning_rate        0.03534
  num_leaves           4
  min_child_samples    116
  subsample            0.6679
  colsample_bytree     0.5248
  reg_lambda           0.0307
  cat_smooth           106
  min_data_per_group   34
tuned LightGBM, valid  AUC 0.8256  PR-AUC 0.3973  log loss 0.1988  Brier 0.0535
```

## Read the study

The best trial lowered cross-validated log loss from 0.2049 to 0.2019. The parameters tell a
coherent story that matches everything you have seen:

- **Four leaves per tree.** Very small trees, close to depth 2, consistent with mostly additive risk
  and one pairwise interaction.
- **A lower learning rate**, 0.035, with more trees.
- **Large leaves**, at least 116 loans each, and heavy row and column sampling.
- **More smoothing of categories**, `cat_smooth` 106, with a small minimum group size: smooth the
  statistics strongly rather than forbid small groups.

Then the important step: the tuned model is trained on all of 2022 to 2023 and scored on the
validation window, which played no part in the search. Log loss goes from 0.1998 with the module 3
settings to **0.1988**, and AUC from 0.821 to **0.826**. The gain is real but modest, which is
typical: most of the improvement in this project came from understanding the data (the leak, the
split, the branch column), not from the search. CatBoost's 0.1990 is now matched.

## Tuning pitfalls

- **Over-tuning.** With enough trials, some setting will look better by luck. Keep the trial count
  in proportion to the data and confirm on a hold-out, as here.
- **Tuning on the test window.** Never. It is opened once, in module 6.
- **Ranges that bind.** If the best value sits at the edge of a range, widen it and search again.
  Here `num_leaves` hit its lower bound of 4, which says "smaller trees are fine"; trying 2 or 3 is a
  reasonable follow-up.
- **Unreproducible studies.** Seed the sampler (`TPESampler(seed=0)`) and the model. For long
  studies, give `create_study` a `storage` such as `sqlite:///tune.db` so you can resume and inspect
  them with the Optuna dashboard.

### Key takeaways

- Optuna's define-by-run objective samples parameters with `trial.suggest_*` and returns a score.
- Search scale-type parameters on a log scale; let early stopping choose the number of trees.
- Report per fold and prune with the MedianPruner to spend time on promising trials.
- Start the study from your current settings, and confirm the winner on data the search never saw.
