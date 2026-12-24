---
title: "Batch scoring and the model card"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Score the test window exactly once and interpret a drop caused by drift"
  - "Package the model with its feature list, categories, threshold and metrics, and score new applications from a CSV with schema checks and reason codes"
  - "Generate a model card that states intended use, performance by segment and known limitations"
resources:
  - title: "Model Cards for Model Reporting"
    url: "https://arxiv.org/abs/1810.03993"
    type: paper
    source: "Mitchell et al., FAT* 2019"
    note: "The original proposal: intended use, evaluation by group, and caveats in a short document beside the model."
  - title: "lightgbm.LGBMClassifier"
    url: "https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html"
    type: documentation
    source: "LightGBM"
    note: "predict(pred_contrib=True) returns per-feature contributions plus the expected value in the last column."
exercises:
  - title: "Feed it bad input"
    prompt: |
      Score the first five new applications after setting the first one's branch_id to B999, a
      branch opened after training. Then try a file in which credit_score has been renamed fico.
      What does score_frame do in each case, and is that the behaviour you want?
    hint: "Load the bundle with joblib.load(MODEL_PATH) and call score_frame directly; catch ValueError."
    solution: |
      ```python title="bad_input.py"
      import joblib
      import pandas as pd

      from score import MODEL_PATH, score_frame

      bundle = joblib.load(MODEL_PATH)
      new = pd.read_csv("data/new_applications.csv").head(5)
      new.loc[0, "branch_id"] = "B999"                        # a branch opened after training
      print(score_frame(new, bundle)[["application_id", "default_probability", "decision"]].to_string(index=False))
      try:
          score_frame(new.rename(columns={"credit_score": "fico"}), bundle)
      except ValueError as e:
          print("refused:", e)
      ```

      ```text title="output"
      warning: 1 rows have a branch_id the model never saw; treated as missing
       application_id  default_probability decision
              1000000               0.0123  approve
              1000001               0.2352    refer
              1000002               0.0993  approve
              1000003               0.0112  approve
              1000004               0.0072  approve
      refused: input is missing columns: ['credit_score']
      ```

      An unseen branch is scored as a missing category, with a warning, which is reasonable: the
      rest of the application still carries most of the signal. A missing column stops the whole
      batch, which is also right: silently scoring without the credit score would produce confident
      nonsense. In production, log both events and alert when unseen categories grow.
quiz:
  - question: "Test AUC is 0.802 against 0.826 on validation, and 8.9% of test loans defaulted against 7.3% predicted. What is the most likely cause?"
    options:
      - "Credit conditions worsened after training, so the model under-predicts risk in the new period"
      - "The model was tuned on the test window"
      - "LightGBM is non-deterministic"
    answer: 0
    explanation: "The generator raised risk in the last half year. Ranking also weakens because the shock is not captured by any feature. This is what monitoring the gap between predicted and observed default is for."
  - question: "Why does prepare() rebuild every categorical column with the training categories?"
    options:
      - "Category codes must mean the same thing at scoring as in training; a new file read alone would number its categories differently"
      - "To make the file smaller"
      - "LightGBM cannot read strings"
    answer: 0
    explanation: "pandas assigns codes from the categories present in each file. Fixing the category list from training keeps branch B004 as the same code, and turns unseen values into missing."
  - question: "Which belongs in a model card?"
    options:
      - "Intended use, data periods, test metrics, results by segment, and known limitations such as drift and sensitive features"
      - "Only the AUC"
      - "The training data itself"
    answer: 0
    explanation: "A model card tells the next reader what the model is for, how well it works and for whom, and where it should not be trusted."
---

The model is tuned, calibrated, explained and checked by segment. Two things remain before anyone
can use it: an honest final score, and a package that others can run without your notebook and
understand without you. This lesson opens the test window, builds one versioned bundle, scores new
applications in batch with reason codes, and writes the model card.

## Write score.py

One file does both jobs. Run without arguments, it trains the final model, scores the test window,
saves the bundle and writes the model card. Run with an input and output CSV, it loads the bundle
and scores new applications.

```python title="score.py"
"""Train the final CreditLens model, test it once, save one bundle, score new applications in batch."""
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from calibrate import decision_threshold
from data import CATEGORICAL, FEATURES, NUMERIC, load, split_by_time, xy
from fairness import add_segments, segment_report
from metrics import evaluate
from tune import train_tuned

MODEL_PATH = Path("model") / "creditlens.joblib"
VERSION = "1.0.0"


def build_bundle():
    train, valid, test = split_by_time(load())
    model = train_tuned(train, valid)
    p_test = model.predict_proba(xy(test)[0])[:, 1]       # the one and only look at the test window
    threshold = decision_threshold()
    bundle = {
        "model": model, "version": VERSION, "built_on": date.today().isoformat(),
        "features": FEATURES, "numeric": NUMERIC,
        "categories": {c: list(train[c].cat.categories) for c in CATEGORICAL},
        "threshold": threshold, "trees": model.best_iteration_,
        "periods": {"train": "2022-01 to 2023-12", "valid": "2024-01 to 2024-06", "test": "2024-07 to 2024-12"},
        "test_metrics": evaluate(test["default"], p_test),
        "test_rates": {"observed": float(test["default"].mean()), "predicted": float(p_test.mean()),
                       "approval": float((p_test < threshold).mean())},
        "segments": segment_report(add_segments(test), p_test, "age_band", threshold),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def prepare(df, bundle):
    """Check the columns and rebuild the exact dtypes the model was trained with."""
    missing = [c for c in bundle["features"] if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing columns: {missing}")
    X = df[bundle["features"]].copy()
    for c in bundle["numeric"]:
        X[c] = pd.to_numeric(X[c], errors="raise")
    for c, cats in bundle["categories"].items():
        unseen = ~X[c].isin(cats) & X[c].notna()
        if unseen.any():
            print(f"warning: {unseen.sum()} rows have a {c} the model never saw; treated as missing")
        X[c] = pd.Categorical(X[c], categories=cats)
    return X


def score_frame(df, bundle, reasons=3):
    model = bundle["model"]
    X = prepare(df, bundle)
    p = model.predict_proba(X)[:, 1]
    contrib = model.predict(X, pred_contrib=True)[:, :-1]  # LightGBM's own TreeSHAP; last column is the base
    top = np.argsort(-contrib, axis=1)[:, :reasons]
    out = pd.DataFrame({"application_id": df["application_id"], "default_probability": p.round(4),
                        "decision": np.where(p < bundle["threshold"], "approve", "refer")})
    for k in range(reasons):
        out[f"reason_{k + 1}"] = [bundle["features"][j] if contrib[i, j] > 0 else ""
                                  for i, j in enumerate(top[:, k])]
    out["model_version"] = bundle["version"]
    return out


def write_model_card(bundle, path="MODEL_CARD.md"):
    m, r = bundle["test_metrics"], bundle["test_rates"]
    seg = bundle["segments"]
    seg_lines = "\n".join(
        f"| {s} | {row.loans:,.0f} | {row.default_rate:.1%} | {row.predicted:.1%} | {row.auc:.3f} | "
        f"{row.approval_rate:.1%} | {row.approval_ratio:.2f} |" for s, row in seg.iterrows())
    text = f"""# Model card: CreditLens default-risk model v{bundle['version']}

## Model details
- LightGBM gradient-boosted trees, {bundle['trees']} trees, tuned with Optuna on time-ordered folds.
- Output: probability that a funded personal loan defaults. Built {bundle['built_on']}.

## Intended use
- Ranks and prices applications for personal loans of 1,000 to 40,000; loans scoring at or above
  {bundle['threshold']:.3f} are referred to an underwriter, never declined automatically.
- Not for other products, business lending or applicants outside the regions in the training data.

## Data
- Synthetic loans generated by make_data.py. Train {bundle['periods']['train']},
  validation {bundle['periods']['valid']}, test {bundle['periods']['test']} (scored once).
- {len(bundle['features'])} features; recovery_amount is excluded because it is known only after default.

## Performance on the test window
| AUC | PR-AUC | log loss | Brier | observed default rate | mean predicted | approval rate |
|---|---|---|---|---|---|---|
| {m['auc']:.3f} | {m['pr_auc']:.3f} | {m['log_loss']:.4f} | {m['brier']:.4f} | {r['observed']:.1%} | {r['predicted']:.1%} | {r['approval']:.1%} |

## Segments (test window, by age band)
| age band | loans | default rate | mean predicted | AUC | approval rate | approval ratio |
|---|---|---|---|---|---|---|
{seg_lines}

## Limitations and risks
- In the test window {r['observed']:.1%} of loans defaulted against {r['predicted']:.1%} predicted: credit
  conditions worsened after training. Track this gap monthly and retrain or recalibrate when it grows.
- Age is a feature. Check with your legal team whether that is allowed for your product and market.
- branch_id carries location; review it for proxy discrimination before use.
"""
    Path(path).write_text(text)


def main():
    if len(sys.argv) == 3:                                 # python score.py input.csv output.csv
        bundle = joblib.load(MODEL_PATH)
        scores = score_frame(pd.read_csv(sys.argv[1]), bundle)
        scores.to_csv(sys.argv[2], index=False)
        print(f"scored {len(scores):,} applications: {(scores.decision == 'approve').mean():.1%} approve")
        return
    bundle = build_bundle()
    m = bundle["test_metrics"]
    print(f"saved {MODEL_PATH} ({bundle['trees']} trees)")
    print(f"test: AUC {m['auc']:.4f}  log loss {m['log_loss']:.4f}  observed {bundle['test_rates']['observed']:.1%}"
          f"  predicted {bundle['test_rates']['predicted']:.1%}")
    write_model_card(bundle)
    print("wrote MODEL_CARD.md")


if __name__ == "__main__":
    main()
```

## The bundle

A model file alone is not enough to score correctly. The bundle saved with `joblib` holds
everything scoring depends on:

- the fitted LightGBM model and the number of trees it kept;
- the feature list in order, which numeric columns there are, and the **category list** of every
  categorical column from training;
- the decision threshold, a version number and the build date;
- the data periods, the test metrics and the segment table, which the model card reads.

The categories matter more than they look. pandas numbers categories in the order it finds them in
each file, so a new CSV read on its own would give branch B004 a different code from training, and
the model would silently use the wrong branch effect. `prepare` rebuilds each categorical column
with the training category list; a value not on the list becomes missing, with a warning. It also
refuses input with missing columns and converts numeric columns strictly, so a stray text value
fails loudly instead of becoming garbage.

Use `joblib` (or pickle) files only from sources you trust: loading one can run arbitrary code. For
sharing across teams or languages, LightGBM can also save the booster as text with
`model.booster_.save_model("model.txt")`, which holds no code, and you would then store the
categories and threshold beside it in JSON.

## Reason codes in batch

`score_frame` computes reason codes for every row with LightGBM's own TreeSHAP,
`model.predict(X, pred_contrib=True)`. It returns one contribution per feature plus the expected
value in the last column, the same numbers as the SHAP library in the previous module, without the
extra dependency. The three largest positive contributions become `reason_1` to `reason_3`. In a
real system you would map them through the allow-list of customer-facing reasons discussed in the
SHAP lesson.

## Build and test once

```bash title="terminal"
python score.py
```

```text title="output"
saved model/creditlens.joblib (636 trees)
test: AUC 0.8017  log loss 0.2426  observed 8.9%  predicted 7.3%
wrote MODEL_CARD.md
```

This is the only time the test window is used, and the result is sobering. Validation AUC was 0.826;
test AUC is 0.802. Log loss rose from 0.199 to 0.243. And 8.9% of test loans defaulted against 7.3%
predicted.

Nothing in the pipeline is broken. The generator worsened credit conditions in the second half of
2024, and no feature records that shift, so the model trained on 2022 and 2023 cannot know about
it. Its probabilities are too low across the board, and ranking suffers a little because the shock
does not hit every loan in proportion to its predicted risk. This is the most common way a good
model degrades in production, and you have just measured it before launch rather than after.

What to do about it is a business decision with a few standard options: recalibrate the intercept
on the most recent months (a one-parameter fix for a level shift), retrain on a window that
includes the new period once enough outcomes are known, or add macroeconomic features. Whatever you
choose, the gap between predicted and observed default rates should be on a monitoring dashboard,
by month and by segment.

## Score new applications

```bash title="terminal"
python score.py data/new_applications.csv scores.csv
head -4 scores.csv
```

```text title="output"
scored 2,000 applications: 89.6% approve
application_id,default_probability,decision,reason_1,reason_2,reason_3,model_version
1000000,0.0123,approve,loan_amount,delinquencies_2y,employment_years,1.0.0
1000001,0.2352,refer,credit_score,interest_rate,income,1.0.0
1000002,0.0993,approve,income,branch_id,credit_score,1.0.0
```

Each row carries its probability, the decision, three reasons and the model version, so any score
can be traced back to the bundle that made it. Batch scoring like this, a scheduled job that reads
a file or a table and writes one back, covers most credit, churn and fraud-review uses. For
real-time decisions, the same `score_frame` function sits behind a small web service; the bundle and
the checks do not change.

## The model card

`write_model_card` fills a template from the bundle, so the card can never disagree with the model
it describes. Here is the generated `MODEL_CARD.md`:

```text title="MODEL_CARD.md"
# Model card: CreditLens default-risk model v1.0.0

## Model details
- LightGBM gradient-boosted trees, 636 trees, tuned with Optuna on time-ordered folds.
- Output: probability that a funded personal loan defaults. Built 2026-12-23.

## Intended use
- Ranks and prices applications for personal loans of 1,000 to 40,000; loans scoring at or above
  0.167 are referred to an underwriter, never declined automatically.
- Not for other products, business lending or applicants outside the regions in the training data.

## Data
- Synthetic loans generated by make_data.py. Train 2022-01 to 2023-12,
  validation 2024-01 to 2024-06, test 2024-07 to 2024-12 (scored once).
- 16 features; recovery_amount is excluded because it is known only after default.

## Performance on the test window
| AUC | PR-AUC | log loss | Brier | observed default rate | mean predicted | approval rate |
|---|---|---|---|---|---|---|
| 0.802 | 0.398 | 0.2426 | 0.0668 | 8.9% | 7.3% | 89.2% |

## Segments (test window, by age band)
| age band | loans | default rate | mean predicted | AUC | approval rate | approval ratio |
|---|---|---|---|---|---|---|
| 21-29 | 1,115 | 14.4% | 12.2% | 0.800 | 79.7% | 0.86 |
| 30-44 | 3,053 | 8.3% | 6.8% | 0.801 | 90.3% | 0.98 |
| 45-59 | 2,184 | 7.2% | 5.8% | 0.788 | 92.2% | 1.00 |
| 60+ | 395 | 8.1% | 6.1% | 0.772 | 91.4% | 0.99 |

## Limitations and risks
- In the test window 8.9% of loans defaulted against 7.3% predicted: credit
  conditions worsened after training. Track this gap monthly and retrain or recalibrate when it grows.
- Age is a feature. Check with your legal team whether that is allowed for your product and market.
- branch_id carries location; review it for proxy discrimination before use.
```

The card follows the structure proposed by Mitchell and colleagues: what the model is, what it is
for and not for, what data it saw, how it performs overall and **by group**, and where it should not
be trusted. The segment table shows the drift hits every age band, and the young band's approval
ratio stays at 0.86, as on validation. A reader who never saw this course can decide from this page
whether the model fits their use.

## What you have built

Your `creditlens` folder now holds a complete tabular ML project: data with a documented leak, an
out-of-time split, baselines, boosting from scratch, three libraries compared fairly, a leak-free
categorical encoding, time-ordered cross-validation, an Optuna study, a calibration check and a
cost-based threshold, SHAP explanations and reason codes, a segment report, a versioned bundle, a
batch scorer and a model card. The capstone asks you to do it again on a dataset you did not
generate.

### Key takeaways

- Open the test window once, at the end, and report what it shows, including drift.
- Ship a bundle: model, feature list, training categories, threshold, version and metrics.
- Validate input at scoring time: missing columns stop the batch; unseen categories warn and become missing.
- Generate the model card from the bundle so it always matches the model it describes.
