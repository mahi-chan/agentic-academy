---
title: "Heterogeneous effects and uplift with meta-learners and causal forests"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Define the conditional average treatment effect (CATE) and say when it is worth estimating"
  - "Fit S-, T- and X-learners and a causal forest with EconML's current API"
  - "Evaluate CATE models on held-out data with doubly robust scores when the truth is unknown"
  - "Turn a CATE model into a targeting decision and measure its value against random targeting"
resources:
  - title: "Meta-Learners"
    url: "https://www.pywhy.org/EconML/spec/estimation/metalearners.html"
    type: documentation
    source: "EconML"
    note: "The S-, T-, X- and DR-learner classes and how each combines its models. The online docs are labelled 0.16; the calls used here run unchanged on 0.17."
  - title: "Forest Based Estimators"
    url: "https://www.pywhy.org/EconML/spec/estimation/forest.html"
    type: documentation
    source: "EconML"
    note: "CausalForestDML, the causal forest used here, and how its confidence intervals work."
videos:
  - youtubeId: "YzcOYU-s2t4"
    title: "6.1 - CATE Preliminaries and Outline"
    channel: "Brady Neal - Causal Inference"
    note: "What a conditional effect is and the families of estimators for it."
  - youtubeId: "oZoizsX3bts"
    title: "Susan Athey Guest Talk - Estimating Heterogeneous Treatment Effects"
    channel: "Brady Neal - Causal Inference"
    note: "One of the authors of causal forests on how and why they work."
exercises:
  - title: "Add the DR-learner"
    prompt: |
      EconML's `DRLearner` fits a propensity model and an outcome model, builds doubly robust
      scores like module 3's AIPW, and regresses them on X. Fit it on the training half with gradient
      boosting for all three models and score it on the test half the same way as the others. How
      does it compare with the causal forest?
    hint: "from econml.dr import DRLearner; pass model_propensity, model_regression and model_final."
    solution: |
      ```python
      import numpy as np
      from econml.dr import DRLearner
      from sklearn.ensemble import GradientBoostingClassifier
      from sklearn.model_selection import train_test_split

      from data import load_customers, load_truth, study_population
      from propensity import features
      from uplift import TARGET_SHARE, gbr, top_share_effect

      study = study_population(load_customers()).merge(load_truth(), on="customer_id")
      X = features(study).to_numpy()
      t, y, tau = study["joined"].to_numpy(), study["spend_after"].to_numpy(), study["tau"].to_numpy()
      tr, te = train_test_split(np.arange(len(study)), test_size=0.5, random_state=0)
      dr = DRLearner(model_propensity=GradientBoostingClassifier(random_state=0), model_regression=gbr(),
                     model_final=gbr(), random_state=0)
      dr.fit(y[tr], t[tr], X=X[tr])
      pred = dr.effect(X[te])
      print(f"DR-learner RMSE {np.sqrt(np.mean((pred - tau[te]) ** 2)):.1f}  "
            f"corr {np.corrcoef(pred, tau[te])[0, 1]:.2f}  top {TARGET_SHARE:.0%} true {top_share_effect(pred, tau[te]):.1f}")
      ```

      It prints an RMSE of 44.7, a correlation of 0.48 and a true top-30% effect of 89.8: worse than
      the causal forest on every measure. The DR scores are very noisy for customers with small or
      large propensity scores, and an unregularised boosted final model chases that noise. A
      simpler final model (for example `LassoCV`) or `min_propensity` clipping usually helps. It is a
      good example of why you compare CATE models on held-out data rather than picking one by name.
quiz:
  - question: "Why does the T-learner have the largest error even though it fits two flexible models?"
    options:
      - "Only 2,553 members are available, so the member model is noisier, and the CATE is the difference of two separately noisy fits"
      - "The T-learner ignores the treatment"
      - "Gradient boosting cannot fit spend"
    answer: 0
    explanation: "With unbalanced groups, the T-learner's two models have very different accuracy, and their errors do not cancel. The X-learner was designed to fix this by borrowing from the larger group."
  - question: "In real data you cannot compute 'top 30% true'. How can you still check that targeting by a CATE model works?"
    options:
      - "Look at the model's training loss"
      - "Average doubly robust scores, computed on held-out customers, over the customers the model would target"
      - "Check the model's feature importances"
    answer: 1
    explanation: "DR scores are noisy per customer but unbiased on average, so their mean over a group estimates the group's average effect. That is the 'top 30% DR' column, and it ranks the models the same way the truth does."
  - question: "When is a single ATE enough and a CATE model not worth it?"
    options:
      - "When every customer gets the same decision anyway, such as a programme that will be open to all"
      - "Never; CATE models are always better"
      - "When the sample is large"
    answer: 0
    explanation: "CATE models pay off when the decision differs between units: whom to invite, whom to give a discount. If the decision is the same for everyone, the ATE answers it and is far more precise."
---

## From one effect to many

So far every method gave one number for a population. But Maple Market's simulation gives each
customer their own effect, and in this data the spread is large. Grouping the study population by
quarters of prior visits:

| Prior visits | True average effect |
|---|---|
| 3 to 29 | $97 |
| 30 to 43 | $69 |
| 44 to 60 | $54 |
| 61 or more | $42 |

Occasional shoppers gain more than twice as much as frequent ones. If the marketing team can afford
to send invitations to only 30% of customers, *which* 30% matters a lot. The quantity you need is the
**conditional average treatment effect**:

```text
CATE(x) = E[Y(1) - Y(0) | X = x]
```

the average effect for customers who look like x. In marketing this is called **uplift modelling**:
predicting not who will buy, but whose buying the treatment will change.

CATE estimation needs the same identification assumptions as module 3: no unmeasured confounding and
overlap. It adds a harder statistical problem, because you are estimating a whole function instead of
an average.

## Four learners

**Meta-learners** turn ordinary regression models into CATE estimators:

- **S-learner** ("single"): fit one model of spend on X *and* the treatment, then predict each customer
  with treatment set to 1 and to 0 and take the difference. Simple, but regularised models can shrink
  the treatment's effect towards zero.
- **T-learner** ("two"): fit one model on members and one on non-members; the CATE is the difference of
  their predictions.
- **X-learner:** fit a T-learner, impute each customer's individual effect using the *other* group's
  model, fit models to those imputed effects, and blend the two using the propensity score. It does
  well when one group is much smaller than the other, as here.
- **Causal forest** (`CausalForestDML`): first remove what X predicts about both spend and joining
  (the double machine learning step), then grow a forest whose splits are chosen to separate customers
  with different effects. It comes with confidence intervals per customer.

## uplift.py

```python title="uplift.py"
"""Who gains most from the programme? Meta-learners and a causal forest, checked on held-out customers."""
import warnings

import numpy as np
from econml.dml import CausalForestDML
from econml.metalearners import SLearner, TLearner, XLearner
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split

from data import COVARIATES, load_customers, load_truth, study_population
from propensity import features

warnings.filterwarnings("ignore")
TARGET_SHARE = 0.3   # the marketing team can afford to invite 30% of customers


def gbr():
    return GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0)


def fit_learners(X, t, y):
    learners = {
        "S-learner": SLearner(overall_model=gbr()),
        "T-learner": TLearner(models=gbr()),
        "X-learner": XLearner(models=gbr(), propensity_model=LogisticRegression(max_iter=2000)),
        "causal forest": CausalForestDML(model_y=gbr(),
                                         model_t=GradientBoostingClassifier(random_state=0),
                                         discrete_treatment=True, n_estimators=400,
                                         min_samples_leaf=20, random_state=0),
    }
    for name, est in learners.items():
        est.fit(y, t, X=X)
    return learners


def dr_scores(X_tr, t_tr, y_tr, X_te, t_te, y_te):
    """Doubly robust per-customer effect scores on the test half, from models fitted on the train half."""
    ps = LogisticRegression(max_iter=2000).fit(X_tr, t_tr).predict_proba(X_te)[:, 1].clip(0.01, 0.99)
    mu1 = LinearRegression().fit(X_tr[t_tr == 1], y_tr[t_tr == 1]).predict(X_te)
    mu0 = LinearRegression().fit(X_tr[t_tr == 0], y_tr[t_tr == 0]).predict(X_te)
    return mu1 - mu0 + t_te * (y_te - mu1) / ps - (1 - t_te) * (y_te - mu0) / (1 - ps)


def top_share_effect(pred, values, share=TARGET_SHARE):
    """Average of `values` over the customers with the highest predicted effects."""
    top = np.argsort(-pred)[: int(share * len(pred))]
    return values[top].mean()


def main():
    study = study_population(load_customers()).merge(load_truth(), on="customer_id")
    X = features(study).to_numpy()
    t, y, tau = study["joined"].to_numpy(), study["spend_after"].to_numpy(), study["tau"].to_numpy()
    idx_tr, idx_te = train_test_split(np.arange(len(study)), test_size=0.5, random_state=0)

    learners = fit_learners(X[idx_tr], t[idx_tr], y[idx_tr])
    scores = dr_scores(X[idx_tr], t[idx_tr], y[idx_tr], X[idx_te], t[idx_te], y[idx_te])
    print(f"test customers {len(idx_te):,}; their average true effect {tau[idx_te].mean():.1f}")
    print(f"{'model':<14} {'ATE':>6} {'RMSE vs truth':>14} {'corr':>6} {'top 30% true':>13} {'top 30% DR':>11}")
    for name, est in learners.items():
        pred = est.effect(X[idx_te])
        rmse = np.sqrt(np.mean((pred - tau[idx_te]) ** 2))
        corr = np.corrcoef(pred, tau[idx_te])[0, 1]
        print(f"{name:<14} {pred.mean():6.1f} {rmse:14.1f} {corr:6.2f} "
              f"{top_share_effect(pred, tau[idx_te]):13.1f} {top_share_effect(pred, scores):11.1f}")
    print(f"{'perfect':<14} {'':>6} {'':>14} {'':>6} {top_share_effect(tau[idx_te], tau[idx_te]):13.1f}")

    forest = learners["causal forest"]
    lo, hi = forest.effect_interval(X[idx_te][:3], alpha=0.05)
    for i in range(3):
        c = study.iloc[idx_te[i]]
        print(f"customer {int(c['customer_id'])}: visits {int(c['prior_visits'])}, email {int(c['email_opt_in'])} -> "
              f"{forest.effect(X[idx_te][i:i + 1])[0]:.0f} (95% CI {lo[i]:.0f} to {hi[i]:.0f}), true {c['tau']:.0f}")


if __name__ == "__main__":
    main()
```

- The data is split in half. The models are fitted on the training half and judged only on the test
  half, as with any predictive model.
- `fit_learners` builds the four EconML estimators with the same gradient boosting settings. In
  EconML the call is always `fit(Y, T, X=X)` and predictions come from `effect(X)`.
- `dr_scores` computes AIPW scores for test customers from models fitted on the training half. Each
  score is a noisy but unbiased estimate of that customer's effect.
- `top_share_effect` takes the 30% of customers with the largest predicted effect and averages a
  value over them: the truth (which only a simulation has) or the DR scores (which you always have).

```bash title="terminal"
python uplift.py
```

The run fits several hundred trees and takes under a minute on a laptop.

```text title="output"
test customers 5,553; their average true effect 65.8
model             ATE  RMSE vs truth   corr  top 30% true  top 30% DR
S-learner        65.0           20.6   0.65          88.3        85.3
T-learner        68.0           26.1   0.63          88.0        91.3
X-learner        66.6           20.6   0.72          91.9        90.6
causal forest    67.2           16.6   0.80          94.1        92.4
perfect                                              98.1
customer 9238: visits 31, email 0 -> 70 (95% CI 52 to 87), true 60
customer 24693: visits 42, email 0 -> 65 (95% CI 49 to 81), true 48
customer 6010: visits 53, email 1 -> 74 (95% CI 49 to 98), true 62
```

## Reading the results

All four learners get the **average** right: 65.0 to 68.0 against a true 65.8 for the test
customers. They differ in how well they sort customers.

- The **causal forest** has the lowest error ($16.6 RMSE against the true individual effects) and a
  correlation of 0.80 with them.
- The **X-learner** comes second (0.72), as expected when members are only 23% of the data.
- The **T-learner** is worst. Its member model is fitted on only about 1,300 customers, and the CATE is
  the gap between two models with very different errors.

The **top 30% true** column is what matters for the decision. Inviting the 30% the causal forest
ranks highest would reach customers whose true average effect is $94.1, against $65.8 for a random
30% and $98.1 if you knew every effect exactly. The forest captures most of the possible gain.

The **top 30% DR** column is the same check done the way you would at work, with DR scores in place of
the truth. It ranks the forest and X-learner above the S-learner, matching the truth, and its values are
within a few dollars of the true ones. Averaging DR scores over a group is the key trick for evaluating
uplift models without ground truth; plotting that average for the top 10%, 20%, ... gives an uplift
(or Qini-style) curve.

The last lines show the forest's per-customer intervals. They are wide, $30 or more across, and that is
honest: individual effects are hard to pin down. Use CATE models to rank and group customers, not to
make promises about one person.

## Practical advice

- **Evaluate on held-out data.** A CATE model that fits the training data well can still rank customers
  badly.
- **Prefer models that target the effect directly** (causal forests, DR- and R-learners) when the groups
  are unbalanced or the effect is small next to the noise in spend.
- **Check overlap within segments.** A CATE estimate for customers who almost never join rests on very
  few comparisons.
- **Report the decision value**, not just RMSE: "targeting by the model raises the average effect per
  invitation from $66 to $92" is what a business can act on.
- **Remember the identification.** A causal forest on confounded data is a precise estimate of the
  wrong thing, just like a regression.

### Key takeaways

- The CATE is the average effect for customers with given features; it matters when decisions differ
  between customers.
- S-, T- and X-learners and causal forests all recover the average here, but the causal forest ranks
  customers best (correlation 0.80 with the truth).
- Doubly robust scores on held-out data let you evaluate targeting without knowing true effects.
- Targeting the top 30% by the causal forest reaches customers who gain $94 on average, against $66 at
  random.
