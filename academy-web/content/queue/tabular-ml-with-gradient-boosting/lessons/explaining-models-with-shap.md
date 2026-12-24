---
title: "Explaining models with SHAP"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Explain what a SHAP value is, why TreeSHAP values add up to the model's log-odds, and what the base value means"
  - "Build global importance and dependence summaries from SHAP values and compare them with split gain"
  - "Produce reason codes for one applicant and recognise when an explanation should not be shown to a customer"
resources:
  - title: "SHAP documentation"
    url: "https://shap.readthedocs.io/en/latest/"
    type: documentation
    source: "SHAP"
    note: "Explanation objects, plots and worked notebooks."
  - title: "shap.TreeExplainer"
    url: "https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html"
    type: documentation
    source: "SHAP"
    note: "feature_perturbation options and why LightGBM explanations are in raw log-odds by default."
  - title: "Consistent Individualized Feature Attribution for Tree Ensembles"
    url: "https://arxiv.org/abs/1802.03888"
    type: paper
    source: "Lundberg, Erion and Lee, 2018"
    note: "The exact, fast TreeSHAP algorithm and why split-gain importance can be inconsistent."
videos:
  - youtubeId: "MQ6fFDwjuco"
    title: "SHAP values for beginners | What they mean and their applications"
    channel: "A Data Odyssey"
    note: "A clear first explanation of SHAP values, plots and their uses."
  - youtubeId: "IIgTulcEUFw"
    title: "Lecture 9 - Understanding SHAP | Explainable AI (XAI) | Shapley values | Interpreting black box ML"
    channel: "Vizuara"
    note: "The Shapley value maths behind the library, worked through slowly."
exercises:
  - title: "Find the planted interaction"
    prompt: |
      The generator adds extra risk for renters whose debt-to-income is above 25. Using the SHAP
      values of debt_to_income on the validation window, print the mean SHAP value by home ownership
      (rows) and debt-to-income band 0-15, 15-25, 25-35 and 35-60 (columns). Does the model treat
      renters differently?
    hint: "Group a Series of SHAP values by two arrays: home_ownership and pd.cut of debt_to_income."
    solution: |
      ```python title="dti_interaction.py"
      import pandas as pd

      from data import FEATURES, load, split_by_time, xy
      from explain import shap_values
      from tune import train_tuned

      train, valid, _ = split_by_time(load())
      model = train_tuned(train, valid)
      X_valid, _ = xy(valid)
      ex = shap_values(model, X_valid)
      dti_shap = pd.Series(ex.values[:, FEATURES.index("debt_to_income")])
      band = pd.cut(X_valid["debt_to_income"], [0, 15, 25, 35, 60], include_lowest=True).to_numpy()
      table = dti_shap.groupby([X_valid["home_ownership"].to_numpy(), band], observed=True).mean().unstack()
      print(table.round(3).to_string())
      ```

      ```text title="output"
                (-0.001, 15.0]  (15.0, 25.0]  (25.0, 35.0]  (35.0, 60.0]
      mortgage          -0.081        -0.040         0.061         0.397
      own               -0.075        -0.038         0.056         0.441
      rent              -0.091        -0.050         0.071         0.524
      ```

      Up to a ratio of 35 the three groups look alike. Above 35, renters get +0.52 log-odds against
      about +0.40 to +0.44 for owners: the model has found part of the planted interaction. It is
      weaker than in the generator because the tuned trees have only four leaves and because high
      debt-to-income also comes with large loans, which take part of the credit. SHAP shows what the
      model learned, not the truth, and here you can compare the two.
quiz:
  - question: "For the CreditLens LightGBM model, SHAP values add up to what?"
    options:
      - "The model's raw output in log-odds, minus the base value"
      - "The predicted probability"
      - "The observed default rate"
    answer: 0
    explanation: "TreeSHAP explains the raw margin by default. base value + sum of SHAP values = log-odds; apply the sigmoid to get the probability. The script checks this to 1e-14."
  - question: "The base value is -3.20 log-odds, about 3.9%, but the default rate is 7.3%. Why?"
    options:
      - "The base value is the average of the log-odds, and averaging log-odds is not the same as averaging probabilities"
      - "The model is badly calibrated"
      - "SHAP drops the riskiest loans"
    answer: 0
    explanation: "Most loans have low log-odds and a few have high ones. The sigmoid of the mean log-odds is below the mean probability, by Jensen's inequality."
  - question: "The top reason for a referral is branch_id. Should that reason be shown to the applicant?"
    options:
      - "No; a location code is not something the applicant can act on, and it may stand in for protected characteristics, so it needs a policy review first"
      - "Yes, every SHAP reason should be shown as it is"
      - "Yes, because SHAP values are causal"
    answer: 0
    explanation: "Reason codes have to be meaningful and lawful. A strong location effect is a warning to check for proxy discrimination, which the next lesson does."
---

A credit model is used by underwriters, audited by risk teams and supervised by regulators, and in
many markets a lender must tell a refused applicant the main reasons. A model that cannot explain
itself does not get deployed. SHAP is the standard tool for boosted trees: exact, fast, and with
both global and per-applicant views. This lesson computes SHAP values for CreditLens, checks them
against the generator's truth, and turns them into reason codes.

## What a SHAP value is

Shapley values come from cooperative game theory: how to split a team's payout fairly among its
players. Here the players are features and the payout is one prediction. A feature's SHAP value is
its average contribution to the prediction, over all orders in which features could be "revealed"
to the model, starting from the average prediction. Three properties make them useful:

- **Local accuracy.** For each loan, the base value plus the SHAP values of all features equals the
  model's output exactly.
- **Consistency.** If a model changes so a feature matters more, its SHAP value does not go down.
  Split-gain importance does not guarantee this.
- **Missingness.** A feature that does not affect the output gets zero.

Computing Shapley values in general is exponential in the number of features. For trees, Lundberg
and colleagues found an exact algorithm, **TreeSHAP**, that runs in polynomial time by walking the
trees. With no background data, `shap.TreeExplainer` uses the "tree path dependent" method, which
uses the training counts stored in each node as the reference distribution.

For a LightGBM classifier, SHAP explains the **raw output in log-odds**, not the probability. That
is the natural scale: contributions add up in log-odds and only become a probability at the end.

## Write explain.py

```python title="explain.py"
"""Explain the tuned loan model with SHAP: what drives risk overall, and why one applicant was declined."""
import numpy as np
import pandas as pd
import shap

from calibrate import decision_threshold
from data import FEATURES, load, split_by_time, xy
from tune import train_tuned


def shap_values(model, X):
    """Exact TreeSHAP values in log-odds, one column per feature, plus the model's base value."""
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X)
    return explanation


def global_importance(explanation):
    return (pd.DataFrame(np.abs(explanation.values), columns=explanation.feature_names)
            .mean().sort_values(ascending=False))


def reason_codes(explanation, row, top=4):
    """The features that pushed one applicant's risk up the most, with their values."""
    contrib = pd.Series(explanation.values[row], index=explanation.feature_names)
    data = pd.Series(explanation.data[row], index=explanation.feature_names)
    up = contrib.sort_values(ascending=False).head(top)
    return [(name, data[name], value) for name, value in up.items() if value > 0]


def main():
    train, valid, _ = split_by_time(load())
    model = train_tuned(train, valid)
    X_valid, y_valid = xy(valid)
    ex = shap_values(model, X_valid)

    # Additivity: base value + sum of SHAP values = the model's raw log-odds output
    raw = model.predict_proba(X_valid, raw_score=True)
    gap = np.abs(ex.base_values + ex.values.sum(axis=1) - raw).max()
    print(f"base value {ex.base_values[0]:.3f} log-odds  (= {1 / (1 + np.exp(-ex.base_values[0])):.1%})"
          f"  max additivity gap {gap:.1e}")

    print("mean |SHAP| (log-odds), top 8:")
    print(global_importance(ex).head(8).round(3).to_string())

    gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    print("rank by split gain, top 8:", ", ".join(gain.sort_values(ascending=False).index[:8]))

    util = pd.cut(X_valid["credit_utilisation"], [0, 0.5, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
    col = FEATURES.index("credit_utilisation")
    print("mean SHAP of credit_utilisation by its value:")
    print(pd.Series(ex.values[:, col]).groupby(util.to_numpy(), observed=True).mean().round(3).to_string())

    p = model.predict_proba(X_valid)[:, 1]
    row = int(np.flatnonzero(p >= decision_threshold())[0])
    print(f"applicant {valid['application_id'].iloc[row]}: predicted default {p[row]:.1%}, referred. Main reasons:")
    for name, value, contribution in reason_codes(ex, row):
        print(f"  {name:<20} {value!s:<12} +{contribution:.2f} log-odds")


if __name__ == "__main__":
    main()
```

The script does five things: computes the SHAP values on the validation window, checks that they
add up, ranks features globally, examines the shape of one effect, and explains one referred
applicant.

```bash title="terminal"
python explain.py
```

```text title="output"
base value -3.203 log-odds  (= 3.9%)  max additivity gap 2.1e-14
mean |SHAP| (log-odds), top 8:
loan_amount         0.440
credit_score        0.382
income              0.275
branch_id           0.196
interest_rate       0.188
age                 0.183
delinquencies_2y    0.151
employment_years    0.148
rank by split gain, top 8: credit_score, interest_rate, credit_utilisation, loan_amount, age, branch_id, income, delinquencies_2y
mean SHAP of credit_utilisation by its value:
(-0.001, 0.5]   -0.095
(0.5, 0.7]      -0.017
(0.7, 0.8]       0.037
(0.8, 0.9]       1.176
(0.9, 1.0]       1.192
applicant 26548: predicted default 24.8%, referred. Main reasons:
  credit_score         594          +1.40 log-odds
  branch_id            B004         +0.73 log-odds
  interest_rate        19.01        +0.45 log-odds
  credit_utilisation   0.781        +0.05 log-odds
```

## Additivity and the base value

The largest gap between base value plus SHAP sum and the model's raw score is 2e-14, rounding error.
That is the local-accuracy property, and checking it is a good habit: if it fails, you are
explaining a different output than the one you score with.

The base value is -3.20 log-odds, which is 3.9% as a probability, while the training default rate
is 7.3%.
Nothing is wrong. The base value is the **average log-odds**, and averaging log-odds is not
averaging probabilities: a few very risky loans pull the mean probability up much more than the
mean log-odds. Explain contributions in log-odds, and convert only the final total.

## Global importance

Mean absolute SHAP value measures how much each feature moves predictions on average.
`loan_amount` and `income` rank high together: the generator's risk depends on the loan-to-income
ratio, and the trees build that ratio from both columns. `credit_score` and `interest_rate` share
credit too, because the rate was set from the score. When features carry overlapping information,
SHAP splits the credit between them, so the importance of one says little on its own. Read
correlated features as a group.

Split-gain importance, LightGBM's default `feature_importance`, ranks differently. It puts
`credit_utilisation` third, while SHAP ranks it outside the top eight. Gain measures how much a
feature helped fit the training data; SHAP measures how much it moves predictions. Utilisation
gives a huge loss reduction for the few loans above 0.8 and almost nothing for the rest, so its
mean SHAP is modest. Neither is wrong, but they answer different questions, and gain can be
inconsistent between models. Report SHAP.

## Dependence: did the model find the step?

The generator adds 1.4 log-odds when utilisation passes 0.8. Grouping SHAP values of
`credit_utilisation` by its value shows exactly that shape: about zero up to 0.8, then +1.18 above.
The model recovered both the location and most of the size of a step that no feature engineering
told it about. This is the strongest case for trees on tabular data, and SHAP is how you see it.

The plot version is one line once matplotlib is installed: `shap.plots.scatter(ex[:, "credit_utilisation"])`
for one feature, or `shap.plots.beeswarm(ex)` for a global summary with every loan as a dot.

## Local explanations and reason codes

For applicant 26548, predicted at 24.8% and referred, the features that pushed risk up most are a
credit score of 594 (+1.40 log-odds), branch B004 (+0.73) and an interest rate of 19% (+0.45).
`reason_codes` simply sorts that row's SHAP values and keeps the positive ones. The same idea, using
LightGBM's own `pred_contrib=True`, gives reason codes for a whole batch in the final module.

Two cautions before such reasons reach a customer.

- **Not every driver is a reason.** "Your branch" is not something an applicant can change, and a
  location effect can stand in for neighbourhood demographics. Many lenders keep a list of features
  that may appear in customer-facing reasons and map them to plain wording ("credit score below the
  range we approve"). The next lesson checks whether the location and age effects are fair.
- **SHAP is not causal.** It explains the model's arithmetic. Raising the credit score would lower
  this model's prediction, but whether it would lower the applicant's real risk is a different
  question. Interest rate is a good example: the model uses it, yet raising someone's rate would make
  them riskier, not safer.

## Pitfalls

- **Explaining the wrong output.** Probabilities and log-odds give different SHAP values. Pick one,
  state it, and check additivity.
- **Explaining on training data only.** Explain the data the model will score, such as a recent
  window, to see the effects that matter now.
- **Interventional versus path-dependent.** Passing background data switches TreeExplainer to the
  interventional method, which breaks feature dependence differently. Results can change for
  correlated features; say which you used.

### Key takeaways

- SHAP values add up, per loan, from the base value to the model's log-odds; always check it.
- Mean |SHAP| ranks features by how much they move predictions; correlated features share credit.
- Dependence summaries show the shapes the model learned, such as the utilisation step at 0.8.
- Reason codes come from one row's SHAP values, filtered by what may be shown to customers.
