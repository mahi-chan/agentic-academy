---
title: "Explaining what the model learned"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Measure which inputs matter with permutation importance on held-out data"
  - "Relate global importance to coefficients and to the true rule behind the data"
  - "Explain a model to non-specialists without claiming causes it cannot show"
resources:
  - title: "Permutation feature importance"
    url: "https://scikit-learn.org/stable/modules/permutation_importance.html"
    type: documentation
    source: "scikit-learn"
    note: "How it works, and why it beats impurity-based importance for trees."
  - title: "Interpretable Machine Learning"
    url: "https://christophm.github.io/interpretable-ml-book/"
    type: course
    source: "Christoph Molnar"
    note: "Free book covering permutation importance, partial dependence and SHAP."
exercises:
  - title: "Draw partial dependence for tenure"
    prompt: |
      Use `PartialDependenceDisplay.from_estimator(model, X_test, ["tenure_months"])` on
      the fitted logistic-plus-features pipeline and save the plot. Describe its shape in
      one sentence and say which engineered feature causes it.
    hint: "Import from sklearn.inspection, then call `plt.savefig('pd_tenure.png')`."
    solution: |
      ```python
      import matplotlib.pyplot as plt
      from sklearn.inspection import PartialDependenceDisplay
      PartialDependenceDisplay.from_estimator(model, X_test, ["tenure_months"])
      plt.savefig("pd_tenure.png", dpi=120)
      ```
      The curve drops sharply at six months and then declines steadily. The step comes
      from `is_new_customer`, which is computed from tenure inside the pipeline, so the
      plot shows the combined effect of both, exactly the shape you found in module 2.
quiz:
  - question: "Permutation importance shuffles one column in the test set and measures the drop in score. Why use the test set rather than the training set?"
    options:
      - "It is faster"
      - "On training data an overfitted model can look as if it relies on noise columns; held-out data shows what helps on new customers"
      - "The training set has missing values"
    answer: 1
    explanation: "Importance on training data reflects what the model memorised. On held-out data it reflects what generalises."
  - question: "monthly_charges has near-zero permutation importance. Does that prove price does not affect churn?"
    options:
      - "Yes"
      - "No: its information may be shared with correlated columns such as internet type, and importance measures the model's use of a column, not cause"
      - "Yes, if the model is accurate"
    answer: 1
    explanation: "When columns are correlated, shuffling one leaves the information available through the others. And no importance measure turns association into causation."
videos:
  - youtubeId: "VUvShOEFdQo"
    title: "13.4.2 Feature Permutation Importance (L13: Feature Selection)"
    channel: "Sebastian Raschka"
---

A churn score only changes behaviour if people trust it, and they trust what they can
understand. The marketing team will ask which customers are flagged and why, and a
compliance reviewer may ask whether the model uses anything it should not. In this
lesson you measure what drives ChurnGuard's predictions and check it against the rule
that generated the data.

## Global and local explanations

A **global** explanation describes the model as a whole: which inputs matter most and
how predictions change as an input changes. A **local** explanation describes one
prediction: why this customer got 0.83. You need both. Global views check that the model
learned sensible things; local views support individual decisions. This lesson focuses
on global tools built into scikit-learn and points to SHAP for local ones.

## Permutation importance

The idea is simple. Take the held-out test set, shuffle one column so that its link to
the target is broken, and measure how much the score drops. A big drop means the model
relied on that column. Because it works on the raw input columns, it treats a one-hot
encoded category as one input, and it works for any model, linear or tree.

```python title="explain.py"
"""Milestone 6a: which inputs drive the model's predictions?"""
import pandas as pd
from sklearn.inspection import permutation_importance

from evaluate import split
from prepare import make_logistic
from tune import with_features

X_train, X_test, y_train, y_test = split()
model = with_features(make_logistic()).fit(X_train, y_train)

result = permutation_importance(
    model, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=42
)
importance = pd.DataFrame({
    "column": X_test.columns,
    "drop_in_ap": result.importances_mean,
    "std": result.importances_std,
}).sort_values("drop_in_ap", ascending=False)
print(importance.to_string(index=False, float_format="%.4f"))

coefs = pd.Series(
    model.named_steps["model"].coef_[0],
    index=model.named_steps["prep"].get_feature_names_out(),
).sort_values()
print("\nLargest coefficients (on scaled features):")
print(pd.concat([coefs.head(4), coefs.tail(4)]).round(3).to_string())
```

```text title="output"
          column  drop_in_ap    std
   tenure_months      0.1507 0.0155
        contract      0.1140 0.0117
   support_calls      0.0860 0.0149
        internet      0.0369 0.0100
days_since_login      0.0179 0.0056
  payment_method      0.0145 0.0056
          senior      0.0054 0.0043
    num_products      0.0033 0.0016
 monthly_charges     -0.0002 0.0006

Largest coefficients (on scaled features):
cat__contract_two-year         -1.248
cat__internet_none             -0.636
num__tenure_months             -0.551
cat__payment_method_card       -0.425
num__fiber_with_many_calls      0.294
num__days_since_login           0.298
num__is_new_customer            0.322
cat__contract_month-to-month    0.845
```

## Check it against the truth

Because you generated the data, you can compare with the real rule in `make_data.py`.
Tenure (with its early-months jump), contract type and support calls (with the fiber
interaction) are the three biggest terms in the true logit, and they are the top three
here. E-check payment and seniors have smaller true effects and land lower. That match
is the best evidence so far that ChurnGuard learned the real pattern rather than noise.

Two results deserve a second look. `monthly_charges` is in the true rule with a small
effect, yet its importance is zero. Charges are largely determined by internet type and
number of products, so when you shuffle charges the model still gets most of that
information from `internet`. Permutation importance measures what the *model* needs, and
correlated columns share credit. Second, `num_products` is not in the true rule at all,
and the model gives it almost nothing, which is the right answer.

On real data you have no `make_data.py`. There, compare importance with what domain
experts expect. Agreement builds trust; a surprise is either a discovery or a bug, and
leakage is the most common bug.

## How a single input moves the prediction

**Partial dependence** shows the average prediction as one input varies while the others
keep their values. The exercise draws it for tenure: a sharp step at six months, then a
slow decline. It makes the effect of `is_new_customer` visible to anyone, no statistics
needed.

For local explanations of individual customers, the `shap` library computes how much
each input pushed one prediction up or down from the average. For a linear model the
contributions are just coefficient times scaled value, so you can compute them yourself
from the table above.

## Importance for trees, and a trap to avoid

Tree ensembles in scikit-learn also offer `feature_importances_`, computed from how much
each column reduced impurity during training. It is free to compute, but it is measured
on training data and it favours columns with many distinct values, such as identifiers
or continuous measurements, even when they carry no real signal. Permutation importance
on held-out data does not have either problem, which is why the course uses it for every
model. If you ever see a customer id or a timestamp near the top of an impurity ranking,
check it with permutation importance before you believe it.

## Explaining without overclaiming

When you present ChurnGuard, say "customers on month-to-month contracts are flagged more
often" rather than "month-to-month contracts cause churn". The model finds patterns that
predict; it cannot tell you what would happen if you changed a customer's contract. If
the business wants to know whether moving people to annual plans keeps them, that is a
question for an experiment, such as an A/B test of an upgrade offer. Being precise about
this is what makes your other claims credible.
