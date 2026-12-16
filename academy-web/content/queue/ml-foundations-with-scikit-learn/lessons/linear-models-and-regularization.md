---
title: "Linear models and regularisation"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Explain how logistic regression turns a weighted sum of features into a probability"
  - "Read coefficients on scaled and one-hot features, and know what they do and do not mean"
  - "Use regularisation strength to trade fit for simplicity, and see its effect on coefficients and scores"
resources:
  - title: "Linear Models: Logistic regression"
    url: "https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression"
    type: documentation
    source: "scikit-learn"
    note: "Solvers, penalties and the maths, including the alpha parameter."
  - title: "Common pitfalls in the interpretation of coefficients of linear models"
    url: "https://scikit-learn.org/stable/auto_examples/inspection/plot_linear_model_coefficient_interpretation.html"
    type: documentation
    source: "scikit-learn"
    note: "Why scale and correlated features change what coefficients mean."
exercises:
  - title: "Sweep the regularisation strength"
    prompt: |
      For alpha in 0.01, 1, 20, 200 and 2000, fit `build_pipeline(make_logistic(alpha))`
      on the training set. Print the cross-validated average precision and the sum of the
      absolute coefficients. Where does the score start to fall?
    hint: "The fitted coefficients are in `pipe.named_steps['model'].coef_[0]`."
    solution: |
      ```python
      import numpy as np
      for alpha in [0.01, 1, 20, 200, 2000]:
          pipe = build_pipeline(make_logistic(alpha))
          ap = cv_report(pipe, X_train, y_train)["average_precision"][0]
          coef = pipe.fit(X_train, y_train).named_steps["model"].coef_[0]
          print(alpha, round(ap, 3), round(np.abs(coef).sum(), 2))
      ```
      Average precision stays at 0.660 from alpha 0.01 to 20 while the total size of the
      coefficients shrinks from 6.4 to 4.8. It drops to 0.653 at 200 and 0.636 at 2000,
      where the coefficients are squeezed to 0.9. With 4,000 rows and 16 columns the
      model barely overfits, so strong regularisation only costs; on wide data with few
      rows the curve would rise before it falls.
quiz:
  - question: "The coefficient for contract_two-year is -1.17 on the log-odds scale. Roughly what does that mean?"
    options:
      - "Two-year customers churn 1.17% less"
      - "Holding the other columns fixed, a two-year contract multiplies the odds of churn by about e^-1.17 ≈ 0.31 compared with the reference"
      - "Two-year contracts cause churn to fall"
    answer: 1
    explanation: "Logistic coefficients are changes in log-odds. Exponentiate to get an odds ratio. And it is an association in this data, not proof of cause."
  - question: "In scikit-learn 1.10, what does increasing alpha in LogisticRegression do?"
    options:
      - "Makes the model more flexible"
      - "Strengthens the penalty on large coefficients, giving a simpler model"
      - "Changes the solver"
    answer: 1
    explanation: "alpha is the penalty strength (alpha = 1 / C in older versions). Larger alpha shrinks coefficients towards zero."
videos:
  - youtubeId: "yIYKR4sgzI8"
    title: "StatQuest: Logistic Regression"
    channel: "StatQuest with Josh Starmer"
  - youtubeId: "Xm2C_gTAl8c"
    title: "Ridge vs Lasso Regression, Visualized!!!"
    channel: "StatQuest with Josh Starmer"
---

Logistic regression is the workhorse of tabular classification. It trains in a second,
rarely breaks, gives calibrated probabilities and can be explained to a manager in five
minutes. On ChurnGuard it is also, so far, the best model you have. This lesson shows
how it works, how to read it, and how regularisation keeps it from fitting noise.

## From weighted sum to probability

For each customer the model computes a score:

`z = b + w1 × tenure + w2 × support_calls + … + w16 × payment_e-check`

and turns it into a probability with the logistic function, `p = 1 / (1 + e^-z)`, which
squashes any number into the range 0 to 1. Training finds the weights `w` and the
intercept `b` that make the observed churn as likely as possible. The score `z` is the
**log-odds** of churn, so each weight says how much the log-odds rise when that feature
rises by one unit, with the others held fixed.

## Read the coefficients

Fit the pipeline and line the coefficients up with their names:

```python title="coefficients.py"
import pandas as pd
from evaluate import split
from prepare import build_pipeline, make_logistic

X_train, X_test, y_train, y_test = split()
pipe = build_pipeline(make_logistic()).fit(X_train, y_train)
coefs = pd.Series(
    pipe.named_steps["model"].coef_[0],
    index=pipe.named_steps["prep"].get_feature_names_out(),
).sort_values()
print(coefs.round(3).to_string())
```

```text title="output (abridged)"
cat__contract_two-year              -1.173
num__tenure_months                  -0.719
cat__internet_none                  -0.645
cat__payment_method_card            -0.412
...
num__days_since_login                0.302
num__support_calls                   0.465
cat__contract_month-to-month         0.785
```

Because numeric columns were standardised, their weights are per standard deviation:
one standard deviation more tenure (about 21 months) lowers the log-odds by 0.72. One-hot
weights compare categories with each other, so look at differences: month-to-month sits
almost two log-odds units above two-year. Exponentiate to get odds ratios; e^0.465 ≈ 1.6,
so each extra standard deviation of support calls multiplies the odds of churn by 1.6.

Three cautions. Coefficients describe association in this data, not cause. Correlated
features share credit unpredictably, so a small weight does not mean a column is
useless. And the model can only express straight-line effects in log-odds; it cannot
know that tenure matters most in the first six months unless you tell it, which you will
in module 5.

## What regularisation does

Training without a penalty chooses whatever weights fit the training rows best, even if
that means huge weights that chase noise. **Regularisation** adds a cost for large
weights, so the model only uses a big weight when the data strongly supports it.

- **L2 (ridge)**, the default, adds the sum of squared weights. It shrinks all weights
  smoothly towards zero.
- **L1 (lasso)** adds the sum of absolute weights. It pushes some weights to exactly
  zero, which acts as feature selection. Set `l1_ratio=1` with the `saga` solver.

In scikit-learn 1.10 the strength is `alpha`: bigger means a stronger penalty and a
simpler model. Older versions use `C = 1 / alpha`, where bigger means weaker. The
`make_logistic` helper from module 2 hides this difference.

## See it on ChurnGuard

Sweeping alpha (the exercise below) gives:

| alpha | CV average precision | sum of absolute coefficients |
|-------|----------------------|------------------------------|
| 0.01 | 0.660 | 6.40 |
| 1 | 0.660 | 6.25 |
| 20 | 0.660 | 4.81 |
| 200 | 0.653 | 3.02 |
| 2000 | 0.636 | 0.93 |

With 4,000 rows and only 16 columns, the unpenalised model barely overfits, so the score
is flat until the penalty becomes so strong that it throws away real signal. That is a
useful finding in itself: on this data, the linear model's limit is not overfitting but
its shape. It underfits the early-tenure drop and the fiber interaction you saw in
module 2.

On wide data, with hundreds of columns and few rows, the picture changes: the score
rises as alpha grows, peaks, and then falls. Module 5 shows how to find that peak
automatically with a search instead of a table.

## When a linear model is the right answer

Reach for logistic regression first, always, and keep it as the reference. Prefer it in
production when you need to explain individual decisions, when the data is small, when
features are mostly additive, or when the model has to run somewhere tiny. Move to trees
when the reference leaves signal on the table, which the next lesson tests.
