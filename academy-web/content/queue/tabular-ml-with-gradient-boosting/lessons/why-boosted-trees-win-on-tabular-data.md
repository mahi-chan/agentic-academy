---
title: "Why boosted trees win on tabular data"
type: concept
estimatedMinutes: 40
objectives:
  - "Explain which properties of tabular data favour tree ensembles over linear models and neural networks"
  - "Describe where boosted trees struggle, such as extrapolation and very small data"
  - "Place XGBoost, LightGBM, CatBoost and tabular foundation models on today's map of tools"
resources:
  - title: "Why do tree-based models still outperform deep learning on tabular data?"
    url: "https://arxiv.org/abs/2207.08815"
    type: paper
    source: "Grinsztajn, Oyallon and Varoquaux, NeurIPS 2022 Datasets and Benchmarks"
    note: "The benchmark behind this lesson, with the three inductive biases that favour trees."
  - title: "Accurate predictions on small data with a tabular foundation model"
    url: "https://pubmed.ncbi.nlm.nih.gov/39780007/"
    type: paper
    source: "Nature, January 2025"
    note: "TabPFN, a pretrained model for small tables, reported to beat earlier methods on datasets up to 10,000 samples."
videos:
  - youtubeId: "5zieUWCg9eI"
    title: "NeurIPS Chats — Gaël Varoquax: Why Does XGBoost beat Deep Learning on tabular data?"
    channel: "Zeta Alpha"
    note: "One of the paper's authors explains the findings in conversation."
exercises:
  - title: "A step and a bump"
    prompt: |
      Make 20,000 rows with two uniform features. The true log-odds jump by 3 when x0 passes 0.8 and
      rise by 2 when x1 lies between 0.3 and 0.5. Train logistic regression and
      HistGradientBoostingClassifier on the first 15,000 rows and compare test AUC. Before you run
      it, predict which model wins and by how much.
    hint: "Logistic regression can only draw one straight boundary in log-odds; a bump needs two thresholds."
    solution: |
      ```python title="step_and_bump.py"
      import numpy as np
      from sklearn.ensemble import HistGradientBoostingClassifier
      from sklearn.linear_model import LogisticRegression
      from sklearn.metrics import roc_auc_score

      rng = np.random.default_rng(0)
      X = rng.uniform(0, 1, (20_000, 2))
      logit = -2 + 3 * (X[:, 0] > 0.8) + 2 * ((X[:, 1] > 0.3) & (X[:, 1] < 0.5))   # a step and a bump
      y = rng.random(20_000) < 1 / (1 + np.exp(-logit))
      X_tr, X_te, y_tr, y_te = X[:15_000], X[15_000:], y[:15_000], y[15_000:]
      for name, model in [("logistic", LogisticRegression()), ("boosted trees", HistGradientBoostingClassifier())]:
          p = model.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
          print(f"{name:<14} AUC {roc_auc_score(y_te, p):.3f}")
      ```

      ```text title="output"
      logistic       AUC 0.719
      boosted trees  AUC 0.810
      ```

      Logistic regression gets the step roughly right with a slope but cannot represent the bump at
      all: a value of x1 in the middle is riskier than values on either side. Trees find both with
      three splits. Real tables are full of such shapes: a credit-card limit that is nearly used up,
      an age band, a product code that behaves differently from its neighbours.
quiz:
  - question: "Why do decision trees not need features to be scaled or log-transformed?"
    options:
      - "A split only asks whether a value is above a threshold, so any order-preserving transform gives the same splits"
      - "Trees scale every feature to the range 0 to 1 internally"
      - "Trees only use the rank of the target"
    answer: 0
    explanation: "Splits depend only on the order of values. Taking a log of income changes no split, which is one reason trees cope well with skewed, mixed-unit columns."
  - question: "A model trained on loans up to 40,000 is asked to score a 90,000 loan. What does a boosted tree model predict?"
    options:
      - "It extrapolates the trend it saw, so risk keeps rising with the amount"
      - "The same as for the largest loans it saw, because every tree puts 90,000 in its last bin"
      - "It refuses to predict"
    answer: 1
    explanation: "Trees are piecewise constant. Beyond the training range every split sends the value to the same side, so the prediction flattens. That is a strength against outliers and a weakness under drift."
---

Most data that businesses decide with is a table: one row per loan, customer, claim or shipment,
and columns of mixed types such as amounts, counts, dates, codes and flags. For that kind of data
in 2026, the first model a strong practitioner reaches for is still not a neural network or a large
language model. It is a gradient-boosted tree ensemble: XGBoost, LightGBM or CatBoost. This lesson
explains why, where that default breaks, and what you will build in this course.

You already know the basics from the scikit-learn foundations course: train-test splits, pipelines,
metrics and a first `HistGradientBoostingClassifier`. Here we go a level deeper. You will write
boosting yourself, use the three main libraries with their current APIs, handle categorical
features without leaking the target, tune with Optuna, calibrate, explain with SHAP, check fairness
by segment and ship a batch scorer with a model card.

## What makes tabular data different

Images and text have structure that neural networks exploit: nearby pixels are related, word order
matters, and the same pattern can appear anywhere. A table has none of that. Column 7 has no
special relationship with column 8, and shuffling the columns changes nothing. Instead, tabular
data tends to have these properties:

- **Mixed units and skewed distributions.** Income in currency, age in years, utilisation as a
  share, counts of late payments. Many columns have long tails.
- **Irregular functions.** Risk often changes in steps: a borrower who uses more than 80% of their
  card limit is much riskier than one at 70%, and there is no smooth curve in between.
- **Uninformative columns.** Real tables carry many features that add little, and a model must not
  be distracted by them.
- **Missing values that mean something.** An empty "years employed" field is itself a signal.
- **Categorical columns with many levels.** Branch codes, product codes, postcodes.
- **Moderate size.** Thousands to a few million rows, not billions.

## Why trees fit those properties

A decision tree asks one question per node: is this column above a threshold, or is this category
in a set? That single design choice explains most of the advantage.

Splits depend only on the order of values, so scaling, log transforms and outliers barely matter.
A threshold is exactly the shape of a step in risk. A tree simply never splits on a column that
does not help, so useless features cost little. Missing values can be sent down whichever branch
works best, which libraries learn automatically. And a deeper tree builds interactions: a split on
home ownership followed by a split on debt-to-income captures "renters with high debt" without
anyone writing that feature by hand.

A single tree is unstable and coarse, though. Random forests average many deep trees grown in
parallel, which reduces variance. Boosting does something different: it grows small trees in
sequence, and each new tree corrects the errors the ensemble still makes. With a small learning
rate and a few hundred trees, the sum becomes a smooth, accurate function built from simple steps.
You will write that algorithm yourself in module 2.

## What the evidence says

In 2022 Grinsztajn, Oyallon and Varoquaux compared tree ensembles and deep models on a benchmark of
tabular datasets of medium size, around ten thousand training rows, with careful tuning for every
model. Tree-based models stayed ahead, and the authors traced the gap to inductive biases. Their
experiments suggest a good tabular learner must be robust to uninformative features, must respect
the orientation of the data (each column means something on its own, so rotating the feature space
destroys information), and must be able to learn irregular functions. Trees do all three by
construction. A neural network can be pushed towards them, but has to fight its own smoothness.

The field keeps moving. **Tabular foundation models** are networks pretrained on millions of
synthetic tables that predict for a new table in one forward pass. TabPFN, published in Nature in
January 2025, is reported to outperform earlier methods on datasets with up to 10,000 samples.
They are worth trying as a baseline on small tables. For larger tables, fast batch scoring, mature
explanations and the controls that regulated industries need, boosted trees remain the workhorse,
and that is what this course teaches.

## Where boosted trees struggle

Knowing the weak spots is part of using the tool well.

- **Extrapolation.** Trees are piecewise constant. Beyond the range seen in training, the
  prediction goes flat. If income levels or prices drift upwards, the model will not follow. You
  will see a version of this in the final module, where defaults rise after training.
- **Smooth, simple relationships.** A purely linear effect needs many splits to approximate. When
  the truth is close to linear, logistic regression can match a boosted model with far fewer
  parameters. On the CreditLens data you will find logistic regression is a strong baseline, and the
  boosted models win by a modest but real margin.
- **Very small data.** With a few hundred rows, a well-regularised linear model or a tabular
  foundation model may do better.
- **Raw unstructured inputs.** Text, images and audio belong to neural networks. A common pattern is
  to turn them into embeddings or scores first and feed those to the boosted model as columns.

## The three libraries and scikit-learn

All three major libraries implement the same idea with different engineering choices, which
module 3 compares on the same data.

| Library | From | Signature ideas | Version used here |
|---|---|---|---|
| XGBoost | Tianqi Chen and the DMLC community | second-order objective, regularised leaves, `hist` method | 3.5 |
| LightGBM | Microsoft | histogram bins, leaf-wise growth, fast native categoricals | 4.7 |
| CatBoost | Yandex | ordered target statistics for categories, symmetric trees | 1.2 |
| scikit-learn HGB | scikit-learn | the same histogram method in the standard API | 1.10 |

Which one wins depends on the data more than on the brand. On CreditLens, the categorical branch
column turns out to decide the ranking, which is a lesson in itself.

## The project: CreditLens

You will build **CreditLens**, a model that estimates the probability that a personal loan
defaults. The data comes from a script with a fixed seed: 40,000 loans over three years, 16
features including a branch code with 400 levels, missing values, a deliberate leak, and a
worsening of credit conditions in the final half year. Because the generator is known, you can
check whether explanations recover the true effects, which is rarely possible with real data.

Every module adds to the same folder:

1. Data, an out-of-time split, metrics and baselines.
2. Boosting from scratch, then the effect of learning rate, depth and early stopping.
3. XGBoost, LightGBM and CatBoost, and the right way to encode 400 branches.
4. Cross-validation over time and tuning with Optuna.
5. Class weights, calibration, a cost-based threshold, and SHAP explanations.
6. Fairness checks by segment, a batch scorer and a model card.

## Probabilities, not just rankings

In lending, the number itself matters. A probability of default feeds expected loss, pricing and
the approve-or-refer decision. So this course judges models on four numbers: **AUC** for how well
they rank, **PR-AUC** for how well they find the rare defaults, **log loss** for the quality of the
probabilities, and the **Brier score**, the mean squared error of the probabilities. Log loss is
also what boosting minimises, which makes it the natural metric for early stopping and tuning.

### Key takeaways

- Tabular data has mixed units, step-like effects, useless columns, informative missing values and
  many-level categories. Tree splits handle all of these naturally.
- Boosting adds small trees in sequence, each correcting the current errors; it is the strongest
  general-purpose method for medium-sized tables.
- Trees cannot extrapolate, and strong linear baselines are often close behind. Always measure.
- Judge risk models on probabilities as well as ranking: log loss and Brier beside AUC.
