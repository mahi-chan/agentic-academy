---
title: "Metrics that match the decision"
type: concept
estimatedMinutes: 55
objectives:
  - "Read a confusion matrix and compute precision, recall and F1 from it"
  - "Explain ROC AUC and average precision as threshold-free ranking metrics"
  - "Choose a metric that reflects what a mistake costs the business"
resources:
  - title: "Metrics and scoring: quantifying the quality of predictions"
    url: "https://scikit-learn.org/stable/modules/model_evaluation.html"
    type: documentation
    source: "scikit-learn"
    note: "Every built-in metric, and how to pass one to cross-validation."
  - title: "Classification: ROC and AUC"
    url: "https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc"
    type: course
    source: "Google Machine Learning Crash Course"
    note: "Interactive explanation of the ROC curve."
exercises:
  - title: "Trade precision for recall"
    prompt: |
      Using the fitted logistic pipeline from `evaluate.py`, get churn probabilities for
      the test set with `predict_proba(X_test)[:, 1]`. For thresholds 0.2, 0.3, 0.4, 0.5
      and 0.6, print precision, recall and how many customers would be flagged. Which
      threshold would you choose if the marketing team can call at most 350 customers?
    hint: "`(proba >= t).astype(int)` turns probabilities into decisions at threshold t."
    solution: |
      ```python
      from sklearn.metrics import precision_score, recall_score
      proba = pipe.predict_proba(X_test)[:, 1]
      for t in [0.2, 0.3, 0.4, 0.5, 0.6]:
          pred = (proba >= t).astype(int)
          print(t, round(precision_score(y_test, pred), 3),
                round(recall_score(y_test, pred), 3), pred.sum())
      ```
      At 0.4 the model flags 328 customers with precision 0.585 and recall 0.606, which
      fits the 350-call budget and catches six in ten churners. At 0.5 it flags only 229
      and misses more than half. The model is the same; only the decision rule changed.
quiz:
  - question: "Of 229 customers the model flagged, 144 really churned, and there were 317 churners in total. What are precision and recall?"
    options:
      - "Precision 0.629, recall 0.454"
      - "Precision 0.454, recall 0.629"
      - "Precision 0.742, recall 0.742"
    answer: 0
    explanation: "Precision = 144 / 229 (how many flags were right). Recall = 144 / 317 (how many churners were caught)."
  - question: "Why is average precision often more useful than ROC AUC when positives are rare?"
    options:
      - "It is faster to compute"
      - "It focuses on how clean the top of the ranking is, where decisions are made, while ROC AUC can look good thanks to the many easy negatives"
      - "It does not need probabilities"
    answer: 1
    explanation: "ROC AUC counts all pairs equally. Average precision summarises the precision-recall curve, which reacts strongly to false positives among the highest scores."
  - question: "A model has ROC AUC 0.5. What does that mean?"
    options:
      - "It ranks churners above stayers no better than chance"
      - "It is right half the time at threshold 0.5"
      - "Half the customers churn"
    answer: 0
    explanation: "ROC AUC is the chance that a random churner gets a higher score than a random stayer. 0.5 is a coin toss; 1.0 is a perfect ranking."
videos:
  - youtubeId: "4jRBRDbJemM"
    title: "ROC and AUC, Clearly Explained!"
    channel: "StatQuest with Josh Starmer"
---

Accuracy answers the question "what share of predictions were right?". For churn that
is rarely the question anyone asks. The marketing team wants to know how many of the
customers they contact were really about to leave, and how many leavers they missed.
This lesson gives you the vocabulary for those questions and a way to choose the metric
that matches the decision.

## The confusion matrix

Every yes/no prediction lands in one of four cells.

|                   | predicted stays | predicted churns |
|-------------------|-----------------|------------------|
| **actually stays** | true negative (598)  | false positive (85) |
| **actually churns** | false negative (173) | true positive (144) |

The numbers are from the logistic pipeline on the ChurnGuard test set at the default
threshold of 0.5. Accuracy is (598 + 144) / 1000 = 0.742. The cells tell a more useful
story: the model flagged 229 customers, 144 of them correctly, and missed 173 churners.

## Precision, recall and F1

**Precision** is the share of flagged customers who really churn: 144 / 229 = 0.629. It
matters when acting on a flag costs something, such as a discount or an agent's time.

**Recall** is the share of churners the model catches: 144 / 317 = 0.454. It matters
when a miss is expensive, such as losing a customer worth hundreds a year.

The two pull against each other. Flag everyone and recall is 1.0 while precision drops
to the churn rate; flag only the most certain few and precision is high while recall
collapses. **F1** is the harmonic mean of the two, a single number that is only high when
both are. It is a reasonable default when you have no cost information, but it treats a
false positive and a false negative as equally bad, which is rarely true.

## Thresholds change the trade-off

A classifier really outputs a probability, and `predict` turns it into a decision by
comparing with 0.5. Nothing is special about 0.5. On the ChurnGuard test set, moving the
threshold changes everything that depends on decisions:

| threshold | precision | recall | customers flagged |
|-----------|-----------|--------|-------------------|
| 0.2 | 0.459 | 0.874 | 603 |
| 0.3 | 0.515 | 0.716 | 441 |
| 0.4 | 0.585 | 0.606 | 328 |
| 0.5 | 0.629 | 0.454 | 229 |
| 0.6 | 0.711 | 0.319 | 142 |

Same model, five very different business outcomes. Module 6 picks the threshold from
the cost of an offer and the value of a saved customer. Until then, compare models with
metrics that do not depend on the threshold at all.

## Ranking metrics: ROC AUC and average precision

**ROC AUC** is the probability that a randomly chosen churner gets a higher score than a
randomly chosen stayer. 0.5 is random, 1.0 is perfect. Our model scores 0.80 in
cross-validation. It is easy to explain and insensitive to the churn rate.

**Average precision** (AP) summarises the precision-recall curve: roughly, the average
precision you get as you move down the ranked list catching more churners. Random
ranking scores the churn rate (0.32 here); perfect scores 1.0. Our model scores 0.66.
Because AP focuses on the top of the list, where the marketing team will actually act,
it reacts more to mistakes that matter. It is the main comparison metric for the rest of
the course.

Both need probabilities or scores, not hard predictions. In scikit-learn pass
`scoring="roc_auc"` or `scoring="average_precision"` to cross-validation, or call
`roc_auc_score(y, proba)` and `average_precision_score(y, proba)` yourself.

## Choosing your metric

Write down, before modelling, what each kind of mistake costs. For ChurnGuard:

- A **false positive** sends a 10-dollar retention offer to someone who would have
  stayed.
- A **false negative** misses a customer worth about 120 dollars, of whom the offer would
  have kept around 40%.

Missing a churner costs several times more than a wasted offer, so recall matters more
than precision, and the eventual threshold will be well below 0.5. For comparing models
before that decision, use average precision, with ROC AUC alongside as a sanity check.
In module 6 you turn these costs into a profit function and let scikit-learn choose the
threshold that maximises it.

## Calibration in one paragraph

A model is well calibrated when, among customers it gives 0.3, about 30% churn. Ranking
metrics do not check this. Logistic regression is usually well calibrated; random
forests and boosting often are not. If you will show probabilities to people or plug
them into a cost calculation, check calibration with `CalibrationDisplay` and fix it
with `CalibratedClassifierCV` if needed.
