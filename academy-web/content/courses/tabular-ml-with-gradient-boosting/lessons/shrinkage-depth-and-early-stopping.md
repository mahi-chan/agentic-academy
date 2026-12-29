---
title: "Shrinkage, depth and early stopping"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Explain the trade-off between learning rate and number of trees, and pick both with early stopping"
  - "Relate tree depth to the order of interactions a boosted model can learn"
  - "Use row subsampling and leaf constraints to reduce overfitting"
resources:
  - title: "Parameters Tuning"
    url: "https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html"
    type: documentation
    source: "LightGBM"
    note: "The official checklist for over-fitting: fewer leaves, more data per leaf, bagging, feature sampling and regularisation."
exercises:
  - title: "Overfit on purpose"
    prompt: |
      Train the from-scratch booster with learning rate 0.3, depth 8, min_samples_leaf 5 and l2 0 for
      300 trees, without early stopping. Print the validation log loss after 10, 50 and 300 trees,
      and the training log loss at the end. What happened?
    hint: "Use model.decision_function(X_train) with log_loss from boost.py for the training loss."
    solution: |
      ```python title="overfit.py"
      from boost import GradientBoostedTrees, log_loss
      from data import load, split_by_time, to_matrix

      train, valid, _ = split_by_time(load())
      X_train, y_train = to_matrix(train), train["default"].to_numpy()
      X_valid, y_valid = to_matrix(valid), valid["default"].to_numpy()
      model = GradientBoostedTrees(n_trees=300, learning_rate=0.3, max_depth=8, min_samples_leaf=5, l2=0.0)
      model.fit(X_train, y_train, X_valid, y_valid)
      for m in (10, 50, 300):
          print(f"after {m:>3} trees: valid log loss {model.valid_loss_[m - 1]:.4f}")
      print(f"train log loss {log_loss(y_train, model.decision_function(X_train)):.4f}")
      ```

      ```text title="output"
      after  10 trees: valid log loss 0.2197
      after  50 trees: valid log loss 0.2477
      after 300 trees: valid log loss 0.4278
      train log loss 0.0004
      ```

      The training loss is almost zero: the model has memorised every loan. Validation loss is
      worse than the base rate's 0.258 after 300 trees. Deep trees with tiny leaves and no L2 make
      huge, confident steps on a handful of rows. Small leaves, no regularisation and a high
      learning rate are the three ingredients of this failure.
quiz:
  - question: "You halve the learning rate. What usually happens to the best number of trees and to the best validation loss?"
    options:
      - "Roughly twice as many trees are needed, and the best loss is the same or slightly better"
      - "Half as many trees are needed"
      - "The number of trees stays the same and the loss doubles"
    answer: 0
    explanation: "Each tree contributes half as much, so more are needed. Smaller steps are a form of regularisation, which is why the best loss often improves a little."
  - question: "A boosted model uses trees of depth 1 (stumps). What kind of model is it?"
    options:
      - "An additive model: a sum of one-feature step functions, with no interactions"
      - "A linear model"
      - "A model with all pairwise interactions"
    answer: 0
    explanation: "Each stump splits on one feature, so the sum is a function of each feature separately. Depth 2 allows pairwise interactions, depth d up to d-way ones."
  - question: "Why is the validation score of a model early-stopped on that same validation set slightly optimistic?"
    options:
      - "The stopping round was chosen to minimise that set's loss, so the set has been used for a decision"
      - "Early stopping uses the test set"
      - "Early stopping removes the worst rows"
    answer: 0
    explanation: "Any choice made by looking at a dataset, even the number of trees, makes its score a little better than a fresh set would show. Module 4 fixes this with an inner stopping set."
---

The booster you wrote has five settings that matter: the learning rate, the number of trees, tree
depth, minimum leaf size and row subsampling. Every library has more, but these five explain most
of what tuning does. In this lesson you run controlled experiments with your own code, so each
effect is visible, and you add early stopping so the number of trees picks itself.

## Write experiments.py

The script trains the from-scratch booster with up to 1,500 trees and stops 50 rounds after the
best validation loss. Each line reports where the best round was and how good it was.

```python title="experiments.py"
"""How learning rate, depth and row sampling change the from-scratch booster, with early stopping."""
from boost import GradientBoostedTrees
from data import load, split_by_time, to_matrix


def run(X_train, y_train, X_valid, y_valid, **params):
    model = GradientBoostedTrees(n_trees=1500, **params)
    model.fit(X_train, y_train, X_valid, y_valid, early_stopping_rounds=50)
    best = min(model.valid_loss_)
    print(f"  {str(params):<58} best round {model.best_iteration_:>4}  valid log loss {best:.4f}")
    return model


def main():
    train, valid, _ = split_by_time(load())
    X_train, y_train = to_matrix(train), train["default"].to_numpy()
    X_valid, y_valid = to_matrix(valid), valid["default"].to_numpy()

    print("learning rate (depth 3):")
    for lr in (0.3, 0.1, 0.03):
        run(X_train, y_train, X_valid, y_valid, learning_rate=lr, max_depth=3)
    print("tree depth (learning rate 0.1):")
    for depth in (1, 2, 5, 8):
        run(X_train, y_train, X_valid, y_valid, learning_rate=0.1, max_depth=depth)
    print("row subsampling (learning rate 0.1, depth 3):")
    run(X_train, y_train, X_valid, y_valid, learning_rate=0.1, max_depth=3, subsample=0.5)


if __name__ == "__main__":
    main()
```

```bash title="terminal"
python experiments.py
```

It takes a few minutes, mostly for the slow, small-step runs.

```text title="output"
learning rate (depth 3):
  {'learning_rate': 0.3, 'max_depth': 3}                     best round   67  valid log loss 0.2012
  {'learning_rate': 0.1, 'max_depth': 3}                     best round  132  valid log loss 0.2000
  {'learning_rate': 0.03, 'max_depth': 3}                    best round  558  valid log loss 0.1998
tree depth (learning rate 0.1):
  {'learning_rate': 0.1, 'max_depth': 1}                     best round  741  valid log loss 0.1999
  {'learning_rate': 0.1, 'max_depth': 2}                     best round  351  valid log loss 0.1994
  {'learning_rate': 0.1, 'max_depth': 5}                     best round   75  valid log loss 0.2013
  {'learning_rate': 0.1, 'max_depth': 8}                     best round   66  valid log loss 0.2026
row subsampling (learning rate 0.1, depth 3):
  {'learning_rate': 0.1, 'max_depth': 3, 'subsample': 0.5}   best round  273  valid log loss 0.1984
```

## Learning rate and the number of trees

The learning rate and the number of trees are two halves of one decision. At 0.3 the best model
needs 67 trees, at 0.1 it needs 132, at 0.03 it needs 558: roughly inverse to the rate. The best
loss improves a little as the rate falls, from 0.2012 to 0.1998, because small steps let later
trees correct earlier ones gently instead of overshooting. The price is time: 558 trees take eight
times longer to train and to score than 67.

The practical rule follows directly: **never tune the number of trees by hand.** Fix the learning
rate (0.05 to 0.1 while you experiment, lower for the final model if you can afford it), set a large
maximum, and let early stopping choose the count.

## Depth is the order of interactions

A tree of depth 1, a stump, splits on one feature. A sum of stumps is therefore an **additive
model**: one step function per feature, added up, with no interactions at all. Depth 2 allows
effects of pairs of features, such as renters with high debt-to-income; depth d allows up to d-way
interactions.

The results are revealing. Stumps reach 0.1999, almost as good as depth 3. That tells you the
CreditLens risk is mostly additive in log-odds, which is true: the generator in the previous
lesson adds up separate effects plus one interaction. Depth 2 is best at 0.1994, consistent with
that single pairwise term. Deeper trees fit faster (75 and 66 rounds) but end worse, at 0.2013 and
0.2026: they spend capacity on spurious high-order interactions found in noise.

Real data often behaves the same way. Before assuming you need deep trees, try depth 2 to 4. In
LightGBM, which grows trees leaf by leaf, the equivalent knob is `num_leaves`; a depth-3 tree has
at most 8 leaves.

## Leaf size and L2

Two constraints keep each leaf honest. `min_samples_leaf` (LightGBM's `min_child_samples`) stops a
tree from carving out leaves of a few loans, and `l2` shrinks the Newton step in leaves with little
evidence. With a 7% default rate, a leaf of 20 loans holds one or two defaulters, which is far too
little to estimate a risk. The exercise removes both constraints and shows what happens: the
training loss falls to almost zero while validation loss becomes worse than predicting the base
rate.

## Subsampling

Training each tree on a random half of the rows gave the best result of all, 0.1984 at 273 rounds.
Subsampling makes trees less correlated with each other and stops any single unusual loan from
steering many trees in a row. It needs more rounds, because each tree sees less data. The libraries
add **column subsampling** as well (`colsample_bytree` in XGBoost and LightGBM), which helps when
several features carry overlapping information, like `credit_score` and `interest_rate` here.

## How early stopping works, and its catch

Early stopping watches the validation loss after every tree and remembers the best round. When a
set number of rounds (the "patience", 50 here) passes without a new best, it stops and rolls the
model back to the best round. In the libraries this is `early_stopping_rounds` in XGBoost and
CatBoost and the `early_stopping` callback in LightGBM.

Two practical points:

- **Patience should grow as the learning rate falls.** At 0.03 the loss improves very slowly, and a
  patience of 10 could stop on a flat stretch long before the real minimum.
- **The stopping set has been used.** Because the stopping round was chosen to minimise the
  validation loss, the validation loss of that model is a little optimistic. When the same set is
  also used to compare models and tune parameters, the optimism adds up. Module 4 moves early
  stopping to a separate slice of the training data so the scored fold stays clean.

## A sensible starting point

For a new tabular problem with tens of thousands of rows, this is a reasonable first setting, and
the one module 3 uses for all three libraries:

| Setting | Start at |
|---|---|
| learning rate | 0.05 |
| maximum trees | 2,000 to 3,000, with early stopping and patience 100 |
| depth or leaves | depth 4, or 15 leaves in LightGBM |
| minimum leaf size | 50 rows, or `min_child_weight` 5 |
| row and column subsampling | 0.8 each |
| L2 | 1.0 |

Module 4 then tunes around it, with cross-validation that cannot fool you.

### Key takeaways

- Learning rate and number of trees trade off: fix the rate and let early stopping pick the count.
- Depth sets the order of interactions; CreditLens is mostly additive, so shallow trees do best.
- Small leaves with no L2 memorise the training set; keep leaves large enough to hold several positives.
- Row and column subsampling decorrelate trees and usually help.
- A model early-stopped on a set scores slightly too well on it; keep a clean set for judging.
