---
title: "What machine learning is, and what it is not"
type: concept
estimatedMinutes: 40
objectives:
  - "Explain supervised learning in terms of features, a target and a model that maps one to the other"
  - "Tell classification from regression, and both from problems that are not machine learning problems at all"
  - "Describe the workflow this course follows: frame, explore, prepare, evaluate, improve, ship"
resources:
  - title: "scikit-learn: Getting started"
    url: "https://scikit-learn.org/stable/getting_started.html"
    type: documentation
    source: "scikit-learn"
    note: "The estimator, fit and predict ideas in one page."
  - title: "Rules of Machine Learning"
    url: "https://developers.google.com/machine-learning/guides/rules-of-ml"
    type: article
    source: "Google for Developers"
    note: "Practical advice from people who ship models. Read rules 1 to 5 now and the rest after module 6."
exercises:
  - title: "Frame three problems"
    prompt: |
      For each problem below, write the target, two features you would use, whether it is
      classification or regression, and one reason the data could mislead a model.

      1. A bank wants to know which loan applications will default.
      2. A café wants to know how many croissants to bake each morning.
      3. A school wants to "find students who need help".
    hint: "The third one is not framed yet. Decide what 'needs help' means as something you can measure in past data."
    solution: |
      1. Target: defaulted within 12 months (yes/no), classification. Features: income,
         existing debt. Risk: you only see outcomes for loans that were approved, so the
         model never learns from applicants who were turned down.
      2. Target: croissants sold that day, regression. Features: weekday, weather
         forecast. Risk: on days you sold out, sales understate demand.
      3. One framing: target is "failed a course this term" (yes/no), classification.
         Features: attendance so far, marks on the first two assignments. Risk: the label
         depends on teachers' grading, which differs between classes.
quiz:
  - question: "A model predicts next month's electricity bill in dollars. What kind of problem is this?"
    options:
      - "Classification"
      - "Regression"
      - "Clustering"
    answer: 1
    explanation: "The target is a number on a continuous scale, so it is regression. Classification predicts one of a fixed set of labels."
  - question: "Which of these is the best reason NOT to use machine learning?"
    options:
      - "The data has a few missing values"
      - "The rule is known exactly and fits in a few lines of code, like computing sales tax"
      - "The target is a yes/no label"
    answer: 1
    explanation: "If you can write the rule down, write the rule. Machine learning earns its keep when the pattern is real but too messy to write by hand."
videos:
  - youtubeId: "Gv9_4yMHFhI"
    title: "A Gentle Introduction to Machine Learning"
    channel: "StatQuest with Josh Starmer"
  - youtubeId: "EuBBz3bI-aA"
    title: "Machine Learning Fundamentals: Bias and Variance"
    channel: "StatQuest with Josh Starmer"
---

Machine learning is a way of writing a program by showing it examples instead of
spelling out the rules. You collect past cases where you know the answer, give them to
an algorithm, and it produces a function that gives answers for new cases. In this
course you will do exactly that for one business problem, predicting which customers of
a subscription service are about to cancel, and you will do it carefully enough that the
result can be trusted.

## Features, target and model

Every supervised learning problem has the same three parts.

- **Features** are what you know at the moment you need a prediction. For a customer
  that might be how many months they have been with you, their contract type, and how
  many times they called support.
- **The target** is what you want to predict, which you only learn later. Here it is
  whether the customer cancelled in the following month.
- **The model** is a function that maps features to a prediction. Training means
  choosing that function, from a family of possible functions, so that it matches the
  examples you have.

In scikit-learn, which this course uses throughout, features are a table called `X`
with one row per example and one column per feature, and the target is a column called
`y`. Every model has the same two methods: `fit(X, y)` learns from examples, and
`predict(X)` gives answers for new rows. Once you know that pattern you can use any of
the dozens of models in the library.

## Classification and regression

When the target is one of a fixed set of labels (churn or stay, spam or not, cat, dog or
bird) the problem is **classification**. When the target is a number on a scale (price,
temperature, days until delivery) it is **regression**. Most models come in both
flavours, and most of what you learn in this course carries over. We focus on binary
classification because it is the most common problem in business data science and
because it forces you to think about mistakes: a missed churner and a wrongly flagged
loyal customer cost different amounts.

There are other kinds of machine learning. In unsupervised learning there is no target,
and the goal is to find structure such as groups of similar customers. In reinforcement
learning an agent learns from rewards. Both are useful, but supervised learning is where
most production models live, and it is the foundation for the rest.

## Learning is not memorising

A model that remembers every training example perfectly is useless if it fails on new
customers. What you want is **generalisation**: good predictions on data the model has
never seen. Two forces pull against each other here. A model that is too simple misses
real patterns and is wrong everywhere (underfitting). A model that is too flexible fits
the noise in its training data and does badly on new data (overfitting). Much of
practical machine learning is about finding the right point between the two, and about
measuring generalisation honestly. That is why module 3 spends a whole lesson on
splitting data before any model is compared with another.

## When machine learning is the wrong tool

Before you train anything, ask three questions.

1. **Can you write the rule?** If the logic is known (a discount applies after 12
   months), code it. A model can only approximate a rule you already have.
2. **Do you have examples with answers?** You need past cases where the target is
   known, and enough of them. For a yes/no problem, a few hundred examples of the rarer
   class is a sensible minimum.
3. **Will a prediction change a decision?** A churn score is only worth building if
   someone will act on it, for example by sending an offer. If nothing changes, the
   model is a report, not a product.

The churn problem passes all three. The pattern is real but messy, the company knows
who cancelled in the past, and the marketing team has a retention offer it can send.

## The workflow you will follow

Each module of this course adds one stage of a workflow that professional data
scientists use, and each stage ends with a file in your project, ChurnGuard.

1. **Frame** the problem and build a baseline (module 1).
2. **Explore and prepare** the data with pandas and a preprocessing pipeline (module 2).
3. **Evaluate** honestly with held-out data, cross-validation and the right metrics
   (module 3).
4. **Compare** model families: linear models, random forests and gradient boosting
   (module 4).
5. **Improve** with hyperparameter search and feature engineering, without leaking
   information from the future (module 5).
6. **Explain and ship**: understand what drives predictions, choose a decision threshold
   from business costs, save the model and score new customers (module 6).

The order matters. Teams that jump straight to stage 5 often end up with an impressive
number that does not survive contact with real data. A plain model, measured honestly,
beats a fancy one measured badly.

## A word on the data

You will work with a synthetic data set of 5,000 customers that you generate yourself in
the next lesson. It behaves like real churn data: about a third of customers leave,
some values are missing, and some patterns are non-linear. Because you can read the
script that made it, you can check whether your model found the real effects. When you
finish the course, the capstone asks you to repeat the whole workflow on a public data
set where nobody knows the true answer.
