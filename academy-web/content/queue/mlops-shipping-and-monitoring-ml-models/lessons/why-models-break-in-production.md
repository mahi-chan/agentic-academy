---
title: "Why models break in production"
type: concept
estimatedMinutes: 35
objectives:
  - "Explain why a model that scores well in a notebook can fail quietly once it serves real traffic"
  - "Tell data drift, concept drift and training-serving skew apart"
  - "Describe the loop of train, ship, watch and retrain that the rest of the course builds"
resources:
  - title: "Hidden Technical Debt in Machine Learning Systems"
    url: "https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems"
    type: paper
    source: "NeurIPS 2015"
    note: "The classic paper on why the model is the smallest part of a production ML system."
  - title: "Rules of Machine Learning"
    url: "https://developers.google.com/machine-learning/guides/rules-of-ml"
    type: article
    source: "Google for Developers"
    note: "Practical rules from production ML, including training-serving skew and monitoring."
  - title: "Data distribution shifts and monitoring"
    url: "https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html"
    type: article
    source: "Chip Huyen"
    note: "A clear walk through the kinds of shift and how teams detect them."
videos:
  - youtubeId: "9bf4hDi7_jk"
    title: "MLOps Explained in 10 Minutes | Complete Beginner Guide | Learn MLOps Step-by-Step | Best Practices"
    channel: "DevOps Hint"
quiz:
  - question: "A meal-kit company starts a big discount campaign, and the share of customers using discounts doubles. The link between discounts and churn stays the same. What kind of change is this?"
    options:
      - "Data drift: the inputs changed, the relationship did not"
      - "Concept drift: the relationship between inputs and churn changed"
      - "Training-serving skew: the API computes features differently"
    answer: 0
    explanation: "The distribution of an input moved. A good model can still be right about each customer; the risk is that it now sees values it rarely saw in training."
  - question: "Why can't you watch a churn model's accuracy the day it goes live?"
    options:
      - "Because you only learn who churned weeks later, when the labels arrive"
      - "Because accuracy can only be measured in a notebook"
      - "Because the API does not return probabilities"
    answer: 0
    explanation: "Labels are delayed. Until they arrive you watch what you can see at once: the inputs, the scores and the system's health."
---

## A model that worked, then didn't

FreshBox sells weekly meal kits. Its data team trains a churn model on six months of customers: how
long they have subscribed, how often they order, how much of their spending is discounted, how many
support tickets they opened. On held-out data the model ranks customers well, so the retention team
starts calling the customers it flags as high risk.

Eight weeks later the calls are going to the wrong people. Nothing crashed. The API still answers in
a few milliseconds, every response is valid JSON, and every probability is between 0 and 1. The model
is simply wrong more often than it used to be, and nobody noticed for a month because nothing told
them to look.

That is the normal way machine learning fails. Ordinary software tends to fail loudly: an exception,
a timeout, a red dashboard. A model fails quietly. It keeps returning confident numbers based on a
world that has moved on. This course is about building the parts around the model that make those
failures visible and recoverable.

## The model is the small part

A well-known paper from Google engineers, "Hidden Technical Debt in Machine Learning Systems", drew
production ML as a small box labelled "ML code" surrounded by much bigger boxes: data collection,
feature extraction, configuration, serving, monitoring, and the processes that tie them together.
Most of the work, and most of the bugs, live in those bigger boxes.

You will build each of them for FreshBox:

- **A training pipeline** that anyone can rerun and get the same model, with its settings and data
  recorded next to it.
- **Experiment tracking and a model registry**, so you can say which model is in production, how it
  was trained and what it replaced.
- **A prediction API** that checks its input, answers quickly and logs every prediction.
- **Tests, a container image and continuous integration**, so a broken model or a broken API never
  reaches users.
- **Monitoring** of inputs, scores and, once labels arrive, real quality.
- **Retraining and safe rollouts**, so a better model can replace a worse one, and the change can
  be undone in seconds.

## Three ways the world moves under a model

**Data drift** means the inputs change. A marketing campaign brings in many new customers, or a
discount doubles. Each customer might still be scored correctly, but the model now sees values it
rarely saw in training, and its overall predictions shift.

**Concept drift** means the relationship itself changes. FreshBox raises the price of its basic plan.
A basic customer with the same tenure, orders and discounts as last month is now more likely to
leave. The inputs look the same, and the right answer is different. A model trained before the price
change cannot know that.

**Training-serving skew** is a bug you build yourself. The training code computes a feature one way
and the serving code another: missing values filled with zero in one place and with the mean in the
other, days counted from a different date, a category spelled differently. The model looks fine
offline and is wrong online from the first request. The cure is to share code: the same preprocessing
object and the same feature list in training and serving, which is exactly how the course's project
is built.

## Why you can't just watch accuracy

For churn, you learn the true answer only when a customer actually leaves, often weeks after the
prediction. Many real systems are like this: fraud is confirmed after a chargeback, a loan defaults
months later, a recommendation's value shows up in later purchases. So monitoring has two speeds.

What you can watch at once is the inputs, the distribution of scores, the error rate and latency of
the API. Changes there are early warnings. What you can watch later, once labels arrive, is the real
quality: how well the model ranks customers and whether its probabilities match what happens. You
will build both in module 5, and you will see FreshBox's own data drift and concept drift show up in
the numbers.

## The loop you will build

Production ML is a loop, not a launch:

1. Train a model from a recorded configuration and data.
2. Track the run and register the model with a version.
3. Package it behind an API and test it automatically.
4. Ship it and log every prediction.
5. Watch inputs, scores and, later, quality.
6. When the world changes, retrain on recent data, compare the new model with the current one, and
   promote it only if it wins. Keep the old one ready to bring back.

## How the course runs

Every module adds one part to the FreshBox project, and every script in the course was run for real;
the output you see is the output it printed. You need Python 3.13 and about 2 GB of disk. Docker is
needed in module 4; everything else runs in a plain virtual environment. Data is generated by a script
with a fixed seed, so your numbers will match the ones shown.

By the end you will have a small but complete system: a reproducible pipeline, a registry with a
champion model, a tested API in a container, a CI workflow, monitoring that catches both kinds of
drift, and a retraining step that promotes a better model and can roll it back.
