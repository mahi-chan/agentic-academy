---
title: "What makes time series different"
type: concept
estimatedMinutes: 30
objectives:
  - "Explain why order in time changes how you split, validate and score a model"
  - "Name the parts of a demand series: level, trend, seasonal patterns, drivers and noise"
  - "Describe the forecasting problem GridCast solves: daily demand for four regions, 14 days ahead"
resources:
  - title: "Forecasting: Principles and Practice, the Pythonic Way, chapter 1"
    url: "https://otexts.com/fpppy/01-intro.html"
    type: course
    source: "Hyndman, Athanasopoulos, Garza, Challu, Mergenthaler and Olivares"
    note: "What can be forecast, and the five steps of a forecasting task. Electricity demand is its example of a predictable series."
  - title: "Time series / date functionality"
    url: "https://pandas.pydata.org/docs/user_guide/timeseries.html"
    type: documentation
    source: "pandas"
    note: "Date ranges, frequencies and date-indexed series, which every script in the course uses."
videos:
  - youtubeId: "4Z0vpt7u7MM"
    title: "Forecasting electricity demand"
    channel: "University of Bristol"
quiz:
  - question: "Why can't you shuffle the rows of a daily demand table and split them 80/20 at random for testing?"
    options:
      - "The model would be trained on days after the ones it is tested on, so the score would be better than any real forecast"
      - "Random splits are slower to compute"
      - "pandas cannot shuffle rows that have a date index"
    answer: 0
    explanation: "Neighbouring days are very similar. A random split lets the model see Tuesday and Thursday when it predicts Wednesday, which never happens when you forecast. Test sets must come after training sets in time."
  - question: "A forecast for a heat-wave week is wrong because the weather forecast was wrong. Which part of the series caused the error?"
    options:
      - "A driver: an outside variable the forecast depends on"
      - "The trend"
      - "The weekly pattern"
    answer: 0
    explanation: "Temperature is a driver. Its future values have to be forecast too, and their errors flow into the demand forecast. Module 5 measures exactly how much."
---

A time series is a set of measurements taken in order: electricity used each day, visits to a website each hour, sales each week. You have already trained models on tables of rows. A time series is a table too, but its rows have an order, and that order changes almost every decision you make: how you split the data, which features are allowed, how you score the result and what can go wrong after you ship.

In this course you build **GridCast**, a forecasting system for a power company with four regions: north, south, east and west. Every morning the company needs a forecast of daily electricity demand, in megawatt hours (MWh), for each of the next 14 days. Those numbers decide how much generating capacity to book, how much fuel to buy and when maintenance can happen. A forecast that is 3% too low on a hot day means buying power at the most expensive moment. A forecast that is 3% too high means paying for capacity nobody uses.

## What is in a demand series

Look at a few weeks of daily demand for one region and you see several things at once.

- **A level and a trend.** Each region uses a typical amount of power, and that amount grows slowly as homes and businesses are added. The trend moves over years, not days.
- **A weekly pattern.** Offices and factories close at the weekend, so Saturday and Sunday use about 15% less than a weekday. This is the strongest pattern in the data.
- **A yearly pattern.** Cold winters bring heating and hot summers bring air conditioning, so demand rises at both ends of the temperature range and dips in mild spring and autumn.
- **Calendar events.** Public holidays look like Sundays even when they fall on a Wednesday.
- **Drivers.** Temperature explains much of the day-to-day movement. A heat wave can lift demand by more than 10% within a few days.
- **Noise.** What is left is partly random, and it is also partly persistent: a day above the expected level is usually followed by another day above it.

Every method in this course is a different way of modelling some of these parts. Simple baselines copy the weekly pattern. Exponential smoothing and ARIMA model the level, trend and seasonality from the series alone. Gradient boosting learns all of them from features, including temperature and holidays. Seeing which part each method captures is how you choose between them.

## Order changes the rules

Three rules follow from the fact that rows are ordered.

First, **test on the future**. In ordinary machine learning you can hold out a random 20% of rows. Here the rows next to a test day are almost copies of it, so a random split lets the model peek at the answer. You always train on data up to some date, which we call the **forecast origin**, and test on the days after it. Module 2 builds a backtest that repeats this at 13 origins through 2025.

Second, **use only what you would know**. A feature that is perfectly legal for a model trained once, such as yesterday's demand, is not legal for a forecast of a day 14 days away, because yesterday has not happened yet when you make that forecast. Leakage like this is the most common reason a forecasting model looks great in a notebook and fails in production. Module 4 makes it concrete.

Third, **the world changes**. The relationship between temperature and demand that held in 2023 may not hold in 2025. In GridCast, the south region starts an air-conditioner rebate in May 2025 and homes there cool much more on hot days from then on. Your models were developed on 2022 to 2024, so they meet this change only in production. Module 6 shows how to notice it.

## What a good forecast looks like

A forecast is more than one number per day. The company also needs to know how far off that number could be, so it can keep a sensible amount of spare capacity. In module 5 you build prediction intervals: a low and a high value that should contain the real demand on about 80% of days.

A good forecasting system also beats simple rules. If "same as last week" is within 4% and your model is within 3.9%, the model is not worth the trouble. Every method in the course is compared with the same baselines, on the same days, with the same metrics. That comparison is the habit that matters most, and it is the one most often skipped.

## How the course runs

The data comes from a script with a fixed seed, so you get the same four years of daily demand and temperature for four regions that produced every number in the lessons. It behaves like real demand: weekly and yearly patterns, growth, holidays, temperature effects that bend upwards on hot days, persistent noise and one change in 2025 that nobody announced to your models. Because it is generated, you also know the truth behind it, which lets the lessons say why a method worked and not only that it did.

You need Python and five libraries: NumPy, pandas, SciPy, scikit-learn and statsmodels. Everything runs on a laptop CPU. The slowest script fits seasonal ARIMA models more than a hundred times and takes about a minute and a half.

By the end you will have one folder that generates the data, backtests ten forecasting methods, produces intervals, tests what weather forecasts are worth, forecasts four regions and their total, and watches for change in production. That is the shape of a real forecasting system, small enough to read in an afternoon.
