---
name: Kanaries/pygwalker
kind: repo
url: 'https://github.com/Kanaries/pygwalker'
area: Data science
addedOn: '2026-12-16'
description: 'PyGWalker: Turn your dataframe into an interactive UI for visual analysis'
tags:
  - data-analysis
  - data-exploration
  - dataframe
  - matplotlib
  - pandas
whyUseful: |
  **16k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-14.

  Topics: `data-analysis`, `data-exploration`, `dataframe`, `matplotlib`, `pandas`, `plotly`, `tableau`, `tableau-alternative`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  > Check our video tutorial about using pygwalker, pygwalker + streamlit and pygwalker + snowflake, [How to explore data with PyGWalker in Python
  ](https://youtu.be/rprn79wfB9E?si=lAsJn1cAQnb-EklD)

  | [Run in Kaggle](https://www.kaggle.com/code/lxy21495892/airbnb-eda-pygwalker-demo) | [Run in Colab](https://colab.research.google.com/drive/171QUQeq-uTLgSj1u-P9DQig7Md1kpXQ2?usp=sharing) |
  |--------------------------------------------------------------|--------------------------------------------------------|
  | [](https://www.kaggle.com/code/lxy21495892/airbnb-eda-pygwalker-demo) | [](https://colab.research.google.com/drive/171QUQeq-uTLgSj1u-P9DQig7Md1kpXQ2?usp=sharing) |

  **Setup pygwalker**
  Before using pygwalker, make sure to install the packages through the command line using pip or conda.

  **pip**
  ```bash
  pip install pygwalker
  ```
  > **Note**
  > 
  > For an early trial, you can install with `pip install pygwalker --upgrade` to keep your version up to date with the latest release or even `pip install pygwalker --upgrade --pre` to obtain latest features and bug-fixes.

  **Conda-forge**
  ```bash
  conda install -c conda-forge pygwalker
  ```
  or
  ```bash
  mamba install -c conda-forge pygwalker
  ```
  See [conda-forge feedstock](https://github.com/conda-forge/pygwalker-feedstock) for more help.

  **Use pygwalker in Jupyter Notebook**
  **Quick Start**
  Import pygwalker and pandas to your Jupyter Notebook to get started.

  ```python    
  import pandas as pd
  import pygwalker as pyg
  ```

  You can use pygwalker without breaking your existing workflow. For example, you can call up PyGWalker with the dataframe loaded in this way:

  Full and current steps are in the [README](https://github.com/Kanaries/pygwalker#readme).
usage: |
  Import pygwalker and pandas to your Jupyter Notebook to get started.

  ```python    
  import pandas as pd
  import pygwalker as pyg
  ```

  You can use pygwalker without breaking your existing workflow. For example, you can call up PyGWalker with the dataframe loaded in this way:

  ```python
  df = pd.read_csv('./bike_sharing_dc.csv')
  walker = pyg.walk(df)
  ```

  That's it. Now you have an interactive UI to analyze and visualize data with simple drag-and-drop operations.

  Cool things you can do with PyGwalker:

  + You can change the mark type into others to make different charts, for example, a line chart:

  + To compare different measures, you can create a concat view by adding more than one measure into rows/columns.

  + To make a facet view of several subviews divided by the value in dimension, put dimensions into rows or columns to make a facets view.

  + PyGWalker contains a powerful data table, which provides a quick view of data and its distribution, profiling. You can also add filters or change the data types in the table.

  + You can save the data exploration result to a local file
---
