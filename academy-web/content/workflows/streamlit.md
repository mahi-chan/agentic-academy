---
name: streamlit/streamlit
kind: repo
url: 'https://github.com/streamlit/streamlit'
area: Data science
addedOn: '2026-12-30'
description: Streamlit — The agent-native framework for data apps and dashboards.
tags:
  - agents
  - business-intelligence
  - dashboards
  - data-analysis
  - data-apps
whyUseful: |
  **47k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-30.

  Topics: `agents`, `business-intelligence`, `dashboards`, `data-analysis`, `data-apps`, `data-science`, `data-visualization`, `developer-tools`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  pip install streamlit
  ```

  **Build with your coding agent**
  Run [`streamlit skills`](https://docs.streamlit.io/develop/api-reference/cli/skills) in
  your project folder. It installs our expert skills for Claude Code and any agent that
  reads the shared `.agents` skills folder, matched to your Streamlit version. So your agent
  follows current best practices instead of whatever it memorized two versions ago.

  Then ask, and mention Streamlit so the agent picks up the skills (in Claude Code,
  `/developing-with-streamlit` works too):

  > Build a Streamlit app that forecasts demand from `sales.csv`, with what-if levers for
  > price and growth.

  **Or write it yourself**
  Here's a complete app: a demand forecast that planners can adjust and submit for sign-off.
  Save it as `streamlit_app.py` and run `streamlit run streamlit_app.py`:

  ```python
  import sqlite3

  import numpy as np
  import pandas as pd
  import streamlit as st

  st.title("Demand plan")

  @st.cache_data
  def load_actuals() -> pd.DataFrame:
      # Swap in your own query, e.g. st.connection("snowflake").query("...")
      months = pd.date_range("2025-01-01", periods=12, freq="MS")
      units = 1_000 + 40 * np.arange(12) + np.random.default_rng(0).normal(0, 50, 12)
      return pd.DataFrame({"month": months, "actual": units.round()})

  actuals = load_actuals()
  growth = st.slider("Monthly growth (%)", -5.0, 10.0, 2.0, step=0.5)

  months = pd.date_range("2026-01-01", periods=6, freq="MS")
  baseline = actuals["actual"].iloc[-1] * (1 + growth / 100) ** np.arange(1, 7)
  forecast = pd.DataFrame({"month": months, "forecast": baseline.round()})

  **Planners edit the forecast, and the chart follows**
  plan = st.data_editor(forecast, disabled=["month"], hide_index=True)
  st.line_chart(pd.concat([actuals, plan]), x="month")

  if st.button("Submit for sign-off", type="primary"):
      with sqlite3.connect("plans.db") as db:  # Or your warehouse
          plan.to_sql("plans", db, if_exists="append", index=False)
      st.success(f"Submitted {len(plan)} months for sign-off.")
  ```

  Full and current steps are in the [README](https://github.com/streamlit/streamlit#readme).
usage: |
  The [README](https://github.com/streamlit/streamlit#readme) shows how to use it, with examples.
---
