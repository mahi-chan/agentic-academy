---
name: PrefectHQ/prefect
kind: repo
url: 'https://github.com/PrefectHQ/prefect'
area: Data science
addedOn: '2026-12-25'
description: Prefect is a workflow orchestration framework for building resilient data pipelines in Python.
tags:
  - automation
  - data
  - data-engineering
  - data-ops
  - data-science
whyUseful: |
  **24k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-25.

  Topics: `automation`, `data`, `data-engineering`, `data-ops`, `data-science`, `infrastructure`, `ml-ops`, `observability`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Prefect requires Python 3.11+. To [install the latest version of Prefect](https://www.prefect.io/docs/v3/get-started/install), run one of the following commands:

  ```bash
  pip install -U prefect
  ```

  ```bash
  uv add prefect
  ```

  Then create and run a Python file that uses Prefect `flow` and `task` decorators to orchestrate and observe your workflow - in this case, a simple script that fetches the number of GitHub stars from a repository:

  ```python
  from prefect import flow, task
  import httpx

  @task(log_prints=True)
  def get_stars(repo: str):
      url = f"https://api.github.com/repos/{repo}"
      count = httpx.get(url).json()["stargazers_count"]
      print(f"{repo} has {count} stars!")

  @flow(name="GitHub Stars")
  def github_stars(repos: list[str]):
      for repo in repos:
          get_stars(repo)

  **run the flow!**
  if __name__ == "__main__":
      github_stars(["PrefectHQ/prefect"])
  ```

  Fire up a Prefect server and open the UI at http://localhost:4200 to see what happened:

  ```bash
  prefect server start
  ```

  Full and current steps are in the [README](https://github.com/PrefectHQ/prefect#readme).
usage: |
  The [README](https://github.com/PrefectHQ/prefect#readme) shows how to use it, with examples.
---
