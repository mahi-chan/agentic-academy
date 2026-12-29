---
name: Human-Agent-Society/reef
kind: repo
url: 'https://github.com/Human-Agent-Society/reef'
area: AI
addedOn: '2026-12-28'
description: Infrastructure for continually self‑improving agents
tags:
  - agent-infrastructure
  - ai-agents
  - continual-learning
  - inference
  - llm
whyUseful: |
  **7.6k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-28.

  Topics: `agent-infrastructure`, `ai-agents`, `continual-learning`, `inference`, `llm`, `llm-training`, `reinforcement-learning`, `self-improving-agents`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: "> \U0001F4A1 **Note**\n>\n> Reef's artifacts and checkpoints need the `git-lfs` system package. Reef initializes Git LFS for its artifact\n> repositories.\n\nWe recommend [uv](https://docs.astral.sh/uv/). The commands below use it.\n\n**From source**\nInstall Reef from a checkout. The docs and the examples below run the recipes of the checkout. `uv` downloads Python\n3.12 if the host does not have it.\n\n```bash\ngit lfs install\ngit clone https://github.com/Human-Agent-Society/reef.git\ncd reef\nuv venv --python 3.12 && source .venv/bin/activate\nuv pip install -e .\npython3 -c \"import reef; print(reef.__version__)\"\n```\n\nActivate the environment (`source .venv/bin/activate`) in each new terminal that runs `reef` or `python`. To train\nweights with Slime, use the\n[Reef GPU image](https://github.com/Human-Agent-Society/reef/blob/main/docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training).\n\n**From PyPI**\nThe PyPI release predates these docs, and has no recipes or examples.\n\n```bash\nuv venv --python 3.12 && source .venv/bin/activate\nuv pip install reef-infra\npython3 -c \"import reef; print(reef.__version__)\"\n```\n\nFull and current steps are in the [README](https://github.com/Human-Agent-Society/reef#readme).\n"
usage: |
  A scenario learns with a **recipe** and, for weights, a **training algorithm**. The recipe decides which reports train,
  when a job starts, and which version serves. The algorithm is the loss that trains each job. Each algorithm below is a
  built-in of its training backend and ships with `reef-infra`. The recipe names it, such as `sft`.

  - Weight recipes need the GPU training stack or Tinker. Harness recipes need a model endpoint and no GPU. The rounds of
    a recipe run in Docker by default.
  - The recipes and the examples are in the [`recipes/`](https://github.com/Human-Agent-Society/reef/blob/main/recipes/) cookbook of this repository, and do not ship in the
    wheel. The [full catalog](https://reefinfra.ai/docs/user-guide/recipes/) lists every recipe and algorithm, the beta
    ones included.
  - To [write a recipe](https://github.com/Human-Agent-Society/reef/blob/main/docs/developer-guide/write-a-recipe.rst), copy [`recipes/minimal/`](https://github.com/Human-Agent-Society/reef/blob/main/recipes/minimal/).
    You can also [write an algorithm](https://github.com/Human-Agent-Society/reef/blob/main/docs/developer-guide/write-an-algorithm.rst).

  **Recipes**

  Each one is a recipe directory. The algorithms `sao`, `sdft`, `sdpo` and `opd` below each have a recipe of the same name.

  | Recipe | Task type | What the recipe decides | Algorithm |
  |---|---|---|---|
  | [minimal](https://github.com/Human-Agent-Society/reef/blob/main/recipes/minimal/README.md) | Every task type | A round trains on the reported runs that pass your check, and the next round serves the new version. | `sft` |
  | [TTT-Discover](https://reefinfra.ai/docs/user-guide/recipes/tttd/) | Open-ended discovery | The scored attempts at one problem form a grid of groups. One complete grid is one job. | `tttd` |
  | [OpenClaw-RL](https://reefinfra.ai/docs/user-guide/recipes/openclawrl/) | Online learning from usage | A judge model scores each turn from what follows it. Each judged turn is one sample. | `openclawrl` |
  | [Meta-Harness](https://github.com/Human-Agent-Society/reef/blob/main/recipes/meta_harness/README.md) | Offline tasks with a known answer | For a harness. A model reads the whole search and writes one new harness tree, code included. The tree serves when its mean score on your tasks is higher. | None: its script runs the search |
  | [GEPA](https://github.com/Human-Agent-Society/reef/blob/main/recipes/gepa/README.md) | Offline tasks with a known answer | For a harness. In each iteration, a model rewrites one text of an earlier harness from its runs on a few tasks. The new harness serves when its mean score on your tasks is higher. | None: its script runs the search |
  | [ACE](https://github.com/Human-Agent-Society/reef/blob/main/recipes/ace/README.md) | Online learning from usage | For a harness. Each round writes lessons from reported sessions into a playbook in the harness rules. | None: its script learns |
  | [ReasoningBank](https://github.com/Human-Agent-Society/reef/blob/main/recipes/reasoning_bank/README.md) | Online learning from usage | For a harness. Each round writes memory items from finished runs, served as harness skills. | None: its script learns |

  **Algorithms**

  | Algorithm | Backend | Task type | Trains | Example and measured results |
  |---|---|---|---|---|
  | `sft` | Slime, Tinker | Every task type | Weights, on runs that passed a check, target responses or whole conversations | [minimal](https://github.com/Human-Agent-Society/reef/blob/main/recipes/minimal/README.md) |
  | `tttd` | Slime, Tinker | Open-ended discovery | Weights (LoRA) | [TTT-Discover](https://github.com/Human-Agent-Society/reef/blob/main/recipes/tttd/README.md): [circle packing and Erdős minimum overlap](https://github.com/Human-Agent-Society/reef/blob/main/recipes/tttd/examples/tttd/README.md#formal-8x64-results); [Guidance-TTT](https://github.com/Human-Agent-Society/reef/blob/main/recipes/tttd/examples/guidance_ttt/README.md): [TriMul](https://github.com/Human-Agent-Society/reef/blob/main/recipes/tttd/examples/guidance_ttt/results/README.md) |
  | `sao` | Slime | Offline tasks with a known answer | Weights | [SAO](https://reefinfra.ai/docs/user-guide/recipes/sao/): [IMOAnswerBench](https://github.com/Human-Agent-Society/reef/blob/main/recipes/sao/examples/imo_answerbench/README.md#results) |
  | `sdft` | Slime | Offline tasks with a known answer | Weights | [SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/): [ToolAlpaca](https://github.com/Human-Agent-Society/reef/blob/main/recipes/sdft/examples/skill_stream/README.md#results) |
  | `sdpo` | Slime | Offline tasks with a known answer | Weights | [SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/): [SciKnowEval](https://github.com/Human-Agent-Society/reef/blob/main/recipes/sdpo/examples/sciknoweval/README.md#results) |
  | `opd` | Slime | Offline tasks with a known answer | Weights | [OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/): [AIME 2024](https://github.com/Human-Agent-Society/reef/blob/main/recipes/opd/examples/math/README.md#results) |
  | `openclawrl` | Slime | Online learning from usage | Weights | [OpenClaw-RL](https://github.com/Human-Agent-Society/reef/blob/main/recipes/openclawrl/README.md): [GSM8K with a simulated student user](https://github.com/Human-Agent-Society/reef/blob/main/recipes/openclawrl/examples/openclawrl/README.md#results) |

  The task types:
---
