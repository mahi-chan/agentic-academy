---
name: NandhaKishorM/laya
kind: repo
url: 'https://github.com/NandhaKishorM/laya'
area: AI
addedOn: '2026-12-26'
description: 'Non-autoregressive System 1 decision engine. Typed choice, score and yes/no decisions over any text in a single forward pass, in 100+ languages, with a router that picks the right checkpoint per request.'
tags:
  - calibration
  - classification
  - decision-model
  - huggingface
  - jev
whyUseful: |
  **37k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-26.

  Topics: `calibration`, `classification`, `decision-model`, `huggingface`, `jev`, `modernbert`, `multilingual`, `nlp`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  `laya.Agent(vegaml=True)` loads laya's new engine: a frozen 0.8B reader with a small physics engine on top, so every answer carries a conformal prediction set, an abstain flag, an out-of-distribution flag and a route decided without a threshold you had to guess at. Text, images, speech and 73k-token documents go through the same call. `laya.Agent()` loads [the English encoder checkpoint](#the-laya-checkpoints-without-vegaml), the default before 0.5.0 and again since 0.6.0. Python 3.10 or newer; details in [vega inside laya](#vega-inside-laya-agentvegamltrue).

  ```python
  import laya

  agent = laya.Agent(vegaml=True)   # the new engine with a 0.8B reader

  **Switching the model underneath is one string. Every option keeps the same engine, questions and fields:**
  **laya.Agent(vegaml="4b") # the Qwen3.5-4B reader from the same Hub repo**
  **laya.Agent(vegaml="gemma-1b") # the gemma-3-1b-it reader, same repo**
  **laya.Agent(vegaml="nandakishorm/vega-U") # any Hub repo id holding a vega-U checkpoint**
  **laya.Agent(vegaml="./my-reader/") # a local dir from VegaAgent.attach(...), your own LLM ported in**
  **laya.Agent(vegaml=True, backbone="Qwen/Qwen3.5-0.8B") # name the reader weights explicitly, e.g. a mirror**
  **Without vegaml=, one of laya's own encoders loads instead; laya.Agent() is the English one:**
  **laya.Agent("convaiinnovations/laya") # English, 39.5 ms on a T4**
  **laya.Agent("convaiinnovations/laya-multilingual") # 100+ languages, up to 8,192 tokens with max_len=8192**
  **laya.Agent("convaiinnovations/laya-typed-decisions") # fine-tuned for the typed-decisions workflows**
  state = "Hi, we were billed twice for March. Please refund the duplicate today or we will cancel our plan."
  questions = {
      "department": {"type": "choice", "instructions": "Which department should handle this?",
                     "criteria": {"billing": "invoices, payments, refunds",
                                  "technical": "bugs, outages, system errors",
                                  "other": "everything else"}},
      "urgency": {"type": "score", "instructions": "How urgent is this?",
                  "criteria": ["not urgent", "soon", "blocking"]},
      "churn_risk": {"type": "noul", "instructions": "Does the user threaten to cancel or leave?"},
  }

  out = agent.predict(state, questions)
  ans = out["answers"]["department"]
  print(ans["choice"])             # billing
  print(ans["probabilities"])      # {"billing": 0.91, "technical": 0.04, "other": 0.05}
  print(ans["prediction_set"])     # ["billing"]: the options the answer could still be, at alpha 0.1
  print(ans["abstain"])            # False: the engine is not refusing this one
  print(ans["unbound"])            # False: the state looks like something it has seen (reported, never routes)
  print(ans["route"])              # "auto"; "review" when the engine abstains or the set holds more than one
  print(out["answers"]["churn_risk"]["noul"])   # probability the answer is yes
  ```

  Full and current steps are in the [README](https://github.com/NandhaKishorM/laya#readme).
usage: |
  `setup_laya.sh` stands the whole thing up in the checkout: an isolated `.venv` with the pinned
  stack, the three checkpoints under `models/` (gitignored, ~2.3 GB), and a verification run. It is
  idempotent, so re-running only fills in what is missing. The numbers below are from the machine it
  was developed on — an Intel Mac Pro, no CUDA, AMD Radeon GPUs reachable through Metal (MPS); the
  script itself is not Intel-specific. Commands are relative to the repository root.

  ```bash
  ./setup_laya.sh                                    # venv + pinned deps + checkpoints + verify
  .venv/bin/python verify/laya_smoke_test.py --models ./models            # real weights, device auto -> MPS
  .venv/bin/python verify/laya_smoke_test.py --models ./models --device cpu
  .venv/bin/python verify/numerics_check.py          # RoPE bases, determinism, SDPA vs eager
  .venv/bin/python verify/bench_devices.py           # CPU vs MPS, thread scaling
  .venv/bin/python verify/edge_sweep.py              # edge cases: option budgets, truncation, router lifecycle
  .venv/bin/python verify/checkpoints.py             # weights vs the recorded sha256 hashes
  .venv/bin/python verify/soak_check.py              # drift, RSS and concurrency over 200 calls
  .venv/bin/python tests/test_local_e2e.py ./models             # the repo's own e2e suite
  ./examples/run_all.sh                              # all 41 examples, pass/fail
  ```

  Measured here, one `predict()` call answering 4 questions about a short email (median of 10,
  after warm-up):

  | checkpoint | CPU (28 threads) | MPS (Radeon Pro Vega II) |
  |---|---|---|
  | `laya` (421M) | 453 ms — 113 ms/question | **146 ms — 37 ms/question** |
  | `laya-multilingual` (322M) | 192 ms — 48 ms/question | **121 ms — 30 ms/question** |
  | `laya-typed-decisions` (421M) | 441 ms — 110 ms/question | **145 ms — 36 ms/question** |

  MPS is 1.6-3x this 56-core CPU and matches the T4 reference quoted below (32.8 ms/question for
  `laya-multilingual`). CPU-only work runs fastest around 16 threads (`OMP_NUM_THREADS=16`); the
  default 28 already over-subscribes. The first MPS call pays ~13 s of Metal kernel compilation,
  so warm up before timing. Individual runs move by a few percent with machine load.

  To keep the router fully offline, point it at the local checkpoints rather than the hub repos:

  ```python
  from laya import Router

  router = Router(models={"english": "models/laya",
                          "multilingual": "models/laya-multilingual",
                          "typed-decisions": "models/laya-typed-decisions"},
                  preload=True)
  ```
---
