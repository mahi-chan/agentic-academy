---
title: "Serving with vLLM"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Serve a merged model and a base model with LoRA adapters using vLLM"
  - "Call the server through the OpenAI-compatible API, with thinking turned off"
  - "Write a smoke test that validates every response against the schema"
resources:
  - title: "vLLM: LoRA adapters"
    url: "https://docs.vllm.ai/en/stable/features/lora/"
    type: documentation
    source: "vLLM"
    note: "--enable-lora, --lora-modules and --max-lora-rank."
  - title: "vLLM: reasoning outputs"
    url: "https://docs.vllm.ai/en/latest/features/reasoning_outputs/"
    type: documentation
    source: "vLLM"
    note: "How to turn Qwen3 thinking off per request."
  - title: "vLLM: structured outputs"
    url: "https://docs.vllm.ai/en/latest/features/structured_outputs/"
    type: documentation
    source: "vLLM"
    note: "Constraining output to a JSON schema with response_format."
exercises:
  - title: "Constrain the output to the schema"
    prompt: |
      Even a well-trained model can emit invalid JSON on a strange input. Add a
      response_format with a JSON schema to the client call so the server constrains
      decoding to the schema. Generate the schema from a Pydantic model with
      Literal types for category and priority. Rerun the smoke test.
    hint: "Pass response_format={'type': 'json_schema', 'json_schema': {'name': 'triage', 'schema': Triage.model_json_schema()}}."
    solution: |
      ```python
      from typing import Literal
      from pydantic import BaseModel

      class Triage(BaseModel):
          category: Literal["billing", "technical", "account", "shipping", "security", "other"]
          priority: Literal["low", "medium", "high", "urgent"]
          summary: str
          reply: str

      resp = client.chat.completions.create(
          model="triage", messages=messages, temperature=0,
          response_format={"type": "json_schema",
                           "json_schema": {"name": "triage", "schema": Triage.model_json_schema()}},
          extra_body={"chat_template_kwargs": {"enable_thinking": False}},
      )
      ```
      Constrained decoding guarantees the shape; your fine-tune still decides whether
      the labels and reply are right. Keep both.
quiz:
  - question: "With vllm serve ... --enable-lora --lora-modules triage=./adapters/sft, how does a client ask for the adapter?"
    options:
      - "By setting model to 'triage' in the request"
      - "By adding a header X-LoRA: triage"
      - "It is applied to every request automatically"
    answer: 0
    explanation: "vLLM exposes each adapter as its own model name on the OpenAI-compatible API; requests for the base model name use no adapter."
  - question: "Why does the smoke test send requests to a freshly started server?"
    options:
      - "To check the whole path (start command, model loading, template, parsing) the way production will run it"
      - "Because vLLM caches answers"
      - "To warm up the GPU"
    answer: 0
    explanation: "Most deployment bugs are in configuration: the wrong model path, a missing template argument, a rank limit. Only a cold start exercises all of it."
videos:
  - youtubeId: "5ZlavKF_98U"
    title: "Fast LLM Serving with vLLM and PagedAttention"
    channel: "Anyscale"
---

A model on disk helps nobody. The last step is to run it as a service that the support
team's tools can call. vLLM is a widely used open-source inference server: it batches
requests efficiently, exposes an OpenAI-compatible HTTP API, and can serve many LoRA
adapters on one base model. In this lesson you serve the triage model both ways and
write the smoke test that guards every future release.

## Install

vLLM runs on Linux with an NVIDIA GPU in its standard build; other hardware has
separate instructions in the docs. Install it in its own environment, because it pins
its own PyTorch version.

```bash
python -m venv .venv-serve && source .venv-serve/bin/activate
pip install -U vllm openai
```

## Option 1: serve the merged model

```bash
vllm serve models/triage-qwen3-0.6b \
    --served-model-name triage \
    --max-model-len 4096 \
    --reasoning-parser qwen3
```

`--served-model-name` sets the name clients use. `--max-model-len` caps the context,
which lowers memory; triage emails plus output fit easily in 4,096 tokens. The
reasoning parser makes vLLM separate any `<think>` content from the answer for Qwen3
models. The server listens on port 8000 by default.

## Option 2: base model plus adapters

```bash
vllm serve Qwen/Qwen3-0.6B \
    --enable-lora \
    --max-lora-rank 16 \
    --lora-modules triage-sft=runs/triage-lora/final \
    --max-model-len 4096 \
    --reasoning-parser qwen3
```

Each `name=path` pair becomes a model name on the API. Requests for `triage-sft` use
the adapter; requests for `Qwen/Qwen3-0.6B` use the plain base. Set `--max-lora-rank`
to the highest rank among your adapters. Note one limit: our DPO adapter was trained
on the merged SFT model, not on the raw base, so it is only correct on top of that
merged model. To serve it as an adapter, start vLLM with the merged SFT model as the
base and register the DPO adapter on it.

## Call it

Any OpenAI-compatible client works. Turn Qwen3's thinking off per request with
`chat_template_kwargs`, exactly as you did with `enable_thinking=False` in training and
evaluation:

```python title="client.py"
import json
from openai import OpenAI
from build_dataset import SYSTEM

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

def triage(email: str, model: str = "triage") -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": email}],
        temperature=0,
        max_tokens=400,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return json.loads(resp.choices[0].message.content)

if __name__ == "__main__":
    print(triage("Hi, my card was charged twice for the December invoice. Please help."))
```

The system prompt comes from the same module as training, again, so production uses
the prompt the model learned.

## The smoke test

A smoke test is a short script you run against a freshly started server before every
release. It is not a full evaluation; it proves the deployment works end to end.

```python title="smoke_test.py"
import sys, time
from build_dataset import valid
from client import triage

CASES = [
    ("I was charged twice this month for my subscription.", "billing"),
    ("The app crashes every time I open the settings page on Android.", "technical"),
    ("Someone logged into my account from another country. I did not do this!", "security"),
    ("My parcel has said 'in transit' for nine days.", "shipping"),
    ("How do I change the email address on my account?", "account"),
]

failures = 0
for email, expected in CASES:
    start = time.perf_counter()
    try:
        out = triage(email)
        ok = valid(out) and out["category"] == expected
    except Exception as exc:          # connection errors, invalid JSON
        out, ok = repr(exc), False
    ms = (time.perf_counter() - start) * 1000
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {ms:6.0f} ms  {expected:<9}  {out}")

sys.exit(1 if failures else 0)
```

It exits with a non-zero code on any failure, so you can run it in CI or a deploy
script and stop a bad release automatically. The latency column gives you a first
sense of speed; on a single modern GPU a 0.6B model answers these in well under a
second each.

## Operating it

A few habits keep the service healthy:

- **Pin versions** of vLLM and the model revision in your start script, so a restart
  never silently changes behaviour.
- **Log inputs and outputs** (with customer data handled under your privacy rules), so
  you can build the next round of training data from real traffic.
- **Re-run eval.py** on the served model periodically by pointing it at the API, and
  after every model or vLLM upgrade.
- **Keep a human in the loop.** The replies are drafts. The capstone brief says so, and
  the model card should too.

That completes the pipeline: task brief, data, training, evaluation, preference tuning
and serving. The capstone asks you to assemble it into one repository and report.

## How much GPU memory

vLLM pre-allocates most of the GPU for the model weights and a key-value cache that
holds attention state for requests in flight. By default it claims about 90% of GPU
memory, controlled by `--gpu-memory-utilization`. A 0.6B model in bfloat16 needs only
about 1.2 GB of weights, so nearly all the rest becomes cache, which lets the server
handle many emails at once. For the 4B model, weights take about 8 GB, so a 16 GB card
still leaves room for a healthy cache. If startup fails with an out-of-memory error,
lower `--max-model-len` first, then the utilization setting. Record the GPU, the
command and the measured latency in the README so the team can reproduce the service.

### Key takeaways

- `vllm serve` exposes a merged model or a base plus adapters on an OpenAI-compatible API.
- Each LoRA module is a model name; adapters must sit on the base they were trained on.
- Turn Qwen3 thinking off per request with `chat_template_kwargs`.
- A cold-start smoke test that validates JSON guards every release.
