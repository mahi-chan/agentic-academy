---
title: "Merging and publishing adapters"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Merge one or more adapters into a base model and save a standalone checkpoint"
  - "Verify that the merged model behaves like the adapter it came from"
  - "Publish an adapter or model to the Hugging Face Hub with a useful model card"
resources:
  - title: "PEFT documentation: LoRA (merging section)"
    url: "https://huggingface.co/docs/peft/main/en/developer_guides/lora"
    type: documentation
    source: "Hugging Face"
    note: "merge_and_unload, unload and combining adapters."
exercises:
  - title: "Verify the merge numerically"
    prompt: |
      Pick five test emails. For each, compute the logits of the first generated token
      with the unmerged adapter model and with the merged model, and report the largest
      absolute difference. Then run eval.py on the merged folder and compare the scores
      with the unmerged adapter.
    hint: "Call model(**inputs).logits[:, -1, :] on both models with the same inputs."
    solution: |
      ```python
      with torch.no_grad():
          a = adapter_model(**inputs).logits[:, -1, :]
          b = merged_model(**inputs).logits[:, -1, :]
      print((a - b).abs().max().item())
      ```
      In bfloat16 expect small differences from rounding (well below 1.0 in logit
      units), and identical or near-identical eval.py scores. A large gap means the
      wrong base, wrong order of adapters, or a quantized base was merged.
quiz:
  - question: "The DPO adapter was trained on top of the merged SFT model. In what order must you merge?"
    options:
      - "DPO first, then SFT"
      - "SFT into the base first, then DPO into that result"
      - "Order does not matter"
    answer: 1
    explanation: "The DPO adapter learned a change relative to base plus SFT. Merging in a different order applies it to weights it never saw."
  - question: "When is keeping the adapter separate better than merging?"
    options:
      - "When you serve many task- or customer-specific adapters on one base model"
      - "When you want the fastest single-model inference"
      - "When the tool you deploy with only loads ordinary checkpoints"
    answer: 0
    explanation: "Separate adapters are small and can share one base in memory. Merging suits single-model deployment and tools without adapter support."
videos:
  - youtubeId: "uLrOI65XbDw"
    title: "Everything you need to know about Fine-tuning and Merging LLMs: Maxime Labonne"
    channel: "AI Engineer"
---

The triage model is now two adapters stacked on a base: SFT, then DPO. Before you
deploy, decide whether to ship adapters or a single merged model, produce it, check it,
and publish it so the team can find and reuse it. This lesson does all four.

## Merge or keep separate

You met the trade-off in module 1. To recap:

- **Merged model.** One normal checkpoint, the same size and speed as the base model,
  loadable by any tool that reads Hugging Face models. Best when you deploy one model.
- **Separate adapters.** Tens of megabytes each. One base model in GPU memory can
  serve many adapters, chosen per request. Best when you have several tasks or
  customers.

For the capstone you will do both: merge a single model for simple deployment, and
keep the adapters so the next lesson can serve them with vLLM's multi-adapter support.

## Merging two adapters in order

Each adapter learned a change relative to the weights it was trained on, so merge in
training order: SFT into the base, then DPO into the result.

```python title="merge.py"
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-0.6B"
SFT, DPO = "runs/triage-lora/final", "runs/triage-dpo/final"
OUT = "models/triage-qwen3-0.6b"

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, SFT).merge_and_unload()
model = PeftModel.from_pretrained(model, DPO).merge_and_unload()

model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("saved", OUT)
```

`merge_and_unload()` folds `(alpha / r) · BA` into each targeted weight and removes the
LoRA layers, returning an ordinary Transformers model. Loading the base in bfloat16
matches how you trained; merging into a 4-bit base is not supported in the same way
and would bake quantization error into saved weights. For a QLoRA adapter, merge into
the bf16 base as here.

Save the tokenizer next to the model. It carries the chat template, so anyone who
loads the folder gets the right prompt format.

## Check the merge

Merging is arithmetic, but mistakes happen: the wrong base model, the adapters in the
wrong order, a quantized base. Two quick checks catch them:

1. Compare first-token logits for a few prompts between the stacked adapters and the
   merged model (the exercise below). Differences should be tiny.
2. Run `eval.py --base models/triage-qwen3-0.6b` and compare with the adapter scores.

Only after both pass is the merged folder your release candidate.

## Publish to the Hub

The Hugging Face Hub hosts models with versioning, a model card and access control.
Log in once with a write token, then push. Private repositories are fine for internal
models.

```bash
pip install -U huggingface_hub
hf auth login
```

```python title="publish.py"
from huggingface_hub import HfApi

api = HfApi()
repo = "your-username/triage-qwen3-0.6b"
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(folder_path="models/triage-qwen3-0.6b", repo_id=repo)
api.upload_folder(folder_path="runs/triage-lora/final", repo_id=repo, path_in_repo="adapters/sft")
api.upload_folder(folder_path="runs/triage-dpo/final", repo_id=repo, path_in_repo="adapters/dpo")
print(f"https://huggingface.co/{repo}")
```

Uploading the adapters under `adapters/` keeps them next to the merged model they
produced, which makes the lineage obvious.

## Write a model card that helps

The model card is `README.md` in the repository. A useful one answers what a new
teammate would ask:

- **What it does.** One paragraph: input, output schema, intended use.
- **How it was made.** Base model, SFT and DPO data sizes and sources, key
  hyperparameters, a link to the training code.
- **How well it works.** The task table and benchmark table from module 4, and the
  win rate from module 5, with the test-set size.
- **Limits.** Languages covered, inputs it handles badly (from your probes), and the
  fact that replies are drafts for a human to review.
- **How to run it.** The two-line loading snippet and the vLLM command from the next
  lesson.

The base model's licence applies to your derivative. Qwen3-0.6B is released under
Apache 2.0; check the licence of any other base model before you publish weights
derived from it.

## Version everything

Give every release a version, and record it in three places: the Hub repository (tag a
commit with `api.create_tag(repo, tag="v1.0")`), the model card, and the training
config you used. When a user reports a bad reply next month, you need to know exactly
which data, adapters and base model produced it.

### Key takeaways

- Merge for one simple deployment; keep adapters to serve many on one base.
- Merge stacked adapters in training order, into a bf16 base.
- Verify a merge with logits and with eval.py before you publish.
- Publish the merged model and its adapters with a model card that states limits.
