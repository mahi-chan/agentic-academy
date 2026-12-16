---
title: "Training the GPT: AdamW, a learning-rate schedule and checkpoints"
type: handsOn
estimatedMinutes: 70
objectives:
  - "Write a training script with AdamW, selective weight decay, warm-up and cosine decay"
  - "Use gradient clipping and periodic evaluation to train stably and keep the best checkpoint"
  - "Train MiniBard on a CPU, GPU or Apple-silicon Mac and read the training log"
resources:
  - title: "Decoupled Weight Decay Regularization (AdamW)"
    url: "https://arxiv.org/abs/1711.05101"
    type: paper
    source: "Loshchilov and Hutter, 2019"
    note: "Why weight decay should be applied separately from Adam's update."
  - title: "torch.optim.AdamW"
    url: "https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html"
    type: documentation
    source: "PyTorch"
    note: "Parameter groups, betas and weight decay."
  - title: "nanoGPT train.py"
    url: "https://github.com/karpathy/nanoGPT/blob/master/train.py"
    type: repository
    source: "Andrej Karpathy"
    note: "A full-featured version of the same loop, with mixed precision and multi-GPU training."
videos:
  - youtubeId: "l8pRSuU81PU"
    title: "Let's reproduce GPT-2 (124M)"
    channel: "Andrej Karpathy"
quiz:
  - question: "Why does the learning rate start small and warm up?"
    options:
      - "At the start the weights and Adam's statistics are untrained, so large steps can push the model into a bad region"
      - "To save electricity"
      - "Because AdamW requires it"
    answer: 0
    explanation: "Early gradients are large and Adam's running averages are not yet reliable. A short warm-up lets both settle before full-size steps."
  - question: "Why is weight decay applied to matrices but not to biases and LayerNorm gains?"
    options:
      - "Biases and gains are one-dimensional scale and offset terms; shrinking them towards zero hurts without reducing overfitting"
      - "PyTorch cannot decay biases"
      - "Matrices are smaller"
    answer: 0
    explanation: "Weight decay is a pull towards small weights in the big matrices that do the work. Pulling a LayerNorm gain towards zero would just switch the layer off."
  - question: "The script saves a checkpoint whenever the validation loss improves. What is the benefit?"
    options:
      - "It makes training faster"
      - "If the model starts to overfit later, you still have the version that generalised best"
      - "It reduces the number of parameters"
    answer: 1
    explanation: "Keeping the best-on-validation weights is a simple form of early stopping."
exercises:
  - title: "No schedule"
    prompt: |
      Train for 1,000 steps twice: once as written, and once with a constant learning rate of
      1e-3 (make `lr_at` return `peak`). Compare the validation loss at step 1,000. Then try a
      constant 3e-3. What do you see, and what does the schedule buy you?
    hint: "Add `--steps 1000 --eval-every 250` to keep each run short."
    solution: |
      Over only 1,000 steps the two 1e-3 runs end close together; the scheduled run usually
      finishes slightly lower because its learning rate falls in the last stretch, letting the
      weights settle instead of bouncing around the minimum. A constant 3e-3 learns fast at
      first but its loss is noisier and often ends worse, and on some seeds it spikes. The
      schedule lets you use a high peak for fast progress and still end with small, careful
      steps. Write down your numbers: they depend on your machine's random batches.
---

You have a model. Now it needs to learn. The bigram loop from module 2 would work, but a
transformer with 800,000 parameters rewards a few extra techniques that every serious
training script uses. This lesson walks through `train.py`, trains MiniBard, and reads
the log.

## What is new compared with the bigram loop

**AdamW with parameter groups.** AdamW keeps, for each parameter, a running average of its
gradient and of its squared gradient, and scales each step by them. Parameters with
consistently small gradients get relatively bigger steps. The "W" means weight decay is
applied directly to the weights, pulling them slightly towards zero every step, separately
from the gradient. We decay only the two-dimensional weight matrices and embeddings; biases
and LayerNorm parameters are left alone, because shrinking a gain or offset does nothing
useful.

**Warm-up and cosine decay.** `lr_at` raises the learning rate linearly from almost zero to
the peak over the first 100 steps, then lowers it along a cosine curve to a tenth of the
peak by the end. Warm-up protects the fresh model from huge early steps while Adam's
averages are still empty. Decay at the end lets the weights settle into a minimum instead
of bouncing around it.

**Gradient clipping.** If the total size of all gradients exceeds 1.0, they are scaled down
to 1.0. A single odd batch can no longer throw the model off course.

**Evaluation and checkpoints.** Every 250 steps the script estimates the training and
validation loss over 20 batches each and saves the model whenever the validation loss
improves. The checkpoint holds the configuration too, so `sample.py` can rebuild the model
without guessing its size.

**Any device.** The script uses a CUDA GPU or an Apple-silicon GPU if one is present, and
the CPU otherwise. Batches are moved to the same device as the model.

**Command-line settings.** Every size and training setting is an `argparse` flag, so you
can run experiments without editing the file.

Here is the script:

```python title="train.py"
"""Train the small GPT on Tiny Shakespeare and save the best checkpoint."""
import argparse
import math
import time

import torch

from bigram import estimate_loss
from data import get_batch, load_splits
from model import GPT, GPTConfig


def lr_at(step: int, max_steps: int, peak: float, warmup: int) -> float:
    """Linear warm-up, then cosine decay to a tenth of the peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--out", default="ckpt.pt")
    args = p.parse_args()

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    train, val, tok = load_splits()
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg).to(device)
    print(f"device {device}  parameters {model.num_params():,}")

    # Weight decay on matrices only; biases and LayerNorm gains are left alone.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=args.lr, betas=(0.9, 0.99))

    splits = {"train": train, "val": val}
    best_val, t0 = float("inf"), time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            losses = estimate_loss(model, splits, cfg.block_size, args.batch_size, iters=20)
            mark = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"config": cfg.__dict__, "model": model.state_dict(), "step": step,
                            "val_loss": best_val}, args.out)
                mark = "  saved"
            print(f"step {step:5d}  train {losses['train']:.3f}  val {losses['val']:.3f}  "
                  f"lr {lr_at(step, args.steps, args.lr, args.warmup):.2e}  {time.time() - t0:5.0f}s{mark}", flush=True)
        if step == args.steps:
            break
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args.steps, args.lr, args.warmup)
        x, y = get_batch(train, cfg.block_size, args.batch_size)
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    print(f"best val loss {best_val:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
```

## Train it

```bash title="terminal"
uv run train.py
```

On a recent laptop CPU this takes about 15 minutes; a GPU or an M-series Mac is much
faster. You will see a line every 250 steps:

```text title="output"
device cpu  parameters 818,048
step     0  train 4.229  val 4.226  lr 1.00e-05      3s  saved
step   250  train 2.402  val 2.405  lr 9.94e-04     75s  saved
step   500  train 2.136  val 2.195  lr 9.58e-04    132s  saved
step   750  train 1.926  val 2.026  lr 8.93e-04    189s  saved
step  1000  train 1.819  val 1.933  lr 8.03e-04    251s  saved
step  1250  train 1.719  val 1.866  lr 6.94e-04    315s  saved
step  1500  train 1.644  val 1.799  lr 5.74e-04    374s  saved
step  1750  train 1.600  val 1.769  lr 4.53e-04    461s  saved
step  2000  train 1.556  val 1.728  lr 3.39e-04    552s  saved
step  2250  train 1.521  val 1.699  lr 2.41e-04    665s  saved
step  2500  train 1.524  val 1.683  lr 1.64e-04    728s  saved
step  2750  train 1.499  val 1.680  lr 1.16e-04    795s  saved
step  3000  train 1.483  val 1.677  lr 1.00e-04    861s  saved
best val loss 1.677 -> ckpt.pt
```

## Reading the log

- **Step 0** starts at a loss of 4.23 on both splits, the uniform guess, thanks to the
  small initialisation.
- **By step 250** the model has beaten the bigram model's 2.48. It has learned character
  frequencies and common pairs, the things a bigram knows, within a few hundred steps.
- **From step 500 onwards** it learns what a bigram cannot: whole words, capital letters
  after newlines, the speaker-colon-line pattern of a play. The loss falls steadily.
- **The learning-rate column** shows the schedule: the peak of 1e-3 just after warm-up,
  then a slow cosine fall to 1e-4.
- **The gap between train and validation** opens slowly. The model does better on text it
  has trained on than on the held-out plays. A small gap is normal; the next lesson is
  about when it becomes a problem.

The best validation loss, 1.68, means the model now gives the correct next
character an average probability of about e^(−1.68) ≈ 19%, against 8% for the
bigram model and 1.5% for the uniform guess.

## A word on randomness

Your numbers will differ a little from these, even with the same seed, because random
batches and some low-level kernels depend on the hardware. Differences in the second
decimal are normal. If your loss stays above 2.5 after 500 steps, check that `zero_grad`
is called, that the mask is in place, and that you are not training on the validation
split.

## Scaling up

The video for this lesson trains GPT-2 small, 124 million parameters, on 10 billion
tokens, with the same loop plus mixed precision, a fused AdamW, larger batches through
gradient accumulation and several GPUs. Watching it after this lesson shows how little
changes between a laptop model and a real one: the shapes grow, the loop stays.
