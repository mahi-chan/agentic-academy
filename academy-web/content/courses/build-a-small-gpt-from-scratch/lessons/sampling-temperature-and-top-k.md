---
title: "Sampling: temperature, top-k and a command-line generator"
type: handsOn
estimatedMinutes: 50
objectives:
  - "Load a checkpoint and generate text from any prompt with a command-line script"
  - "Explain how temperature and top-k change the next-token distribution, and measure it"
  - "Choose sampling settings for the trade-off between safe, repetitive text and varied, error-prone text"
resources:
  - title: "The Curious Case of Neural Text Degeneration"
    url: "https://arxiv.org/abs/1904.09751"
    type: paper
    source: "Holtzman et al., 2020"
    note: "Why always taking the most likely token produces dull, looping text, and the top-p (nucleus) alternative."
  - title: "How to generate text: using different decoding methods"
    url: "https://huggingface.co/blog/how-to-generate"
    type: article
    source: "Hugging Face"
    note: "Greedy search, beam search, top-k and top-p side by side with examples."
quiz:
  - question: "What does dividing the logits by a temperature below 1 do?"
    options:
      - "Spreads probability more evenly over all characters"
      - "Makes the distribution sharper, so the likely characters become even more likely"
      - "Removes the causal mask"
    answer: 1
    explanation: "Smaller temperature stretches the gaps between logits, so softmax concentrates on the top choices. Temperature 0 would be greedy decoding."
  - question: "What does top-k = 5 do before sampling?"
    options:
      - "Samples five characters at once"
      - "Sets every logit outside the five largest to minus infinity, so only those five can be chosen"
      - "Runs the model five times"
    answer: 1
    explanation: "Top-k cuts off the long tail of unlikely characters, where most of the misspellings come from, while keeping some variety."
  - question: "Why does sample.py refuse a prompt containing a character outside the vocabulary?"
    options:
      - "The tokenizer has no id for it, so it cannot be encoded"
      - "To save time"
      - "Because the model only reads upper-case letters"
    answer: 0
    explanation: "A character tokenizer only knows the 65 characters of its training text. This is one reason real tokenizers start from bytes."
exercises:
  - title: "Top-p sampling"
    prompt: |
      Add a `--top-p` option to `generate`: sort the probabilities, keep the smallest set of
      characters whose probabilities add up to at least p, renormalise, and sample from
      those. Generate with p = 0.9 and compare with top-k = 5.
    hint: "torch.sort, torch.cumsum and masked_fill on the sorted tensor, then scatter back."
    solution: |
      ```python title="top-p inside generate"
      if top_p is not None:
          sorted_logits, order = torch.sort(logits, descending=True)
          cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
          drop = cum - F.softmax(sorted_logits, dim=-1) > top_p   # keep the token that crosses p
          sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
          logits = torch.full_like(logits, float("-inf")).scatter(1, order, sorted_logits)
      ```
      Top-p adapts to the model's confidence: after "To be, or not to b" one or two
      characters cover 90% of the probability, while at the start of a new line many
      characters do. Top-k always keeps exactly k. In practice top-p around 0.9, often with a
      temperature a little below 1, is the most common setting for chat models.
---

Training produced a checkpoint. Now you turn it into something you can play with: a
command-line generator with a prompt, a length and two dials, **temperature** and
**top-k**, that control how adventurous the model is.

## The generator

`sample.py` rebuilds the model from the configuration stored in the checkpoint, loads
the weights, encodes your prompt, calls `generate`, and decodes the result. It refuses
prompts with characters the model has never seen, such as digits other than 3, because a
character tokenizer has no id for them.

```python title="sample.py"
"""Load a trained checkpoint and generate text from a prompt."""
import argparse

import torch

from model import GPT, GPTConfig
from prepare import CharTokenizer
from data import DATA


def load(path: str = "ckpt.pt") -> tuple[GPT, CharTokenizer]:
    ckpt = torch.load(path, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, CharTokenizer.load(DATA / "vocab.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", default="ckpt.pt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    model, tok = load(args.ckpt)
    unknown = sorted(set(args.prompt) - set(tok.chars))
    if unknown:
        raise SystemExit(f"the prompt uses characters the model has never seen: {unknown}")
    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0]))


if __name__ == "__main__":
    main()
```

```bash title="terminal"
uv run sample.py
uv run sample.py --prompt "JULIET:\n" --temperature 0.5
uv run sample.py --top-k 5 --tokens 500
```

`--prompt "ROMEO:\n"` uses a real newline; in most shells you can type the prompt across
two lines inside the quotes.

## What the model writes

With the default temperature of 0.8 and seed 42, MiniBard continues "ROMEO:" like this:

```text title="output (temperature 0.8)"
ROMEO:
Pray, then, name, I was ear of his stay;
A pray this warl him, he was heard comple and land,
To make your morest by honour made with the hand
Than that his for had tyraity tear his grace,
And not so.

PETER:
I know I was so a sidd the have with with
```

This is a model of 820,000 parameters trained for 15 minutes on one million characters.
It has learned the format of a play exactly: a name in capitals, a colon, a newline, lines
of verse that start with capitals, a blank line, then another speaker. Most words are real
English, many phrases sound Elizabethan ("by honour made with the hand", "his grace"), and
the sentences make no sense. That is roughly what a validation loss of 1.68 looks like.

## Temperature

The model's last layer produces logits. Before softmax, `generate` divides them by the
temperature:

- **Temperature 1** samples from the distribution the model learned.
- **Below 1** sharpens it. The gaps between logits grow, so likely characters get more
  likely and unlikely ones almost disappear. Text gets safer and more repetitive.
- **Above 1** flattens it. Unlikely characters get a real chance. Text gets more varied
  and more broken.

`sampling_demo.py` shows the effect on one real prediction:

```python title="sampling_demo.py"
"""How temperature and top-k reshape the next-character distribution."""
import torch
import torch.nn.functional as F

from sample import load

model, tok = load("ckpt.pt")
prompt = "To be, or not to b"
idx = torch.tensor([tok.encode(prompt)])
with torch.no_grad():
    logits, _ = model(idx)
logits = logits[0, -1]


def show(name: str, probs: torch.Tensor) -> None:
    top = torch.topk(probs, 4)
    cells = "  ".join(f"{tok.decode([i])!r} {p:.3f}" for p, i in zip(top.values, top.indices))
    print(f"{name:<18} {cells}   (characters with p > 0.001: {(probs > 0.001).sum().item()})")


print(f"next character after {prompt!r}:")
for t in (0.5, 0.8, 1.0, 1.5):
    show(f"temperature {t}", F.softmax(logits / t, dim=-1))
kth = torch.topk(logits, 3).values[-1]
show("top-k 3", F.softmax(logits.masked_fill(logits < kth, float("-inf")), dim=-1))
```

```text title="output"
next character after 'To be, or not to b':
temperature 0.5    'e' 0.938  'r' 0.024  'l' 0.013  'y' 0.007   (characters with p > 0.001: 8)
temperature 0.8    'e' 0.738  'r' 0.075  'l' 0.050  'y' 0.033   (characters with p > 0.001: 8)
temperature 1.0    'e' 0.611  'r' 0.098  'l' 0.071  'y' 0.051   (characters with p > 0.001: 8)
temperature 1.5    'e' 0.405  'r' 0.120  'l' 0.097  'y' 0.078   (characters with p > 0.001: 18)
top-k 3            'e' 0.783  'r' 0.126  'l' 0.091  'f' 0.000   (characters with p > 0.001: 3)
```

After "To be, or not to b" the model is fairly sure of `e`, 0.61 at temperature 1. At 0.5
that becomes 0.94; at 1.5 it drops to 0.41 and ten more characters pass the 0.001 mark.

Here is the same prompt and seed at two other temperatures:

```text title="output (temperature 0.5)"
ROMEO:
Pray, then I am me mean to heart the sound power
To see of the heart with me of the may come,
And the words of the come to made with the hand
Than that his father, and the tell him shall be forgest,
This part his son hands the shall be the world
That
```

```text title="output (temperature 1.2)"
ROMEO:
Prahn, Gentleman, Ameriue, for hath thou thusmBter.
That mirrich tranious Secent; ham but Grancio,
the's willss.
But my bist by with thou time. His parth, look it,
Tybut you. Will in less, wound sell!

MENENENIUS:
Thereing take,
But of York!
I ANGOUE
```

At 0.5 almost every word is real, but phrases repeat ("of the heart", "the come"). At 1.2
the names drift ("MENENENIUS"), and words break apart ("thusmBter"). There is no right
temperature; it depends on whether you want reliability or variety.

## Top-k

Top-k keeps only the k most likely characters and sets the rest to minus infinity before
softmax. It removes the long tail that produces most misspellings, while still sampling
among the plausible options. In the demo, top-k 3 keeps `e`, `r` and `l` and renormalises
them. Here is top-k 5 at temperature 0.8:

```text title="output (top-k 5)"
ROMEO:
Ay, therefore! I'll not be her hath the day,
Wite a so to him, the day as me of the start
And will the was of his sons friend,
To shall not have hath a crown this, that he
that he deving thou says of him: I did not her to state,
But what the with the
```

A popular alternative is top-p, or nucleus sampling, which keeps the smallest set of
characters whose probabilities add up to p. It adapts to the model's confidence: when one
character is almost certain, it keeps one; when many are plausible, it keeps many. The
exercise has you add it.

## Greedy decoding and why it disappoints

Why sample at all? Why not always take the most likely character? Greedy decoding sounds
safest but tends to fall into loops: once "the the" is likely, it keeps being likely. The
paper in the resources studied this for large models and found the same: the most
probable text is unlike real human text, which is full of mildly surprising choices.
Sampling with a modest temperature and a cut-off tail is the standard compromise.

## Reproducibility

`--seed` fixes PyTorch's random generator, so the same checkpoint, prompt, settings and
seed give the same text on the same machine. Change the seed to see other continuations.
Seeds are useful when you compare settings: change one dial at a time with the seed fixed,
as the examples above do.
