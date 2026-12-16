---
title: "Reading loss curves: underfitting, overfitting and dropout"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Plot training and validation loss and tell underfitting from overfitting"
  - "Run a controlled experiment that changes one setting and measure its effect on validation loss"
  - "Decide what to change next: model size, training length, dropout or data"
resources:
  - title: "Dropout: A Simple Way to Prevent Neural Networks from Overfitting"
    url: "https://jmlr.org/papers/v15/srivastava14a.html"
    type: paper
    source: "Srivastava et al., JMLR 2014"
    note: "The original dropout paper."
  - title: "Scaling Laws for Neural Language Models"
    url: "https://arxiv.org/abs/2001.08361"
    type: paper
    source: "Kaplan et al., OpenAI, 2020"
    note: "How loss falls with model size, data and compute; why big models need big data."
  - title: "A Recipe for Training Neural Networks"
    url: "https://karpathy.github.io/2019/04/25/recipe/"
    type: article
    source: "Andrej Karpathy"
    note: "A practical checklist for debugging and improving training runs."
quiz:
  - question: "Train loss is 1.2 and still falling; validation loss has risen from 1.65 to 1.80. What is happening?"
    options:
      - "Underfitting: the model needs to be bigger"
      - "Overfitting: the model is memorising the training text, and the best checkpoint is from before the rise"
      - "The learning rate is too low"
    answer: 1
    explanation: "A widening gap with validation loss going up is the signature of overfitting. Stop earlier, add regularisation or get more data."
  - question: "Both train and validation loss are 2.4 and flat. What is the most promising change?"
    options:
      - "More dropout"
      - "A model with more capacity, such as more layers, more width or a longer context"
      - "A smaller learning rate"
    answer: 1
    explanation: "Equal, flat losses mean the model cannot fit even the training data: it underfits. Regularisation would make that worse."
exercises:
  - title: "Bigger or longer?"
    prompt: |
      With the same 3,000 steps, train two variants: one with `--n-layer 6 --n-embd 192 --n-head 6`
      and one with the default size but `--block-size 256`. Plot all three logs with
      `plot_log.py`, and record final train loss, validation loss, gap and wall-clock time.
      Which change helped validation loss more per minute of training?
    hint: "Each run prints its time in the last column. Keep the seed the same."
    solution: |
      Expect the wider and deeper model to reach a lower training loss and a wider gap, and
      to take roughly two to three times as long per step; on one million characters its
      validation gain is modest and it starts to overfit late in training. The longer
      context costs about twice as much per step and helps less than you might hope, because
      a model this small cannot yet use much more than a line of context. Your exact numbers
      depend on your hardware; the method, one change at a time with everything else fixed,
      is the point.
---

`train.py` prints two numbers every 250 steps. Learning to read them is the most useful
skill in deep learning, because it tells you what to change next. In this lesson you plot
your run, compare it with a run without dropout, and learn the three patterns to look for.

## Plot the curves

Save each run's output to a file, then plot one or more logs on the same axes:

```bash title="terminal"
uv add matplotlib
uv run train.py | tee logs_main.txt
uv run train.py --dropout 0.0 --out ckpt_nodrop.pt | tee logs_nodrop.txt
uv run plot_log.py logs_main.txt logs_nodrop.txt
```

```python title="plot_log.py"
"""Plot train and validation loss from one or more train.py logs."""
import re
import sys

import matplotlib.pyplot as plt

LINE = re.compile(r"step\s+(\d+)\s+train ([\d.]+)\s+val ([\d.]+)")


def read(path: str) -> tuple[list[int], list[float], list[float]]:
    steps, train, val = [], [], []
    for line in open(path):
        if m := LINE.search(line):
            steps.append(int(m[1]))
            train.append(float(m[2]))
            val.append(float(m[3]))
    return steps, train, val


if __name__ == "__main__":
    for path in sys.argv[1:]:
        steps, train, val = read(path)
        line, = plt.plot(steps, val, label=f"{path} val")
        plt.plot(steps, train, "--", color=line.get_color(), label=f"{path} train")
        gap = val[-1] - train[-1]
        print(f"{path}: final train {train[-1]:.3f}  val {val[-1]:.3f}  gap {gap:.3f}  best val {min(val):.3f}")
    plt.axhline(2.48, color="gray", lw=0.8, label="bigram val")
    plt.ylim(1.3, 2.6)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.savefig("loss.png", dpi=120)
    print("saved loss.png")
```

## Three patterns

**Underfitting.** Training and validation loss are close together and both high. The
model cannot even fit the text it trains on. The bigram model is the clear case: 2.48 on
both splits, flat. The fix is more capacity: more layers, more width, a longer context,
or simply more training steps if the loss is still falling.

**A healthy gap.** Training loss is a little below validation loss and both are falling.
The model does slightly better on text it has seen, which is normal and expected. Your
main run ends here: train 1.48, validation 1.68, a gap of 0.19, with validation still
improving at step 3,000.

**Overfitting.** Training loss keeps falling, but validation loss flattens and then rises.
The model is memorising the particular lines of the training plays instead of learning
patterns that carry over. The checkpoint logic in `train.py` protects you here: it keeps
the weights from the best validation step, not the last step.

## An experiment: what does dropout do?

The default configuration uses a dropout of 0.1. To find out whether that helps, run the
same training with dropout switched off and everything else identical, seed included.
Here are the two runs:

```text title="output"
logs_main.txt: final train 1.483  val 1.677  gap 0.194  best val 1.677
logs_nodrop.txt: final train 1.337  val 1.555  gap 0.218  best val 1.555
saved loss.png
```

The result may surprise you. Without dropout, the validation loss ends at 1.555, 0.12
better than the default run's 1.677. Dropout did what it promises in one sense: the gap
between train and validation is a little narrower with it, 0.19 against 0.22. But it
slowed learning so much that both losses ended higher. In both runs the validation loss
was still falling at the last evaluation, so after 3,000 steps this model is nowhere near
memorising the text. Dropout is a cure for overfitting, and MiniBard is not yet
overfitting.

So for the default 3,000-step run, `--dropout 0.0` is the better setting. That would likely
change with much longer training or a much larger model on the same million characters,
where the gap keeps growing; then dropout is worth measuring again. The course keeps 0.1 as
the default so that you find this out from your own logs, which is the habit that matters.

This is how you should make every change to a model: one setting at a time, everything
else fixed, judged on validation loss, never on training loss. The exercise applies the
same method to model size and context length.

## How long to train, how big to build

Two forces pull against each other:

- A **bigger model** fits the training data better and, given enough data, generalises
  better too. But on a fixed data set it reaches the point of memorising sooner.
- **More data** delays overfitting. One million characters is very little: GPT-2 small
  saw 10 billion tokens, about 80 tokens for every parameter, while MiniBard sees about 12
  million characters over training, roughly 15 per parameter, and every one of them is a
  repeat after the first pass.

The scaling-law paper in the resources measured this balance for language models: loss
falls smoothly and predictably as model size, data and compute grow together, and growing
only one of them soon stops paying. For MiniBard, the cheapest way to a better model is
more text, for example all of Shakespeare's works rather than a selection, followed by a
somewhat larger model trained for longer.

## A short debugging checklist

When a run looks wrong, check these in order:

1. **Loss at step 0** should be near ln(vocab size). Far above means a bad
   initialisation; far below means the model can see its answers.
2. **Can it overfit one batch?** Train on a single fixed batch for 200 steps. The loss
   should fall close to zero. If it cannot, there is a bug in the model or the loop.
3. **Training loss falls, but very slowly** often means the learning rate is too low or
   the schedule decays too early.
4. **Loss spikes or becomes nan** usually means the learning rate is too high or gradient
   clipping is missing.
5. **Train loss near zero on a large data set** almost always means a mask bug: the model
   is reading the next token.

## Reading samples as a check

Numbers are the main signal, but read samples too. Point `sample.py --ckpt` at a copy of
an early checkpoint and at the final one: as the loss falls you see spaces and capitals
come first, then real short words, then lines that scan like verse with real speaker names.
If the loss improves but the samples do not, check that you are sampling from the
checkpoint you think you are.
