---
title: "Characters, tokens and training batches"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Build a character-level tokenizer that encodes text to integers and decodes it back"
  - "Split a corpus into training and validation sets and save them as tensors"
  - "Draw random batches of inputs and shifted targets for next-token prediction"
resources:
  - title: "Tiny Shakespeare (char-rnn data)"
    url: "https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare"
    type: dataset
    source: "Andrej Karpathy, char-rnn"
    note: "About 1.1 million characters of Shakespeare's plays in one text file."
  - title: "torch.Tensor reference"
    url: "https://docs.pytorch.org/docs/stable/tensors.html"
    type: documentation
    source: "PyTorch"
    note: "Data types, indexing and stacking, used throughout the course."
quiz:
  - question: "Why do we keep a validation split that the model never trains on?"
    options:
      - "To make training faster"
      - "To measure how well the model predicts text it has not memorised"
      - "Because PyTorch requires two tensors"
    answer: 1
    explanation: "Training loss can keep falling while the model memorises. Validation loss tells you whether it is actually getting better at unseen text."
  - question: "In a batch with block_size 8, how many next-token training examples does one row give?"
    options:
      - "1"
      - "8"
      - "64"
    answer: 1
    explanation: "Each of the 8 positions predicts the token after it, using all the tokens up to and including itself."
  - question: "What is the relationship between x and y returned by get_batch?"
    options:
      - "They are two unrelated random chunks"
      - "y is x shifted one position to the left, so y[t] is the token that follows x[t]"
      - "y is x reversed"
    answer: 1
    explanation: "Both come from the same slice of text; y starts one token later."
exercises:
  - title: "How big is a context?"
    prompt: |
      Change `block_size` in the `data.py` demo to 32 and print the first row of `x` decoded
      as text. Then count how many different starting positions `get_batch` can choose from
      in the training split. Why must the start be less than `len(ids) - block_size`?
    hint: "y needs one more token than x."
    solution: |
      The decoded row is a 32-character snippet of a play, for example part of a line of
      dialogue. There are 1,003,854 - 32 = 1,003,822 possible starts. The start must be
      below len(ids) - block_size because y takes the slice [s + 1, s + block_size + 1),
      which would run past the end of the tensor for a later start.
---

Before any neural network, you need data in the shape a network expects: integers in
tensors. In this lesson you download Tiny Shakespeare, build a tokenizer, split the data
and write the function that every training step will call to get a batch.

## Set up the project

Make one folder for the whole course. The commands use [uv](https://docs.astral.sh/uv/),
but plain `pip` in a virtual environment works too.

```bash title="terminal"
uv init minibard && cd minibard
uv add torch
mkdir data
```

PyTorch picks the right build for your machine. On a laptop without a GPU it installs the
CPU version, which is all this course needs.

## A character tokenizer

The vocabulary is simply every distinct character in the text, sorted. Each character's
position in that sorted list is its id. Encoding maps characters to ids and decoding maps
them back, so `decode(encode(s)) == s` for any string made of known characters.

Character tokenizers are tiny and transparent, but they make sequences long: one word is
five or six tokens. Production models use subword tokenizers such as byte-pair encoding,
which you build in the last lesson of the course and compare with this one.

`prepare.py` downloads the text once, builds the tokenizer, encodes the whole corpus,
splits it 90/10 into training and validation data and saves both as tensors together
with the vocabulary:

```python title="prepare.py"
"""Download Tiny Shakespeare and turn it into integer token ids."""
import json
import urllib.request
from pathlib import Path

import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA = Path("data")


class CharTokenizer:
    """Maps each distinct character to an integer and back."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.chars))

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        tok = cls("")
        tok.chars = json.loads(path.read_text())
        tok.stoi = {ch: i for i, ch in enumerate(tok.chars)}
        tok.itos = {i: ch for ch, i in tok.stoi.items()}
        return tok


def main() -> None:
    DATA.mkdir(exist_ok=True)
    raw = DATA / "input.txt"
    if not raw.exists():
        urllib.request.urlretrieve(URL, raw)
    text = raw.read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(ids))
    torch.save(ids[:n], DATA / "train.pt")
    torch.save(ids[n:], DATA / "val.pt")
    tok.save(DATA / "vocab.json")
    print(f"characters: {len(text):,}  vocab: {tok.vocab_size}")
    print(f"train tokens: {n:,}  val tokens: {len(ids) - n:,}")
    print("vocab:", repr("".join(tok.chars)))
    print("encode('hii there') ->", tok.encode("hii there"))
    print("decode back       ->", tok.decode(tok.encode("hii there")))


if __name__ == "__main__":
    main()
```

Run it:

```bash title="terminal"
uv run prepare.py
```

```text title="output"
characters: 1,115,394  vocab: 65
train tokens: 1,003,854  val tokens: 111,540
vocab: "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
encode('hii there') -> [46, 47, 47, 1, 58, 46, 43, 56, 43]
decode back       -> hii there
```

Notice the vocabulary: a newline, a space, some punctuation, the digit 3, and upper and
lower case letters. The newline is id 0, which is handy later: you can start generation
from a single newline.

We split by position, not at random. The validation set is the last tenth of the file,
a stretch of plays the model never sees. A random split of characters would leak almost
every validation sentence into training through its neighbours.

## Batches of inputs and targets

The model never reads the whole corpus at once. Each training step takes a **batch** of
short chunks. A chunk has `block_size` tokens, the longest context the model may use.
For each chunk we also need its targets: the same chunk shifted one token to the left.

`data.py` loads the saved tensors and draws batches:

```python title="data.py"
"""Load the prepared token ids and draw random training batches."""
from pathlib import Path

import torch

from prepare import CharTokenizer

DATA = Path("data")


def load_splits() -> tuple[torch.Tensor, torch.Tensor, CharTokenizer]:
    train = torch.load(DATA / "train.pt")
    val = torch.load(DATA / "val.pt")
    tok = CharTokenizer.load(DATA / "vocab.json")
    return train, val, tok


def get_batch(ids: torch.Tensor, block_size: int, batch_size: int,
              generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return inputs x and targets y, each of shape (batch_size, block_size).

    y is x shifted one position to the left: y[b, t] is the token that follows x[b, :t+1].
    """
    starts = torch.randint(len(ids) - block_size, (batch_size,), generator=generator)
    x = torch.stack([ids[s:s + block_size] for s in starts])
    y = torch.stack([ids[s + 1:s + block_size + 1] for s in starts])
    return x, y


if __name__ == "__main__":
    train, val, tok = load_splits()
    g = torch.Generator().manual_seed(1337)
    x, y = get_batch(train, block_size=8, batch_size=2, generator=g)
    print("x:", x.tolist())
    print("y:", y.tolist())
    for t in range(4):
        context, target = x[0, :t + 1], y[0, t]
        print(f"when the context is {tok.decode(context)!r:12} the next character is {tok.decode([target])!r}")
```

```bash title="terminal"
uv run data.py
```

```text title="output"
x: [[24, 43, 58, 5, 57, 1, 46, 43], [44, 53, 56, 1, 58, 46, 39, 58]]
y: [[43, 58, 5, 57, 1, 46, 43, 39], [53, 56, 1, 58, 46, 39, 58, 1]]
when the context is 'L'          the next character is 'e'
when the context is 'Le'         the next character is 't'
when the context is 'Let'        the next character is "'"
when the context is "Let'"       the next character is 's'
```

The printout shows the key idea of training a GPT. One row of 8 tokens holds 8 training
examples, each with a longer context than the last. The model learns to predict from a
context of one character up to `block_size` characters, which is exactly what it needs
at generation time, when the context starts short and grows.

## Shapes to remember

Almost every bug in this course is a shape bug, so keep these names in mind:

- **B**, the batch size: how many chunks in a batch (32 in training).
- **T**, the time dimension: how many positions in each chunk (up to `block_size`).
- **C**, the channels: the size of the vector that represents each token (128 later).
- **V**, the vocabulary size: 65.

`x` and `y` are both `(B, T)` tensors of integers. By the end of module 4, the model
turns `x` into logits of shape `(B, T, V)`, one distribution over the next character for
every position of every chunk.

The random generator argument in `get_batch` is only there so the demo prints the same
batch every time. During training we let PyTorch's global seed drive it.

## Why not read the text in order?

You could walk through the corpus from start to finish in chunks. Random chunks are
better for two reasons. Each batch mixes different plays and characters, so the gradient
is a fairer estimate of the whole data set, and the model cannot learn anything from the
order of the batches. With a million training tokens and chunks of 128, 3,000 steps of 32
chunks cover the data about 12 times over, each time from different offsets.
