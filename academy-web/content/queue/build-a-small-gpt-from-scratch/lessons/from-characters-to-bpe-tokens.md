---
title: "From characters to byte-pair encoding"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Train a byte-pair encoding tokenizer from scratch and use it to encode and decode text"
  - "Compare characters and BPE tokens on sequence length, vocabulary size and what the model must learn"
  - "Plan the changes needed to train MiniBard on BPE tokens"
resources:
  - title: "Neural Machine Translation of Rare Words with Subword Units"
    url: "https://arxiv.org/abs/1508.07909"
    type: paper
    source: "Sennrich, Haddow and Birch, 2016"
    note: "The paper that brought byte-pair encoding to neural language models."
  - title: "tiktoken"
    url: "https://github.com/openai/tiktoken"
    type: repository
    source: "OpenAI"
    note: "A fast BPE tokenizer with the GPT-2 and later vocabularies, for the capstone."
  - title: "minbpe"
    url: "https://github.com/karpathy/minbpe"
    type: repository
    source: "Andrej Karpathy"
    note: "Minimal, readable BPE code with regex pre-splitting, the next step after this lesson."
videos:
  - youtubeId: "zduSFxRajkE"
    title: "Let's build the GPT Tokenizer"
    channel: "Andrej Karpathy"
quiz:
  - question: "What does one BPE training step do?"
    options:
      - "Deletes the rarest character"
      - "Finds the most frequent adjacent pair of tokens and replaces it everywhere with one new token"
      - "Splits every word into characters"
    answer: 1
    explanation: "Each merge adds one token to the vocabulary and shortens the sequence wherever that pair appears."
  - question: "Why does BPE start from bytes instead of characters?"
    options:
      - "Bytes are faster to type"
      - "Any text in any language or with emoji is a sequence of UTF-8 bytes, so there is never an unknown character"
      - "Characters cannot be merged"
    answer: 1
    explanation: "With 256 byte tokens as the base vocabulary, every possible string can be encoded, which a character vocabulary built from one corpus cannot promise."
exercises:
  - title: "How many merges?"
    prompt: |
      Train the BPE tokenizer with 100, 500 and 1,000 merges on the same 200,000 characters,
      and measure characters per token on the held-out 20,000 characters each time. Plot or
      tabulate the result. What happens to the gain per extra merge, and what does a bigger
      vocabulary cost the GPT?
    hint: "Each run of bpe.py's training takes a few seconds per hundred merges."
    solution: |
      Characters per token rises quickly at first and then flattens: early merges capture
      very common pairs like "e " and "th", later ones capture whole but rarer words. With
      the lesson's settings, 100 merges give 1.61 characters per token, 500 give 2.29 and
      1,000 give 2.67: the first 400 extra merges add 0.68, the next 500 only 0.38. Each extra token adds
      a row to the embedding and the output head (128 parameters each here, 768 in GPT-2
      small) and spreads the training data over more targets, so each rare token is seen
      less often. Real tokenizers use tens of thousands of merges because they train on
      billions of tokens; on one million characters, a vocabulary of a few hundred to a few
      thousand is about right.
---

MiniBard reads one character at a time. That kept everything visible, but it is not how
production models read. GPT-2, Claude and their relatives use **subword** tokens made by
byte-pair encoding (BPE), so common words are single tokens and rare words are a few
pieces. In this last lesson you train a small BPE tokenizer on Shakespeare and see what
changes when a model reads tokens instead of characters.

## The algorithm

BPE is a short loop:

1. Encode the training text as UTF-8 bytes. The starting vocabulary is the 256 possible
   byte values, so any text in any language can be represented.
2. Count every adjacent pair of tokens.
3. Take the most frequent pair, give it a new token id, and replace every occurrence.
4. Repeat for as many merges as you want vocabulary entries beyond 256.

To **encode** new text, start from its bytes and apply the learned merges in the order
they were learned. To **decode**, look up the bytes of each token and join them.

Here it is in about 60 lines:

```python title="bpe.py"
"""A tiny byte-pair encoding (BPE) tokenizer, trained from scratch, to compare with characters."""
from collections import Counter
from pathlib import Path


def pair_counts(ids: list[int]) -> Counter:
    return Counter(zip(ids, ids[1:]))


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, num_merges: int) -> None:
        ids = list(text.encode("utf-8"))
        for k in range(num_merges):
            counts = pair_counts(ids)
            pair = max(counts, key=counts.get)
            new_id = 256 + k
            ids = merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            counts = pair_counts(ids)
            # apply the earliest-learned merge that appears in the text
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


if __name__ == "__main__":
    text = Path("data/input.txt").read_text(encoding="utf-8")
    sample = text[:200_000]
    tok = BPETokenizer()
    tok.train(sample, num_merges=500)
    learned = [tok.vocab[256 + k].decode("utf-8", errors="replace") for k in range(500)]
    print("first 10 merges:", learned[:10])
    print("some later tokens:", learned[490:500])
    check = text[200_000:220_000]
    ids = tok.encode(check)
    print(f"held-out text: {len(check):,} characters -> {len(ids):,} BPE tokens "
          f"({len(check) / len(ids):.2f} characters per token)")
    print("round trip ok:", tok.decode(ids) == check)
```

```bash title="terminal"
uv run bpe.py
```

```text title="output"
first 10 merges: ['e ', 'th', 't ', 's ', 'ou', 'd ', ', ', 'er', 'an', 'in']
some later tokens: ['In ', 'Rome', 'ence', ' A', 'whi', "o' the ", 's of ', 'cur', 'you have ', 'ey']
held-out text: 20,000 characters -> 8,736 BPE tokens (2.29 characters per token)
round trip ok: True
```

## Reading the merges

The first merges are pieces of the most common English patterns: `e ` (an e at the end
of a word), `th`, `t `, `s `, `ou`. By merge 490, tokens are whole words and phrases from
the plays: `Rome`, `you have `, `o' the `. The tokenizer has discovered words without
being told what a word is, purely from counts.

The held-out check is important. On 20,000 characters the tokenizer has never seen, it
produces 8,736 tokens, 2.29 characters per token, and decodes them back to exactly the
original text. A real tokenizer must be lossless.

## What changes for the model

Swapping characters for BPE tokens changes three things:

- **Sequences get shorter.** With 2.29 characters per token, the same block of 128
  positions covers about 290 characters instead of 128. The model sees more context for
  the same attention cost, and attention cost grows with the square of the length.
- **The vocabulary gets larger.** 756 tokens instead of 65 means a larger embedding and
  output head, and a uniform guess now scores ln(756) ≈ 6.63 instead of 4.17. Losses are
  no longer comparable with the character model's: compare **bits per character** instead,
  by multiplying the per-token loss by tokens per character and dividing by ln(2).
- **The model learns less spelling and more meaning.** It no longer has to learn that
  `Rome` is spelled R-o-m-e every time; it learns how the token `Rome` is used.

BPE also brings its own quirks, which the video for this lesson covers in depth: the same
word gets different tokens with and without a leading space, numbers split in odd places,
and models struggle with tasks like reversing or counting the letters of a word, because
they never see the letters. Many famous LLM oddities are tokenizer effects.

## Real tokenizers add a pre-split

Production BPE tokenizers first split text with a regular expression, so merges never
cross word, number or punctuation boundaries, and they train on far more data. GPT-2's
vocabulary has 50,257 tokens; recent models use 100,000 to 200,000. The
[tiktoken](https://github.com/openai/tiktoken) library ships such vocabularies and
encodes millions of tokens per second, and it is a good choice for the capstone.

## Training MiniBard on BPE

You have everything you need to try it. The changes are small:

1. In `prepare.py`, train the BPE tokenizer (or load a tiktoken encoding), encode the
   corpus with it, and save the vocabulary size.
2. Set `vocab_size` in `GPTConfig` from the tokenizer instead of 65.
3. In `sample.py`, decode with the BPE tokenizer.

Nothing in `model.py` or `train.py` changes, because neither knows what a token is.
That separation, a tokenizer that turns text into ids and a model that only sees ids, is
how every large language model is built.

## Where to go next

You have built and trained a GPT end to end. The capstone asks you to take it further on
data of your choice. After that, natural next steps are: a key-value cache to make
generation fast, rotary position embeddings, mixed-precision training on a GPU, and
reading the nanoGPT and GPT-2 reproduction code, which you can now follow line by line.
