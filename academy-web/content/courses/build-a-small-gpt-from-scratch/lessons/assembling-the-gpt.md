---
title: "Assembling the GPT"
type: handsOn
estimatedMinutes: 65
objectives:
  - "Combine token embeddings, position embeddings, transformer blocks and an output head into a GPT"
  - "Explain weight tying and why a small initialisation starts the loss near the uniform guess"
  - "Generate from a model whose context is limited to block_size tokens"
resources:
  - title: "Language Models are Unsupervised Multitask Learners (GPT-2), section 2.3"
    url: "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"
    type: paper
    source: "Radford et al., OpenAI, 2019"
    note: "The architecture changes GPT-2 made: pre-norm blocks and a final LayerNorm, both used here."
  - title: "Using the Output Embedding to Improve Language Models"
    url: "https://arxiv.org/abs/1608.05859"
    type: paper
    source: "Press and Wolf, 2016"
    note: "The paper behind weight tying between the input embedding and the output layer."
videos:
  - youtubeId: "kCc8FmEb1nY"
    title: "Let's build GPT: from scratch, in code, spelled out."
    channel: "Andrej Karpathy"
quiz:
  - question: "Why does the GPT need position embeddings?"
    options:
      - "Attention on its own treats the context as an unordered set, so the model would not know which character came just before"
      - "To make the vocabulary larger"
      - "To apply the causal mask"
    answer: 0
    explanation: "Attention weights depend only on query·key scores. Adding a learned vector for each position lets queries and keys encode where a token is."
  - question: "What does weight tying share between the embedding and the output head?"
    options:
      - "The LayerNorm gains"
      - "One matrix that both turns token ids into vectors and turns final vectors into logits"
      - "The causal mask"
    answer: 1
    explanation: "head.weight = tok_emb.weight makes the two layers the same 65 × 128 matrix, saving parameters and helping both learn."
  - question: "Why does generate crop the context to the last block_size tokens?"
    options:
      - "To save disk space"
      - "Because the position embedding table only has block_size rows, so a longer input has no position vectors"
      - "Because the mask would leak otherwise"
    answer: 1
    explanation: "The model was built for at most block_size positions. Generation can go on for any length, but each step only looks at the most recent block_size tokens."
exercises:
  - title: "Your GPT at initialisation"
    prompt: |
      Change the initialisation in `_init_weights` from a standard deviation of 0.02 to 1.0
      and run `model.py` again. What is the loss at initialisation now, and why does it
      matter for the first steps of training?
    hint: "Compare with the bigram model, which started at 4.7."
    solution: |
      With std 1.0 the logits are huge and random, so the model is confidently wrong and the
      initial loss jumps far above 4.17, to about 28.8 with the demo's seed. Training would then spend its first hundreds of steps just shrinking the logits
      instead of learning anything about Shakespeare, and large early gradients can
      destabilise it. With std 0.02 the logits start near zero, every character gets about
      the same probability, and the loss starts at 4.21, almost exactly the uniform 4.17.
---

You have every part: a tokenizer and batches, a training loop, attention, and the block.
This lesson puts them together into `model.py`, a complete GPT of about 820,000
parameters. The interface is the one the bigram model had, so training and generation
code barely changes.

## From ids to vectors: two embeddings

The model's input is a `(B, T)` tensor of character ids. Two lookup tables turn it into
vectors:

- The **token embedding** `tok_emb` has a 128-dimensional learned vector for each of the
  65 characters. Similar characters, such as vowels, end up with similar vectors.
- The **position embedding** `pos_emb` has a learned vector for each of the 128 positions
  in a block.

The two are added. Without the position part, attention would see the context as a bag
of characters: "dog" and "god" would look the same to every head, because softmax over
query·key scores does not care about order. With it, a head can learn queries such as
"find the position just before me". The original transformer used fixed sine waves for
positions; GPT-2 learns them, and so does your model. Many recent models use rotary
position embeddings, which rotate queries and keys instead; the idea is the same.

## The stack and the head

The embedded input goes through `n_layer` blocks in an `nn.Sequential`, then a final
LayerNorm, then a linear **head** that maps each 128-dimensional vector to 65 logits. The
output has shape `(B, T, 65)`: a next-character distribution for every position, exactly
what the bigram model produced. The loss is computed the same way too.

Here is the full file:

```python title="model.py"
"""A small GPT: token and position embeddings, a stack of transformer blocks, and a language-model head."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import CausalSelfAttention


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 128     # longest context the model can see
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class MLP(nn.Module):
    """A per-position feed-forward network: widen four times, apply GELU, project back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Communication (attention) followed by computation (MLP), each wrapped in a residual connection."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-norm: normalise the input to each sub-layer
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight          # weight tying: one matrix to read and write tokens
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"context of {T} is longer than block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))   # (B, T, C)
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))                      # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None):
        for _ in range(max_new_tokens):
            context = idx[:, -self.cfg.block_size:]            # crop to the last block_size tokens
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, num_samples=1)], dim=1)
        return idx


if __name__ == "__main__":
    torch.manual_seed(1337)
    model = GPT(GPTConfig())
    x = torch.randint(0, 65, (2, 16))
    y = torch.randint(0, 65, (2, 16))
    logits, loss = model(x, y)
    print(f"parameters: {model.num_params():,}")
    print("logits shape:", tuple(logits.shape))
    print(f"loss at initialisation: {loss.item():.3f} (uniform guess is 4.174)")
```

```bash title="terminal"
uv run model.py
```

```text title="output"
parameters: 818,048
logits shape: (2, 16, 65)
loss at initialisation: 4.207 (uniform guess is 4.174)
```

## Weight tying

The token embedding turns ids into vectors. The head turns vectors into scores over ids.
These are mirror images, so GPT-2 uses one matrix for both: `self.head.weight =
self.tok_emb.weight`. A character's output score is then the dot product of the final
vector with that character's own embedding. Tying saves parameters (8,320 here, 38
million in GPT-2 small) and usually improves the validation loss a little, because every
training signal to the head also trains the embedding.

Notice the head has `bias=False`. A bias would let the model learn character frequencies
without the embedding; it is left out to keep the tie clean, as in GPT-2.

## Initialisation

`_init_weights` sets every linear and embedding weight from a normal distribution with
standard deviation 0.02 and every bias to zero, the GPT-2 recipe. Small weights mean the
logits start close to zero, every character gets about the same probability, and the
initial loss is 4.21, almost exactly the uniform 4.17. Compare the bigram model, whose
default initialisation started it at 4.7. The exercise shows what happens with large
weights.

The smoke test uses random targets on purpose. With weight tying, feeding the input
itself as the target gives a misleadingly low loss at initialisation, because each
position's vector already resembles its own token's embedding.

## Generating with a limited context

`generate` works like the bigram version with two changes:

- It **crops** the context to the last `block_size` tokens before each step, because the
  position table has only 128 rows. The model can write a page, but at each step it reads
  only the most recent 128 characters.
- It takes **temperature** and **top-k** arguments, which reshape the distribution before
  sampling. Module 6 is about these.

Generation is slow in this simple form, because each new token re-runs the model on the
whole context. Production systems cache each layer's keys and values so that each step
only computes the newest position. For 128 characters on a CPU the simple form is fine.

## Counting parameters

The 818,048 parameters break down as follows:

| Part | Parameters |
| --- | --- |
| Token embedding (shared with the head) | 8,320 |
| Position embedding | 16,384 |
| 4 blocks × 198,272 | 793,088 |
| Final LayerNorm | 256 |
| **Total** | **818,048** |

Almost everything is in the blocks, and two thirds of each block is its MLP. GPT-2 small
has the same structure with 12 blocks of width 768 and a vocabulary of 50,257 BPE tokens:
124 million parameters.

The video for this lesson builds this very architecture live, in a notebook, from the
bigram model up, and it is the main inspiration for this course's project. Watch the
second half, from self-attention onwards, now that you have written each part yourself.
