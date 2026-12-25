---
title: "Sentence embeddings"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Explain how a sentence-embedding model turns a ticket into one vector, and why it is trained differently from a classifier"
  - "Reproduce a sentence-transformers embedding by hand with mean pooling and normalisation"
  - "Compare texts with cosine similarity and choose an embedding model for a task"
resources:
  - title: "all-MiniLM-L6-v2 model card"
    url: "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"
    type: documentation
    source: "Hugging Face Hub"
    note: "The embedding model used in this module: 384 dimensions, inputs truncated at 256 word pieces."
  - title: "Semantic search"
    url: "https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html"
    type: documentation
    source: "Sentence Transformers"
    note: "Symmetric and asymmetric search, encode_query and encode_document."
videos:
  - youtubeId: "e9U0QAFbfLI"
    title: "Cosine Similarity, Clearly Explained!!!"
    channel: "StatQuest with Josh Starmer"
    note: "The similarity measure every embedding search in this course uses."
exercises:
  - title: "Which tickets are closest?"
    prompt: |
      Embed the first 300 training tickets with all-MiniLM-L6-v2. For five of them, print the three
      most similar other tickets and their issue ids. How often does the nearest neighbour share the
      ticket's issue? Then find one pair with high similarity but different issues, and explain why
      the model thinks they are alike.
    hint: "model.similarity(emb, emb) gives the full matrix; set the diagonal to -1 before taking the top 3 so a ticket does not find itself."
    solution: |
      ```python
      import torch
      from sentence_transformers import SentenceTransformer

      from data import load_tickets

      rows = load_tickets()["train"].select(range(300))
      texts, issues = list(rows["text"]), list(rows["issue"])
      model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
      emb = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
      sim = model.similarity(emb, emb)
      sim.fill_diagonal_(-1)
      for i in range(5):
          scores, idx = torch.topk(sim[i], 3)
          print(issues[i], "|", texts[i])
          for s, j in zip(scores.tolist(), idx.tolist()):
              print(f"   {s:.2f} {issues[j]} | {texts[j]}")
      ```
      Most neighbours share the issue. The surprising pairs usually share a product name or a
      sign-off ("This is the second time I ask"), which is surface text the model also encodes.
quiz:
  - question: "Why normalise embeddings to length 1?"
    options:
      - "It makes them smaller on disk"
      - "Then the dot product equals cosine similarity, which is fast to compute for many vectors at once"
      - "The model cannot read unnormalised vectors"
    answer: 1
    explanation: "Cosine similarity is the dot product divided by both lengths. With unit vectors the division disappears, so a single matrix multiplication scores a query against the whole index."
  - question: "Why not take the [CLS] vector of a plain pretrained BERT as a sentence embedding?"
    options:
      - "It is too long"
      - "BERT was trained to predict masked words, not to place similar sentences close together, so distances between its vectors carry little meaning"
      - "[CLS] vectors contain only the first word"
    answer: 1
    explanation: "Sentence-embedding models are fine-tuned with a contrastive objective on pairs of related texts. That training is what makes 'close in vector space' mean 'similar in meaning'."
---

The third part of TicketSense finds earlier tickets about the same problem. An agent who sees that
forty customers reported "error E-417 after the update" this week knows at once that it is a bug,
not a one-off, and can reuse the answer that worked. Keyword search finds those tickets only when
customers use the same words. Embeddings find them when customers mean the same thing.

## One vector per text

A **sentence embedding** is a fixed-length vector, for example 384 numbers, that represents a whole
text. A good embedding model places texts with similar meaning close together: "the bulb keeps
going offline" lands near "my Glow Bulb loses connection to the network" and far from "please send
an invoice". Once every ticket is a vector, "find similar tickets" becomes "find nearby vectors",
which is fast even for millions of tickets.

An encoder already produces vectors, one per token. Two steps turn them into one vector per text:

1. **Pooling.** Combine the token vectors. The most common choice is the **mean** over real tokens
   (padding excluded); some models use the `[CLS]` vector instead.
2. **Normalising.** Scale the vector to length 1, so comparing two texts is a dot product.

## Why a special model

You might try this with the DistilBERT you fine-tuned for classification, or with a plain pretrained
BERT. It works poorly. A masked-language model was never trained to make distances meaningful, and a
classifier only learned to separate six queues. **Sentence-transformers** models are encoders
fine-tuned with a **contrastive** objective on very large collections of related pairs (a question and
its answer, two paraphrases, a title and its body): each pair is pulled together and unrelated texts
in the same batch are pushed apart. After that training, nearness means relatedness.

`sentence-transformers/all-MiniLM-L6-v2` is the classic small model: 6 layers, 384 dimensions,
about 90 MB, and fast on a CPU. Its inputs are truncated at 256 word pieces, which is plenty for
tickets. Larger and multilingual models rank higher on benchmarks such as MTEB, at the cost of
speed; module 6 shows how to decide.

## Embeddings by hand

To see that there is no magic, compute an embedding with plain Transformers and compare it with the
library's output:

```python title="embed_by_hand.py"
"""What a sentence-transformers model does inside: run the encoder, average the token vectors, normalize."""
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

NAME = "sentence-transformers/all-MiniLM-L6-v2"
texts = ["My Glow Bulb keeps disconnecting from wifi",
         "the lamp keeps going offline at night",
         "Please send a VAT invoice for my order"]

tokenizer = AutoTokenizer.from_pretrained(NAME)
encoder = AutoModel.from_pretrained(NAME)
batch = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
with torch.no_grad():
    tokens = encoder(**batch).last_hidden_state            # (3 texts, n tokens, 384)
mask = batch["attention_mask"].unsqueeze(-1).float()       # 1 for real tokens, 0 for padding
mean = (tokens * mask).sum(1) / mask.sum(1)                # average over real tokens only
by_hand = F.normalize(mean, dim=-1)

model = SentenceTransformer(NAME)
library = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
print("shape", tuple(by_hand.shape), "max difference", float((by_hand - library).abs().max()))
print("cosine similarities:\n", (by_hand @ by_hand.T).round(decimals=2))
print("model.similarity gives the same:\n", model.similarity(library, library).round(decimals=2))
```

The steps are the ones above: run the encoder, multiply token vectors by the attention mask so
padding contributes nothing, divide the sum by the number of real tokens, and normalise. The
library's `encode` does exactly this for this model, so the maximum difference is a rounding error
(around 1e-7). The two similarity matrices are identical. Read them: the first two texts, both about
a lamp losing its connection, should be clearly more similar to each other than either is to the
invoice request, even though they share almost no words.

## Cosine similarity

Cosine similarity is the cosine of the angle between two vectors: 1 for the same direction, 0 for
unrelated, negative for opposite. It ignores length, which is what you want, because length mostly
reflects how much text there was. For unit vectors it equals the dot product, so scoring one query
against 2,100 tickets is one matrix-vector product. `model.similarity(a, b)` computes the matrix for
you using the similarity function the model was trained with (cosine for this model).

Similarity scores are only comparable within one model. A score of 0.6 can mean "very similar" for
one model and "barely related" for another. Never hard-code a threshold you have not checked on your
own data with your own model.

## Queries and documents

Some tasks are **symmetric**: compare tickets with tickets. Others are **asymmetric**: a short query
("battery dies fast") against long documents. Some embedding models are trained to treat the two
sides differently and expect a prefix such as "query: " on one side. Sentence Transformers handles
this with `encode_query` and `encode_document`, which apply the model's own prompts if it defines
any. `all-MiniLM-L6-v2` defines none, so both behave like `encode`, but using them makes it safe to
switch to a model that needs prompts later. The next lesson uses them.

## Choosing a model

| Need | Consider |
|---|---|
| fast, small, English | `all-MiniLM-L6-v2` (this course) |
| best quality in English, a GPU available | a larger model from the top of the MTEB retrieval table |
| many languages | a multilingual model (check that your languages were in its training data) |
| domain words the model does not know | fine-tune an embedding model on your own pairs, such as tickets that agents merged as duplicates |

Whatever the table says, test on your own queries, as the next lesson does. Benchmarks are averages
over other people's data.

## Storage and dimensions

Each 384-dimension vector in float32 takes 1.5 KB. A million tickets need about 1.5 GB, which still
fits in memory on one server, but larger models with 1,024 dimensions or more quickly need more. Two
techniques reduce that. Some models are trained so that the first dimensions carry most of the
meaning (Matryoshka embeddings), and Sentence Transformers can cut vectors to a shorter length with
the `truncate_dim` argument when loading or encoding. And vectors can be stored at lower precision:
`encode(..., precision="int8")` or binary quantisation trade a little accuracy for a large saving.
Measure precision@k before and after either change, as you will with the evaluation in the next
lesson.

## When to fine-tune an embedding model

A general model knows English, not Lumio. It may not know that "the mini" is a hub or that E-417 is a
firmware error. If search quality matters and you have pairs of texts that should be close (tickets
agents marked as duplicates, a ticket and the help article that solved it), fine-tuning the embedding
model on those pairs with a contrastive loss usually gives a clear gain. Sentence Transformers has a
trainer for exactly this. Start with the general model, build the evaluation first, and fine-tune
only when the evaluation shows the general model is the bottleneck.

### Key takeaways

- A sentence embedding is pooled, normalised token vectors from an encoder trained contrastively.
- Mean pooling over real tokens plus normalisation reproduces the library's output exactly.
- With unit vectors, cosine similarity is a dot product, so search is a matrix product.
- Use `encode_query` and `encode_document` so you can switch to models with prompts.
