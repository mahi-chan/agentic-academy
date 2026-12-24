---
title: "How transformers read text"
type: concept
estimatedMinutes: 40
objectives:
  - "Explain how a subword tokenizer turns a sentence into ids, and why the same tokenizer must be used at training and inference time"
  - "Read input_ids, attention_mask, offsets and word ids for a batch of support tickets"
  - "Tell encoder, decoder and encoder-decoder models apart, and say which one fits classification, tagging and embeddings"
resources:
  - title: "LLM Course: Tokenizers"
    url: "https://huggingface.co/learn/llm-course/en/chapter2/4?fw=pt"
    type: course
    source: "Hugging Face"
    note: "Word, character and subword tokenization, with short videos for each."
  - title: "LLM Course: Transformer architectures"
    url: "https://huggingface.co/learn/llm-course/en/chapter1/6?fw=pt"
    type: course
    source: "Hugging Face"
    note: "Encoders, decoders and sequence-to-sequence models side by side."
videos:
  - youtubeId: "VFp38yj8h3A"
    title: "Tokenizers Overview"
    channel: "Hugging Face"
    note: "A short tour of what a tokenizer does before the model sees anything."
  - youtubeId: "zHvTiHr506c"
    title: "Subword-based tokenizers"
    channel: "Hugging Face"
    note: "Why subwords beat whole words and single characters."
exercises:
  - title: "Count the pieces"
    prompt: |
      Run tokens_demo.py on five tickets of your own that contain a product name, an order id
      such as LM-48213 and an error code such as E-417. Which words become more than one token?
      Then load "distilbert/distilbert-base-cased" instead and compare: does keeping capitals
      change how many pieces the product names get?
    hint: "Count tokens with `len(tokenizer.tokenize(text))` and print `tokenizer.tokenize(text)` to see the pieces."
    solution: |
      ```python
      from transformers import AutoTokenizer

      texts = ["My Lumio Hub Mini shows E-417", "Where is order LM-48213?"]
      for name in ["distilbert/distilbert-base-uncased", "distilbert/distilbert-base-cased"]:
          tok = AutoTokenizer.from_pretrained(name)
          for t in texts:
              print(name.split("/")[1], len(tok.tokenize(t)), tok.tokenize(t))
      ```
      Ids and codes split into several pieces in both. Brand names that are not English words
      also split, and the cased vocabulary often splits them differently because "Lumio" and
      "lumio" are different strings to it.
quiz:
  - question: "Why must you load the tokenizer from the same checkpoint as the model?"
    options:
      - "The model's embedding table is indexed by that tokenizer's ids; another vocabulary maps words to the wrong rows"
      - "Tokenizers from other checkpoints are slower"
      - "Hugging Face refuses to load a model without its own tokenizer"
    answer: 0
    explanation: "Id 2154 means one particular piece in one vocabulary. With a different tokenizer the model receives valid numbers that point at the wrong embeddings, and it fails silently."
  - question: "What does the attention mask tell the model?"
    options:
      - "Which words are important for the label"
      - "Which positions hold real tokens and which are padding to ignore"
      - "Which tokens start a new word"
    answer: 1
    explanation: "Padding makes every row in a batch the same length. The mask is 1 for real tokens and 0 for padding, so attention never looks at the filler."
---

A support ticket reaches you as a string: "My Lumio Hub shows error E-417 since the update!". A
transformer model cannot read strings. It reads lists of integers, and it was trained on lists made
by one particular tokenizer. Before you fine-tune anything in this course you need a clear picture
of that step, because most confusing bugs in NLP code start there: an entity label that lands on the
wrong piece, a batch that silently truncates long tickets, a model that gets ids from the wrong
vocabulary.

## From text to ids

A tokenizer does three jobs in order:

1. **Normalise.** Clean the text the way the model saw it in training. An *uncased* model such as
   `distilbert/distilbert-base-uncased` lowercases everything and strips accents; a *cased* model
   keeps "Pro" and "pro" apart.
2. **Split into tokens.** First into rough words and punctuation (the pre-tokenizer), then each word
   into pieces from a fixed vocabulary.
3. **Map to ids and add special tokens.** Each piece becomes its row number in the vocabulary, and
   markers such as `[CLS]` at the start and `[SEP]` at the end are added.

Why pieces and not whole words? A word vocabulary would need every product name, typo and order id
ever written, and anything missing becomes one useless "unknown" token. A character vocabulary
never misses anything but turns a ticket into hundreds of tokens that each mean very little.
**Subword** tokenizers sit between the two. Frequent words stay whole ("update", "error"), and rare
ones are built from frequent pieces. BERT-style models use WordPiece, where a piece that continues a
word starts with `##`; GPT-style and many newer models use byte-level BPE, where a leading space is
part of the token. The idea is the same: a vocabulary of around 30,000 to 150,000 pieces covers any
text.

## Look at it yourself

Install the course requirements (the next lesson lists them) and run this short script. It downloads
only the tokenizer, a few hundred kilobytes.

```python title="tokens_demo.py"
"""See what a tokenizer does to a support ticket."""
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
text = "My Lumio Hub shows error E-417 since the update!"

enc = tokenizer(text, return_offsets_mapping=True)
print(list(enc.keys()))
tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"])
for token, (start, end), word in zip(tokens, enc["offset_mapping"], enc.word_ids()):
    print(f"{token:<10} chars {start:>2}-{end:<2} {text[start:end]!r:<10} word {word}")
print("decoded:", tokenizer.decode(enc["input_ids"]))

batch = tokenizer(["Where is my order?", text], padding=True, truncation=True, max_length=16, return_tensors="pt")
print(batch["input_ids"].shape)
print(batch["attention_mask"])
print("vocabulary size:", tokenizer.vocab_size, " longest input:", tokenizer.model_max_length)
```

Read the output line by line. The keys are `input_ids`, `attention_mask` and `offset_mapping`
(DistilBERT does not use `token_type_ids`; BERT does). The table starts with `[CLS]` and ends with
`[SEP]`, both with empty character spans and word `None`. "My" became "my" because the model is
uncased. The brand name may be split into more than one piece, and the error code always is: the
pre-tokenizer splits on punctuation, so "E-417" becomes "e", "-" and then the digits, which a
smaller vocabulary may split again into pieces such as "4", "##1" and "##7". Each piece keeps its **offsets**, the start and end characters in the original string, so
you can always map a prediction back to the exact text the customer typed. That is what lets the
entity tagger in module 4 return "E-417" and not "e - 417".

The `word` column comes from `word_ids()`. It tells you which pre-tokenized word each piece belongs
to. Notice that on raw text "E", "-" and "417" count as three words, because the pre-tokenizer split
them. Keep that in mind: in module 4 you will see a pipeline group pieces into the wrong entities
because its idea of a word differs from yours.

## Batches, padding and truncation

Models process tickets in batches, and a batch is a rectangle: every row must have the same length.
`padding=True` pads short rows with the `[PAD]` id up to the longest row, and the **attention
mask** marks real tokens with 1 and padding with 0, so attention ignores the filler. In the demo the
first row has a few ones followed by zeros.

`truncation=True, max_length=16` cuts long rows. Truncation is silent, which makes it dangerous: a
ticket whose important sentence comes last can lose it. DistilBERT accepts up to 512 tokens; newer
encoders such as ModernBERT accept 8,192. Support tickets are usually short, and in this course you
truncate at 128, but check the length distribution on your own data before you pick a limit. The
next module does exactly that.

## Three families of transformer

All the models in this course are transformers: stacks of attention layers that let every token look
at others. They come in three families, and the family decides what a model is good for.

| Family | Attention | Trained to | Good at | Examples |
|---|---|---|---|---|
| Encoder | Every token sees the whole text | Fill in masked words | Classification, tagging, embeddings | BERT, DistilBERT, ModernBERT |
| Decoder | Each token sees only the tokens before it | Predict the next token | Generating text, following instructions | GPT, Llama, Qwen |
| Encoder-decoder | Encoder reads, decoder writes | Rewrite one text into another | Translation, summarisation | T5, BART |

For triage you mostly need **encoders**. Classifying a ticket or tagging its entities means
understanding the whole text at once, and an encoder sees both sides of every word. An encoder with
66 million parameters, such as DistilBERT, runs in a few milliseconds per ticket on a CPU and can be
fine-tuned on a laptop. Decoders, the family behind chat models, can also classify if you ask them in
a prompt, and module 6 compares that option fairly, on the same tickets, for accuracy and speed.

## What fine-tuning changes

A pretrained encoder outputs one vector per token, a few hundred numbers that describe that token in
context. It knows English but nothing about Lumio's queues. Fine-tuning adds a small **head** on top
and trains the whole stack on your labels:

- **Sequence classification** puts a linear layer on the first (`[CLS]`) vector, or on a pooled
  vector, and predicts one of six queues.
- **Token classification** puts a linear layer on every token vector and predicts a tag per token,
  such as `B-PRODUCT`.
- **Embeddings** skip the head: average the token vectors into one vector per ticket, and compare
  tickets by the angle between their vectors.

These three heads are the three parts of TicketSense, the service you build in this course.

## Pitfalls to remember

- **Mismatched tokenizer and model.** Always load both from the same name or folder. Saving with
  `trainer.save_model()` writes the tokenizer next to the weights, so this stays easy.
- **Silent truncation.** Measure token lengths before choosing `max_length`.
- **Casing.** Uncased models cannot tell "Pro plan" from "pro plan". For classification that rarely
  matters; for entities it can, which is why module 4 uses a cased model.
- **Counting words instead of tokens.** Limits, costs and speed all scale with tokens, and ids,
  codes and brand names cost several each.

### Key takeaways

- A tokenizer normalises, splits into subword pieces and maps them to ids, adding special tokens.
- Offsets map each piece back to characters; word ids map it back to words. Both matter for tagging.
- Padding plus an attention mask makes batches rectangular; truncation silently cuts long text.
- Encoders read the whole text at once and suit classification, tagging and embeddings.
