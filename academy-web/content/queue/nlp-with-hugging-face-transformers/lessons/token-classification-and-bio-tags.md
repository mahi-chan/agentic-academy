---
title: "Token classification and BIO tags"
type: concept
estimatedMinutes: 40
objectives:
  - "Encode entities as BIO tags and decode tag sequences back into entity spans"
  - "Align word-level tags with subword tokens using word_ids, and choose between first-piece and all-piece labelling"
  - "Explain entity-level precision, recall and F1 as computed by seqeval"
resources:
  - title: "LLM Course: Token classification"
    url: "https://huggingface.co/learn/llm-course/chapter7/2?fw=pt"
    type: course
    source: "Hugging Face"
    note: "The full NER walk-through on CoNLL-2003, including label alignment."
  - title: "LLM Course: Fast tokenizers' special powers"
    url: "https://huggingface.co/learn/llm-course/en/chapter6/3?fw=pt"
    type: course
    source: "Hugging Face"
    note: "word_ids, offsets and how the token-classification pipeline groups entities."
  - title: "seqeval"
    url: "https://github.com/chakki-works/seqeval"
    type: repository
    source: "chakki-works"
    note: "The standard library for entity-level evaluation, with default and strict modes."
videos:
  - youtubeId: "wVHdVlPScxA"
    title: "🤗 Tasks: Token Classification"
    channel: "Hugging Face"
    note: "What token classification covers: NER, part-of-speech tagging and more."
  - youtubeId: "3umI3tm27Vw"
    title: "Fast tokenizer superpowers"
    channel: "Hugging Face"
    note: "Offsets and word ids, the tools that make label alignment possible."
exercises:
  - title: "Tags to spans"
    prompt: |
      Write tags_to_spans(tokens, tags) that turns a BIO sequence into a list of
      (entity_type, text) pairs, joining the words of each entity with spaces. Test it on a training
      ticket with two entities, and on the broken sequence ["O", "I-PLAN", "I-PLAN"]: what should
      happen to an entity that starts with I-?
    hint: "Walk through the tags; a B- starts a new entity, an I- of the same type extends the open one, anything else closes it."
    solution: |
      ```python
      def tags_to_spans(tokens, tags):
          spans, current = [], None
          for word, tag in zip(tokens, tags):
              if tag.startswith("B-") or (tag.startswith("I-") and (current is None or current[0] != tag[2:])):
                  current = [tag[2:], [word]]          # a stray I- starts an entity, as seqeval's default mode does
                  spans.append(current)
              elif tag.startswith("I-"):
                  current[1].append(word)
              else:
                  current = None
          return [(kind, " ".join(words)) for kind, words in spans]

      print(tags_to_spans(["my", "Pro", "plan", "and", "Glow", "Bulb"], ["O", "B-PLAN", "I-PLAN", "O", "B-PRODUCT", "I-PRODUCT"]))
      print(tags_to_spans(["the", "Pro", "plan"], ["O", "I-PLAN", "I-PLAN"]))
      ```
      Treating a stray I- as the start of an entity matches seqeval's default (conlleval) mode. In
      strict IOB2 mode the same sequence is invalid and counts as a miss.
quiz:
  - question: "Why are later sub-tokens of a word sometimes given the label -100?"
    options:
      - "-100 means the token is an entity"
      - "PyTorch's cross-entropy loss ignores positions labelled -100, so those pieces are not trained or scored"
      - "It marks padding for the attention mask"
    answer: 1
    explanation: "CrossEntropyLoss has ignore_index=-100 by default. Special tokens always get -100; later pieces of a word get it if you only train on the first piece."
  - question: "The gold entity is the order id LM-48213. The model tags only LM as ORDER_ID. What does seqeval count?"
    options:
      - "One correct entity, because the type matches"
      - "One false positive and one false negative, because the predicted span differs from the gold span"
      - "Half a correct entity"
    answer: 1
    explanation: "Entity-level metrics require the exact span and type. A partial match is both a wrong prediction and a missed entity, which is why NER F1 is stricter than token accuracy."
---

Classification gives one label per ticket. **Token classification** gives one label per token, and
that lets TicketSense pull structured fields out of free text: the product a customer mentions, their
order id, their plan and the error code on their screen. The classic name is named-entity
recognition (NER), but the same machinery tags anything that lives in spans of text.

## BIO tags

An entity can span several words ("Lumio Hub Mini"), and two entities can sit next to each other.
One tag per word is not enough to mark where each one starts and stops, so tags carry a prefix:

- **B-TYPE** for the first word of an entity of that type,
- **I-TYPE** for each following word inside the same entity,
- **O** for words outside any entity.

```text title="BIO example"
Hey      team     ,   my   Lumio      Hub        Mini       shows  E-417         since  the  update
O        O        O   O    B-PRODUCT  I-PRODUCT  I-PRODUCT  O      B-ERROR_CODE  O      O    O
```

TicketSense has four entity types (`PRODUCT`, `ORDER_ID`, `PLAN`, `ERROR_CODE`), so nine tags: `O`
plus a B- and an I- for each. They are defined once in `data.py` as `NER_LABELS`. This scheme is
called IOB2. Other schemes exist (BILOU adds L- for the last word and U- for single-word entities),
but IOB2 is the default in Hugging Face datasets and models.

Decoding goes the other way: walk through the tags, start an entity at each B-, extend it with each
I- of the same type, close it at anything else. The exercise asks you to write that function, because
the pipeline does it for you and you need to know what it does when the tags are inconsistent.

## Words are not tokens

The generator stores each ticket as a list of words with one tag per word. The model sees
subword tokens. "LM-48213" is one word with tag `B-ORDER_ID`, but a BERT tokenizer splits it into
several pieces, and "Lumio" may become two. Before training, every token needs a label, and the
tool for that is `word_ids()` from a fast tokenizer. When you tokenize a list of words with
`is_split_into_words=True`, `word_ids()` returns, for each token, the index of the word it came
from, or `None` for special tokens:

```text title="alignment for one ticket"
token:     [CLS]  please  start  ...  order  lm          -           61          ##77        ##3         [SEP]
word id:   None   0       1      ...  5      6           6           6           6           6           None
label:     -100   O       O      ...  O      B-ORDER_ID  I-ORDER_ID  I-ORDER_ID  I-ORDER_ID  I-ORDER_ID  -100
```

Special tokens get **-100**. That value is not a tag: PyTorch's cross-entropy loss skips any
position labelled -100, so those tokens are neither trained nor scored. Now you have a choice for the
pieces after the first one in each word.

### Option 1: label only the first piece

Give the word's tag to its first piece and -100 to the rest. This is the version in the official
task guide. Metrics then count exactly one prediction per word, the same as the word-level data. At
inference you take each word's first-piece prediction, which the pipeline does with
`aggregation_strategy="first"`.

### Option 2: label every piece

Give the first piece the word's tag and every later piece the matching I- tag, as in the table
above. All pieces are trained. At inference, `aggregation_strategy="simple"` joins neighbouring
tokens tagged B-X, I-X, I-X into one entity of type X, without needing to know where words begin.

TicketSense uses option 2, and the reason is a bug you would otherwise hit in production. The
pipeline works on raw text, and it decides where words begin with its own rule. For WordPiece
tokenizers, a token counts as a new word unless it carries the `##` prefix. In "LM-48213" the
tokenizer splits at the hyphen first, so "LM", "-" and "48" each look like new words to the
pipeline, while in your training data the whole id was one word. With option 1 the model never
learned anything for the "-" and "48" pieces, and `aggregation_strategy="first"` returns `LM` as an
order id and some random tag for the rest. With option 2 every piece was trained, and simple
aggregation returns `LM-48213` whole. Whenever your entities contain punctuation (ids, codes, email
addresses, prices), label every piece.

## Offsets bring back the original text

The pipeline returns, for each entity, its type, a score and `start` and `end` character offsets into
your input string. Always cut the entity from the original text with those offsets. The `word` field
is rebuilt from tokens, and for uncased models it is lowercased and may contain `##` or spaces
around hyphens; `text[start:end]` is exactly what the customer typed.

## Measuring a tagger

Token accuracy is a poor metric here: most tokens are `O`, so a model that predicts `O` everywhere
scores over 80% and finds nothing. NER is scored per **entity** with the `seqeval` library:

- a predicted entity is correct only if its type and its exact span match a gold entity,
- **precision** is the share of predicted entities that are correct,
- **recall** is the share of gold entities that were found,
- **F1** combines them, per type and overall.

A partial match, such as `LM` for `LM-48213`, counts twice against you: once as a wrong prediction
and once as a missed entity. That is strict, and it is what you want: a half-extracted order id is
useless to the support system.

seqeval has two modes. The default mode follows the original CoNLL evaluation script and is lenient
about a sequence that starts with I- (it treats it as a new entity). Strict mode with
`scheme=IOB2` rejects such sequences. Report which one you use; the next lesson uses the default,
like the Hugging Face guides.

## Beyond named entities

The same model shape solves other problems where each token gets a label: part-of-speech tagging,
marking the words that carry a customer's sentiment about each product, finding personal data such as
names, emails and phone numbers so it can be masked before tickets are stored or sent to another
service, and splitting long messages into sections such as greeting, problem and signature. In each
case you design the tag set, label words, align the labels with tokens and train exactly as in the
next lesson.

Token classification has limits worth knowing. Each token gets one tag, so entities cannot overlap or
nest (an error code inside a product name, say). Relations between entities, such as which order id
belongs to which product when a ticket mentions two, need another step on top. And the model only
finds entity types it was trained on: adding a new type means labelling examples of it and
retraining. For quick experiments with new types, generative LLMs that return JSON can fill the gap,
at the price of speed and the parsing problems module 6 discusses.

### Key takeaways

- BIO tags mark where each entity begins and continues; decoding turns them back into spans.
- `word_ids()` aligns word tags with subword tokens; special tokens get -100.
- Label every piece when entities contain punctuation, and aggregate with `"simple"`.
- Take entity text from the character offsets, and score with entity-level F1.
