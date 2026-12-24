---
title: "Zero-shot classification with CLIP and SigLIP"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Write one embedding module that loads CLIP or SigLIP models through transformers"
  - "Classify product photos into categories with text prompts and no training"
  - "Improve zero-shot accuracy with prompt templates and read CLIP and SigLIP scores correctly"
resources:
  - title: "CLIP in Transformers"
    url: "https://huggingface.co/docs/transformers/model_doc/clip"
    type: documentation
    source: "Hugging Face"
    note: "CLIPModel, get_image_features and get_text_features."
  - title: "SigLIP in Transformers"
    url: "https://huggingface.co/docs/transformers/model_doc/siglip"
    type: documentation
    source: "Hugging Face"
    note: "Why SigLIP needs padding to max_length and a sigmoid over logits."
  - title: "SigLIP 2 in Transformers"
    url: "https://huggingface.co/docs/transformers/model_doc/siglip2"
    type: documentation
    source: "Hugging Face"
    note: "SigLIP 2 defaults: lowercased text padded to 64 tokens, and the NaFlex variant."
videos:
  - youtubeId: "GWaoin6bprQ"
    title: "LLM Chronicles #6.3a: OpenAI CLIP for Zero-Shot Image Classification and Similarity"
    channel: "Donato Capitella"
    note: "Zero-shot classification and image similarity with CLIP in code, the two uses this lesson and the next build on."
exercises:
  - title: "Your own labels"
    prompt: |
      Zero-shot labels do not have to be the catalogue's categories. Classify 200 product photos
      into ["something to wear on the feet", "something to wear on the wrist", "a bag",
      "clothing for the upper body", "something else"] and print 5 photos per label with their scores.
      Then try the same with SigLIP 2 and compare which labels each model is unsure about.
    hint: "classify(paths, labels) returns (label, score) per image; sort by score to see the least confident."
    solution: |
      ```python
      from collections import defaultdict
      from data import load_products
      from zero_shot import classify

      labels = ["something to wear on the feet", "something to wear on the wrist", "a bag",
                "clothing for the upper body", "something else"]
      products = load_products()[:200]
      for name in ("openai/clip-vit-base-patch32", "google/siglip2-base-patch16-224"):
          by_label = defaultdict(list)
          for p, (label, score) in zip(products, classify([p["path"] for p in products], labels, name)):
              by_label[label].append((score, p["name"]))
          print(name)
          for label in labels:
              rows = sorted(by_label[label])[:5]
              print(f"  {label}: {len(by_label[label])} photos, least sure:", rows[:2])
      ```

      Descriptive labels work because the text encoder understands phrases, not just category words.
      Expect "something else" to be the weakest label for both models: a catch-all phrase has no
      visual meaning, so it collects whatever is far from the other labels. With CLIP every photo is
      forced to pick a label (softmax), while with SigLIP 2 you can also see when all five scores are
      low, which is a useful "none of these" signal.
quiz:
  - question: "Why does embed.py pass padding=\"max_length\" for SigLIP models but padding=True for CLIP?"
    options:
      - "SigLIP was trained on text padded to 64 tokens, and its text tower expects that length"
      - "CLIP cannot handle padding at all"
      - "max_length padding makes CLIP slower but more accurate"
    answer: 0
    explanation: "The SigLIP and SigLIP 2 docs say to pad to max_length (64 tokens) because that is how the model was trained. CLIP uses an attention mask, so padding to the longest text in the batch is enough."
  - question: "A CLIP zero-shot call gives a photo 0.91 for \"watch\" out of three labels. What does 0.91 mean?"
    options:
      - "Among the three labels offered, watch is by far the closest; it is not an absolute probability that the photo shows a watch"
      - "The model is 91% sure the photo shows a watch, whatever other labels you add"
      - "91% of the photo's pixels are a watch"
    answer: 0
    explanation: "CLIP scores are a softmax over the labels you supplied. Add or remove labels and the number changes. SigLIP's sigmoid scores are per pair and do not need to sum to one."
  - question: "What does prompt ensembling do?"
    options:
      - "Averages the text embeddings of several phrasings of each label into one, more robust label vector"
      - "Runs several image models and votes"
      - "Trains a classifier head on the prompts"
    answer: 0
    explanation: "Each template captures the label from a different angle. The mean vector, re-normalised, is less sensitive to any one wording."
---

In this lesson you write `embed.py`, the module every later part of SnapShelf uses to turn images and
text into vectors, and `zero_shot.py`, which sorts product photos into categories with nothing but
sentences. You will also see how to read the scores, which differs between CLIP and SigLIP.

## One embedding module for both families

```python title="embed.py"
"""Shared image and text embeddings from a contrastive encoder (CLIP or SigLIP)."""
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

ENCODER = "openai/clip-vit-base-patch32"
_loaded = {}


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_encoder(name=ENCODER):
    if name not in _loaded:
        model = AutoModel.from_pretrained(name).to(pick_device()).eval()
        _loaded[name] = (model, AutoProcessor.from_pretrained(name))
    return _loaded[name]


def _features(out):
    # transformers 4.x returns a tensor; 5.x returns an output object with the projected vector in pooler_output
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def _unit(t):
    x = t.float().cpu().numpy()
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("float32")


@torch.inference_mode()
def embed_images(paths, name=ENCODER, batch_size=32):
    model, processor = load_encoder(name)
    out = []
    for i in range(0, len(paths), batch_size):
        images = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(model.device)
        out.append(_unit(_features(model.get_image_features(**inputs))))
    return np.concatenate(out)


@torch.inference_mode()
def embed_texts(texts, name=ENCODER):
    model, processor = load_encoder(name)
    # SigLIP models were trained on text padded to 64 tokens; CLIP pads to the longest text
    pad = {"padding": "max_length", "max_length": 64} if "siglip" in name else {"padding": True}
    inputs = processor(text=list(texts), truncation=True, return_tensors="pt", **pad).to(model.device)
    return _unit(_features(model.get_text_features(**inputs)))


def pair_scores(image_vecs, text_vecs, name=ENCODER):
    """Probability-like scores for every (image, text) pair, the way each model family was trained."""
    model, _ = load_encoder(name)
    logits = model.logit_scale.exp().item() * image_vecs @ text_vecs.T
    if "siglip" in name:  # sigmoid: every pair is its own yes/no question
        return 1.0 / (1.0 + np.exp(-(logits + model.logit_bias.item())))
    logits -= logits.max(axis=1, keepdims=True)  # softmax over the texts for each image
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    texts = ["a photo of a shirt", "a photo of a watch", "a photo of a shop receipt"]
    imgs = embed_images(["data/receipts/r000.png"])
    txt = embed_texts(texts)
    print("image vectors", imgs.shape, "text vectors", txt.shape)
    for t, s, p in zip(texts, (imgs @ txt.T)[0], pair_scores(imgs, txt)[0]):
        print(f"{t:<28} cosine {s:.3f}  score {p:.3f}")
```

A few details are worth reading closely.

**Model choice.** `openai/clip-vit-base-patch32` is small (about 150 million parameters) and fast on a
CPU, which makes it a good default while building. `google/siglip2-base-patch16-224` is a stronger,
more recent encoder of similar size. Both load with `AutoModel` and `AutoProcessor`, so switching is a
change of name.

**Changed recently.** In transformers 4.x, `get_image_features` and `get_text_features` returned a
plain tensor. In transformers 5, they return an output object, and the projected embedding is in its
`pooler_output` field. `_features` accepts either, so the code runs on both versions. If you copy
older tutorials, this is the line that breaks.

**Normalising once.** `_unit` divides each vector by its length. After that, a dot product is a cosine
similarity, which is what FAISS will compute in module 3.

**Padding.** SigLIP's text tower was trained on text padded to exactly 64 tokens, and its
documentation says to pass `padding="max_length"`. CLIP uses an attention mask, so padding to the
longest text in the batch is enough. SigLIP 2's processor also lowercases text for you.

**Scores.** `pair_scores` turns cosines into the score each model was trained to produce. CLIP
multiplies by its learned scale (`logit_scale`, about 100) and takes a softmax over the texts you
offered. SigLIP multiplies by its scale, adds its learned bias and applies a sigmoid to each pair
separately.

Try it on one receipt:

```bash title="terminal"
python embed.py
```

It prints the vector shapes, (1, 512) and (3, 512) for CLIP, followed by one line per text. Expect
"a photo of a shop receipt" to have the highest cosine and to take almost all of the softmax score.
Every function takes the encoder name as an argument, so you can pass
`"google/siglip2-base-patch16-224"` to compare; its vectors have 768 dimensions instead of 512.

## Zero-shot categories

```python title="zero_shot.py"
"""Zero-shot product categories: no training, just text prompts."""
import sys
from collections import Counter

import numpy as np

from data import load_products
from embed import ENCODER, embed_images, embed_texts, pair_scores

TEMPLATES = ["a photo of {}.", "a product photo of {}.", "a studio photo of a {} on a white background.", "{}"]


def label_vectors(labels, name=ENCODER, templates=TEMPLATES):
    """One unit vector per label: the mean of its prompt embeddings, re-normalised."""
    vecs = []
    for label in labels:
        v = embed_texts([t.format(label.lower()) for t in templates], name).mean(axis=0)
        vecs.append(v / np.linalg.norm(v))
    return np.stack(vecs).astype("float32")


def classify(paths, labels, name=ENCODER, templates=TEMPLATES):
    """Return (best label, its score) for each image."""
    scores = pair_scores(embed_images(paths, name), label_vectors(labels, name, templates), name)
    best = scores.argmax(axis=1)
    return [(labels[j], float(scores[i, j])) for i, j in enumerate(best)]


def evaluate(name=ENCODER, n_labels=12, templates=TEMPLATES):
    products = load_products()
    labels = [c for c, _ in Counter(p["category"] for p in products).most_common(n_labels)]
    test = [p for p in products if p["category"] in labels]
    preds = classify([p["path"] for p in test], labels, name, templates)
    acc = np.mean([pred == p["category"] for (pred, _), p in zip(preds, test)])
    print(f"{name}  templates={len(templates)}  {len(test)} photos, {len(labels)} categories  accuracy {acc:.1%}")
    return acc


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ENCODER
    evaluate(name, templates=["{}"])
    evaluate(name)
```

`evaluate` picks the 12 most common categories among your 1,500 products, classifies every photo in
them, and compares with the catalogue's label. It runs twice: once with the bare category name as the
only prompt, once with four templates averaged.

```bash title="terminal"
python zero_shot.py
python zero_shot.py google/siglip2-base-patch16-224
```

Each run prints two lines of the form:

```text title="output"
openai/clip-vit-base-patch32  templates=1  <n> photos, 12 categories  accuracy <a>%
openai/clip-vit-base-patch32  templates=4  <n> photos, 12 categories  accuracy <b>%
```

Write the four numbers down; you will compare them with search quality in module 3. On this kind of
catalogue, accuracy is usually well above chance (1 in 12, about 8%) and the template line is usually
a few points above the bare-name line. Your exact numbers depend on which 1,500 products you
downloaded and which encoder you use.

## Reading the mistakes

Accuracy alone hides what went wrong. Print the confusions:

```python title="confusions.py"
from collections import Counter

from data import load_products
from zero_shot import classify

products = [p for p in load_products() if p["category"] in {"Shirts", "Tshirts", "Tops", "Kurtas"}]
preds = classify([p["path"] for p in products], ["Shirts", "Tshirts", "Tops", "Kurtas"])
errors = Counter((p["category"], label) for p, (label, _) in zip(products, preds) if label != p["category"])
for (truth, guess), count in errors.most_common(6):
    print(f"{truth:<8} predicted as {guess:<8} {count}")
```

Most errors are between categories a person would also hesitate over, such as shirts against t-shirts
or tops. Some are label noise in the catalogue. A few are the model's fault, often because a 60-pixel
image does not show the collar. Before blaming the model, look at ten wrong images yourself.

## When zero-shot is the right tool

Zero-shot classification is ideal when categories change often, you have no labelled data, or you need
a quick first sort. It is a poor fit when classes differ in fine detail (two models of the same
sneaker), depend on text (an invoice versus a receipt), or need high, guaranteed accuracy. Then you
either train a small classifier on top of the frozen embeddings (logistic regression on 512-number
vectors works well with a few hundred labels) or ask a VLM, as in module 4.

## Pitfalls

- **Calling softmax scores probabilities.** CLIP's 0.91 means "closer than the other labels you
  gave", nothing more. Add a label and every score changes.
- **Inconsistent prompts.** If one label is "a photo of a watch" and another is "Tshirts", the wording
  difference can matter more than the image.
- **Upper-case and odd catalogue names.** "Tshirts" is a database value, not English. Mapping it to
  "t-shirts" often helps, a cheap fix worth trying.

### Key takeaways

- `embed.py` loads CLIP or SigLIP, returns unit vectors, and works across transformers 4 and 5.
- Zero-shot classification compares an image vector with one text vector per label; templates help.
- CLIP scores are relative to the labels offered; SigLIP scores are independent per pair.
