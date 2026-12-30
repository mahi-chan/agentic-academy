---
title: "Contrastive learning: how CLIP and SigLIP connect images and text"
type: concept
estimatedMinutes: 45
objectives:
  - "Explain how a contrastive loss pulls matching image-text pairs together and pushes others apart"
  - "Implement CLIP's softmax loss and SigLIP's sigmoid loss in NumPy and compare them"
  - "Predict where contrastive embeddings fail: counting, negation, text in images and fine detail"
resources:
  - title: "Learning Transferable Visual Models From Natural Language Supervision"
    url: "https://arxiv.org/abs/2103.00020"
    type: paper
    source: "Radford et al., 2021"
    note: "The CLIP paper. Figure 1 and section 2.3 show the training objective."
  - title: "Sigmoid Loss for Language Image Pre-Training"
    url: "https://arxiv.org/abs/2303.15343"
    type: paper
    source: "Zhai et al., 2023"
    note: "SigLIP: the pairwise sigmoid loss and why it scales to large batches more easily."
  - title: "SigLIP 2 base model card"
    url: "https://huggingface.co/google/siglip2-base-patch16-224"
    type: documentation
    source: "Google on Hugging Face"
    note: "What SigLIP 2 adds on top of SigLIP, and usage code."
videos:
  - youtubeId: "T9XSU0pKX2E"
    title: "OpenAI CLIP: ConnectingText and Images (Paper Explained)"
    channel: "Yannic Kilcher"
    note: "A clear walk through the CLIP paper, including zero-shot prompts and their limits."
exercises:
  - title: "Temperature and batch size"
    prompt: |
      Using losses.py, compute the CLIP loss for the "half aligned" batch at temperatures 1.0, 0.1 and
      0.01, then repeat with batch sizes 8, 64 and 512 at temperature 0.07. Explain what temperature
      does to the loss, and why larger batches make the task harder for random embeddings.
    hint: "Wrap the batch creation in a function of B, and call clip_loss(img, txt, temperature=t)."
    solution: |
      ```python
      import numpy as np
      from losses import clip_loss, unit

      rng = np.random.default_rng(1)
      def batch(B, D=32):
          txt = unit(rng.normal(size=(B, D)))
          return unit(txt + unit(rng.normal(size=(B, D)))), txt

      img, txt = batch(8)
      for t in (1.0, 0.1, 0.01):
          print("temperature", t, round(clip_loss(img, txt, t), 3))
      for B in (8, 64, 512):
          img, txt = batch(B)
          print("batch", B, round(clip_loss(img, txt), 3), "chance", round(np.log(B), 3))
      ```

      At temperature 1.0 the logits are only cosines between -1 and 1, so the softmax stays soft and
      the loss stays high (around 1.5 against 2.08 for guessing) even though the pairs are aligned. Lower temperatures sharpen the
      softmax: correct pairs that are clearly ahead get a loss near zero, while any negative that
      comes close is punished hard. CLIP learns its temperature (as logit_scale) for this reason.
      With more texts in the batch there are more distractors to beat, so the chance level log(B)
      rises and the same kind of embeddings gets a higher loss (it grows from under 0.01 at B=8 to
      roughly 0.4 at B=512 in our run). Big batches give the model harder negatives, which is why CLIP
      was trained with batches of 32,768 pairs.
quiz:
  - question: "In CLIP's loss for a batch of B pairs, what is the target for image i?"
    options:
      - "Its own caption, text i, among all B texts in the batch"
      - "A class label from ImageNet"
      - "The pixel values of the image itself"
    answer: 0
    explanation: "Each row of the B x B similarity matrix is a B-way classification whose right answer is on the diagonal. The same is done for columns, text to image."
  - question: "What is the main difference between SigLIP's loss and CLIP's?"
    options:
      - "SigLIP scores every image-text pair as an independent yes/no question, with no softmax over the batch"
      - "SigLIP does not use a text encoder"
      - "SigLIP trains on images only, without captions"
    answer: 0
    explanation: "The sigmoid loss needs no normalisation across the batch, which makes very large and sharded batches simpler, and gives scores that read as independent probabilities."
  - question: "Which query is CLIP most likely to get wrong?"
    options:
      - "\"a receipt with exactly three items\""
      - "\"a red dress\""
      - "\"a black wristwatch\""
    answer: 0
    explanation: "Contrastive encoders capture what is in an image well, but counting, negation and exact text are weak spots. Questions like that belong to a VLM."
---

CLIP showed in 2021 that you can train an image model with no class labels at all, only images and
the text people wrote next to them, and get a model that classifies, searches and compares images
from plain sentences. SigLIP, from Google, kept the idea and changed the loss. These encoders are the
search engine of SnapShelf, and the vision encoders inside most open VLMs are trained the same way.
This lesson explains what they learn and where they break.

## Two encoders and one space

A contrastive model has an **image encoder** (a ViT, as in the last lesson) and a **text encoder** (a
transformer over word tokens). Each ends with a linear projection into the same space, for example 512
dimensions for CLIP ViT-B/32, and the outputs are normalised to length 1. Similarity is then the dot
product, which for unit vectors equals the cosine of the angle between them.

Training uses a batch of B image-caption pairs scraped from the web: CLIP used 400 million pairs. Both
encoders embed their halves, giving a B x B matrix of similarities. The diagonal holds the true pairs;
every other cell is a mismatch. The loss rewards the diagonal and punishes everything else. Nothing
tells the model what a "shirt" is; it learns that because captions containing "shirt" sit next to
images of shirts millions of times.

## The two losses in NumPy

```python title="losses.py"
"""CLIP's softmax loss and SigLIP's sigmoid loss on a toy batch."""
import numpy as np

rng = np.random.default_rng(0)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def clip_loss(img, txt, temperature=0.07):
    """Symmetric cross-entropy: each image must pick its own caption out of the batch, and vice versa."""
    logits = img @ txt.T / temperature                       # (B, B), the diagonal holds the true pairs
    def xent(l):                                             # cross-entropy with target = row index
        l = l - l.max(axis=1, keepdims=True)
        log_p = l - np.log(np.exp(l).sum(axis=1, keepdims=True))
        return -np.mean(np.diag(log_p))
    return (xent(logits) + xent(logits.T)) / 2


def siglip_loss(img, txt, t=10.0, b=-10.0):
    """Every (image, text) pair is a yes/no question: yes on the diagonal, no everywhere else."""
    logits = t * img @ txt.T + b
    labels = 2 * np.eye(len(img)) - 1                        # +1 for matching pairs, -1 otherwise
    return np.mean(np.log1p(np.exp(-labels * logits))) * len(img)  # sum over texts, mean over images


if __name__ == "__main__":
    B, D = 8, 32
    txt = unit(rng.normal(size=(B, D)))
    noise = unit(rng.normal(size=(B, D)))
    for name, img in [("random images", noise),
                      ("half aligned", unit(txt + noise)),
                      ("well aligned", unit(txt + 0.3 * noise))]:
        print(f"{name:<14} mean diagonal cosine {np.mean(np.sum(img * txt, axis=1)):.2f}  "
              f"CLIP loss {clip_loss(img, txt):.3f}  SigLIP loss {siglip_loss(img, txt):.3f}")
    print(f"chance level for CLIP with B={B}: log(B) = {np.log(B):.3f}")
```

```bash title="terminal"
python losses.py
```

```text title="output"
random images  mean diagonal cosine 0.03  CLIP loss 3.751  SigLIP loss 9.654
half aligned   mean diagonal cosine 0.72  CLIP loss 0.006  SigLIP loss 2.889
well aligned   mean diagonal cosine 0.96  CLIP loss 0.000  SigLIP loss 0.919
chance level for CLIP with B=8: log(B) = 2.079
```

**CLIP's loss** turns each row into a classification: image i must pick text i out of B texts.
Similarities are divided by a temperature (CLIP learns it, starting near 0.07), turned into
probabilities with a softmax, and scored with cross-entropy. The same is done for each column, so text
must also find its image. With random embeddings the loss is above log(B), the score of guessing,
because the low temperature makes random differences look confident.

**SigLIP's loss** asks a separate yes/no question for every cell: "do this image and this text
belong together?" The diagonal is labelled yes, everything else no, and each cell gets a logistic loss
after a learned scale `t` and bias `b`. There is no softmax across the batch. The paper's argument is
practical: without a global normalisation, the loss is cheaper to compute across many devices and
works better at small batch sizes. It also changes how you read scores, which matters in the next
lesson: a SigLIP score is an independent probability-like number per pair, while CLIP scores only
make sense relative to the other options you offered.

SigLIP 2 keeps the sigmoid loss and adds more training signals (a captioning decoder loss and
self-supervised losses) plus a variant, NaFlex, that keeps an image's aspect ratio. In transformers,
SigLIP 2 models load with the same `AutoModel` and `AutoProcessor` code as CLIP.

## Zero-shot classification falls out

Once images and sentences share a space, classification needs no training. Embed one sentence per
class, "a photo of a shirt", "a photo of a watch", and pick the class whose sentence is closest to the
image. CLIP's paper reports zero-shot ImageNet accuracy matching a ResNet-50 trained on the 1.28 million
labelled ImageNet images, without using any of them.

The wording matters, because the text encoder learned from captions. "shirt" alone is a worse query
than "a photo of a shirt", and averaging several phrasings (prompt ensembling) helps again. You will
measure this on the product photos in the next lesson.

## What the embedding captures, and what it misses

One vector per image is a lossy summary. It reliably captures the main object, colour, style, scene
and photo type ("a receipt", "a product shot on white"). It is weak at:

- **Counting and quantities.** "three items" and "five items" land in nearly the same place.
- **Negation.** "a dress that is not red" often retrieves red dresses, because the text encoder
  barely registers "not".
- **Relations and composition.** "a mug to the left of a laptop" versus "a laptop to the left of a
  mug" are hard to tell apart.
- **Reading text.** CLIP can sometimes match a word printed in an image, but it cannot read prices.
- **Small details.** At 224 pixels, a logo or a stain may simply not be there.

That split decides SnapShelf's architecture: use a contrastive encoder to **find** candidate images
quickly, then a VLM to **read and reason** about the few that came back. Module 6 puts the two
together as multimodal RAG.

## Pitfalls

- **Comparing scores across models.** A cosine of 0.30 means different things in CLIP and SigLIP. Only
  compare scores from the same model.
- **Forgetting to normalise.** If vectors are not unit length, dot products favour images with large
  norms. Normalise once when you embed.
- **Mixing encoders.** Image vectors from one model and text vectors from another live in different
  spaces. The index in module 3 records which encoder built it for this reason.

### Key takeaways

- Contrastive training aligns two encoders so matching image-text pairs have high cosine similarity.
- CLIP uses a softmax over the batch with a learned temperature; SigLIP scores each pair with a sigmoid.
- The shared space gives zero-shot classification and text-to-image search, but not counting,
  negation, reading or fine detail.
