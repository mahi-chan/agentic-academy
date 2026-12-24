---
title: "From pixels to patch tokens"
type: concept
estimatedMinutes: 45
objectives:
  - "Explain how a Vision Transformer turns an image into a sequence of patch tokens"
  - "Estimate how many visual tokens an image costs a VLM or a hosted API"
  - "Describe the encoder, projector and language model inside a vision-language model"
resources:
  - title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
    url: "https://arxiv.org/abs/2010.11929"
    type: paper
    source: "Dosovitskiy et al., 2020"
    note: "The ViT paper. Section 3.1 is the patch embedding described here."
  - title: "Qwen2.5-VL in Transformers"
    url: "https://huggingface.co/docs/transformers/main/model_doc/qwen2_5_vl"
    type: documentation
    source: "Hugging Face"
    note: "Shows min_pixels and max_pixels, the knobs that set how many tokens an image becomes."
  - title: "Claude vision: resolution and token cost"
    url: "https://platform.claude.com/docs/en/build-with-claude/vision"
    type: documentation
    source: "Anthropic"
    note: "A hosted model's own rule for visual tokens, with a table of image sizes and costs."
videos:
  - youtubeId: "TrdevFK_am4"
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Paper Explained)"
    channel: "Yannic Kilcher"
    note: "A walk through the ViT paper. The first half covers patches and position embeddings."
exercises:
  - title: "Budget a phone photo"
    prompt: |
      A phone takes a 4032 x 3024 photo of a long receipt. Using `fit_long_edge` and `visual_tokens`
      from patches.py, work out the token cost at 28 pixels per token if you send it at a long edge of
      2576, 1568, 1024 and 512 pixels. Then open a receipt image, shrink it to each size with
      `img.thumbnail`, and decide by eye at which size the prices stop being readable.
    hint: "fit_long_edge(4032, 3024, 1024) gives the size; pass that width and height to visual_tokens."
    solution: |
      ```python
      from patches import fit_long_edge, visual_tokens

      for edge in (2576, 1568, 1024, 512):
          w, h = fit_long_edge(4032, 3024, edge)
          print(edge, (w, h), visual_tokens(w, h, 28))
      ```

      The sizes are 2576x1932, 1568x1176, 1024x768 and 512x384, costing 92 x 69 = 6,348, 56 x 42 = 2,352,
      37 x 28 = 1,036 and 19 x 14 = 266 tokens. Halving the long edge cuts the cost about four times,
      because tokens grow with area. The synthetic receipts are only about 500 px wide and are readable as
      they are; a phone photo of a real receipt with small print usually needs a long edge of 1,000 px or
      more. Resize to the smallest size that keeps the text you care about legible.
quiz:
  - question: "A ViT-B/16 sees a 224 x 224 image. How many patch tokens does it make, before the [CLS] token?"
    options:
      - "16"
      - "196"
      - "224"
      - "50,176"
    answer: 1
    explanation: "224 / 16 = 14 patches per side, and 14 x 14 = 196. Each patch is 16 x 16 x 3 = 768 numbers before the linear projection."
  - question: "Why does a Vision Transformer need position embeddings?"
    options:
      - "Self-attention treats its inputs as a set, so without them the model cannot tell which patch came from where"
      - "They compress the image so it fits in memory"
      - "They convert RGB colours into grayscale"
    answer: 0
    explanation: "Attention is permutation invariant. Adding a learned vector per position tells the model where each patch sat in the grid."
  - question: "In most open VLMs, what does the projector do?"
    options:
      - "It maps vision-encoder outputs into the language model's embedding space so they can sit beside word tokens"
      - "It projects the image onto a lower resolution before encoding"
      - "It turns the model's answer back into an image"
    answer: 0
    explanation: "The projector (often a small MLP) is the bridge: image features go in, vectors the size of the LLM's token embeddings come out."
---

Every model in this course, from CLIP to a hosted API, starts the same way: it cuts an image into
small squares and treats each square like a word. Once you see images as sequences of tokens, the
rest of the course follows: why CLIP can compare a photo with a sentence, why a 12-megapixel phone
photo can cost more than a page of text, and why a model can misread the small print on a receipt.

The previous computer vision course on this site built classifiers from convolutions. Here we do not
train vision models from scratch. We use pretrained ones and need to know what they do with our
pixels.

## Images as a grid of patches

A Vision Transformer (ViT) resizes an image to a fixed size, for example 224 x 224 pixels, and cuts it
into non-overlapping squares of 16 x 16 pixels. That gives 14 x 14 = 196 patches. Each patch is
flattened into a vector of 16 x 16 x 3 = 768 numbers and multiplied by one learned matrix, the
**patch embedding**, which turns it into a vector of the model's width. From then on the patches are
handled like word tokens in a text transformer.

You can do the cutting yourself with NumPy, which is the clearest way to see it:

```python title="patches.py"
"""How an image becomes a sequence of patch tokens."""
import math
import sys

import numpy as np
from PIL import Image


def patchify(img, size=224, patch=16):
    """Resize to size x size and cut into non-overlapping patch x patch squares, flattened."""
    x = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    n = size // patch
    x = x.reshape(n, patch, n, patch, 3).transpose(0, 2, 1, 3, 4)  # (rows, cols, patch, patch, 3)
    return x.reshape(n * n, patch * patch * 3)


def visual_tokens(width, height, pixels_per_token):
    """Tokens for a model that keeps the image's own size and spends one token per square of pixels."""
    return math.ceil(width / pixels_per_token) * math.ceil(height / pixels_per_token)


def fit_long_edge(width, height, max_edge):
    """Shrink so the longer side is at most max_edge, keeping the aspect ratio."""
    scale = min(1.0, max_edge / max(width, height))
    return round(width * scale), round(height * scale)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/receipts/r000.png"
    img = Image.open(path)
    p = patchify(img)
    print(f"{path}: {img.size[0]}x{img.size[1]} px")
    print(f"ViT-B/16 at 224: {p.shape[0]} patches of {p.shape[1]} numbers (+1 [CLS] token)")
    w, h = img.size
    print(f"28 px per token at native size: {visual_tokens(w, h, 28)} tokens")
    for edge in (1568, 768, 384):
        fw, fh = fit_long_edge(w * 4, h * 4, edge)  # a 4x larger phone photo of the same receipt
        print(f"phone photo {w * 4}x{h * 4} -> {fw}x{fh}: {visual_tokens(fw, fh, 28)} tokens")
```

Run it on any image (the next lesson creates the receipts it defaults to; any JPEG works today):

```bash title="terminal"
python patches.py photo.jpg
```

For one of the course's receipts it prints:

```text title="output"
data/receipts/r000.png: 498x488 px
ViT-B/16 at 224: 196 patches of 768 numbers (+1 [CLS] token)
28 px per token at native size: 324 tokens
phone photo 1992x1952 -> 1568x1537: 3080 tokens
phone photo 1992x1952 -> 768x753: 756 tokens
phone photo 1992x1952 -> 384x376: 196 tokens
```

The `reshape` and `transpose` in `patchify` are the whole trick: split rows into 14 bands of 16
pixels, split columns the same way, then put the band indices first so each patch's pixels sit
together.

## Position, [CLS] and attention

Self-attention compares every token with every other token and does not care about order. Shuffle the
196 patches and a plain transformer would produce the same result. So ViT adds a learned **position
embedding** to each patch, one vector per grid position. CLIP and SigLIP do the same.

ViT also adds one extra learned token at the start, `[CLS]`. After the last layer, its output is used
as the summary of the whole image. CLIP projects this summary into its shared image-text space;
SigLIP uses a small attention-pooling head instead. Either way, the result is **one vector per
image**, which is what you need for search in module 3.

Attention cost grows with the square of the number of tokens. 196 tokens is cheap; 4,000 tokens is
not. This is why every system you will use has a resolution limit, and why resizing is a decision you
make on purpose.

## How a VLM reads the patches

A vision-language model (VLM) answers questions about images in text. Most open VLMs, such as Qwen3-VL,
SmolVLM2 and Llama 3.2 Vision, have three parts:

1. A **vision encoder**, usually a ViT trained contrastively like CLIP or SigLIP. It turns the image
   into a grid of patch vectors.
2. A **projector**, often a small MLP, that maps each patch vector (or a merged group of them) into
   the language model's token-embedding space.
3. A **language model** that reads the projected image tokens followed by your question and writes the
   answer one token at a time.

Unlike CLIP, a VLM keeps **all** the patch tokens, not just one summary vector. That is what lets it
read text, count items and answer "what is the third line of this receipt?".

Many modern VLMs keep the image's own aspect ratio and size, within limits, instead of squashing it to
224 x 224. Qwen2.5-VL uses 14-pixel patches and merges each 2 x 2 group into one token, so one token
covers 28 x 28 pixels. Its processor takes `min_pixels` and `max_pixels` to clamp the size. SmolVLM
cuts large images into tiles plus a downscaled overview. The exact rule differs per model, so read it
from the model's config instead of assuming:

```python title="inspect_config.py"
from transformers import AutoConfig

cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
v = cfg.vision_config
print("patch size", v.patch_size, "merge", getattr(v, "spatial_merge_size", 1))
```

## What it costs

Hosted APIs follow the same arithmetic. Anthropic's documentation says Claude processes images in 28 x
28 pixel patches, so an image costs `ceil(width / 28) x ceil(height / 28)` visual tokens, and images
above a model's long-edge and token limits are downscaled first. A 1000 x 1000 image is 36 x 36 =
1,296 tokens, about the same as a page of text.

This gives you three practical rules for the rest of the course:

- **Resize on purpose.** Sending a 12-megapixel photo usually wastes tokens, money and latency, and the
  model may downscale it anyway. Pick the smallest size where the detail you need is still visible.
- **Crop when you can.** A receipt that fills 30% of a photo wastes 70% of the tokens on the table
  under it.
- **Small text needs pixels.** If the prices are 8 pixels tall after resizing, no model can read them.
  Accuracy problems on documents are often resolution problems.

## Pitfalls

- **Squashing changes shapes.** Resizing a tall receipt to a square distorts every letter. Models that
  keep the aspect ratio are better at documents for this reason.
- **Rotation tags.** Phone photos often store rotation in EXIF metadata rather than in the pixels. If
  you ignore it, the model sees a sideways receipt. The loading code in this course calls
  `ImageOps.exif_transpose` for this reason.
- **Comparing models by token count.** Two models can turn the same image into very different numbers
  of tokens. Compare cost and accuracy on your own images, not on parameter counts.

### Key takeaways

- A ViT cuts an image into fixed-size patches, embeds each one, adds position embeddings and runs a
  transformer over the sequence.
- CLIP-style encoders pool the patches into one vector per image; VLMs keep every patch token and
  feed them to a language model through a projector.
- Visual tokens grow with image area, so resolution is the main lever on cost, speed and the ability
  to read small text.
