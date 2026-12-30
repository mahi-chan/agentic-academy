---
title: "Setting up SnapShelf: receipts with answers and a product catalogue"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Set up the SnapShelf project and its Python environment"
  - "Generate receipt images whose correct fields are known, so every later model can be scored"
  - "Download a public product-photo collection and describe every image in one list"
resources:
  - title: "fashion-product-images-small"
    url: "https://huggingface.co/datasets/ashraq/fashion-product-images-small/viewer/default/train?p=0"
    type: dataset
    source: "Hugging Face Hub"
    note: "44,000 small product photos with category, colour and a display name per item."
  - title: "Stream a dataset"
    url: "https://huggingface.co/docs/datasets/stream"
    type: documentation
    source: "Hugging Face Datasets"
    note: "How streaming=True and take(n) read only the rows you need."
videos:
  - youtubeId: "_BZearw7f0w"
    title: "Hugging Face Datasets overview (Pytorch)"
    channel: "Hugging Face"
    note: "A short tour of loading datasets from the Hub, the library fetch_products uses."
exercises:
  - title: "Make the receipts harder"
    prompt: |
      Real receipt photos are crooked, blurry and sometimes faded. Add a `hard=True` option to
      `make_receipts` that rotates by up to 8 degrees, blurs up to radius 1.5 and lowers the contrast,
      and writes to `data/receipts_hard/`. Keep the labels identical in format. Look at three images
      and check a person could still read every total.
    hint: "Pass the ranges into render_receipt, and use ImageEnhance.Contrast(img).enhance(0.6) for fading."
    solution: |
      ```python
      from PIL import ImageEnhance, ImageFilter

      def render_receipt(r, rng, hard=False):
          lines = _receipt_lines(r)
          height = 40 + sum(size + 10 for _, size in lines)
          img = Image.new("RGB", (480, height), (250, 248, 240))
          draw = ImageDraw.Draw(img)
          y = 20
          for text, size in lines:
              draw.text((24, y), text, fill=(30, 30, 30), font=_font(size))
              y += size + 10
          angle, blur = (8.0, 1.5) if hard else (2.5, 0.8)
          img = img.rotate(rng.uniform(-angle, angle), expand=True, fillcolor=(90, 90, 90))
          img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, blur)))
          if hard:
              img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.5, 0.8))
          return img
      ```

      Give `make_receipts` a `hard=False` argument, choose `out = DATA / ("receipts_hard" if hard
      else "receipts")`, and pass `hard` through. Keep the same seed so the two sets hold the same
      receipts: then any drop in accuracy in module 6 is caused by image quality alone.
quiz:
  - question: "Why does SnapShelf generate its own receipts instead of only using photos of real ones?"
    options:
      - "Because the true value of every field is known, so extraction can be scored automatically"
      - "Because real receipts cannot be read by VLMs"
      - "Because synthetic images are smaller on disk"
    answer: 0
    explanation: "Evaluation needs ground truth. Real receipts are the final test, but you would have to label every field by hand first."
  - question: "What does `streaming=True` change when loading a Hub dataset?"
    options:
      - "Rows are downloaded as you iterate, so taking 1,500 rows does not download all 44,000"
      - "Images are compressed before download"
      - "The dataset is cached in memory instead of on disk"
    answer: 0
    explanation: "A streaming dataset is an IterableDataset. take(n) stops after n rows, which keeps the download small."
---

The course project is **SnapShelf**, a personal assistant for two kinds of photos people keep on
their phones: products they own or want, and receipts. By the end it will find photos from a text
description, read receipts into clean JSON, and answer questions over the images with citations.

A project like this lives or dies by evaluation. "The model read the receipt" is not a result; "the
model got the total right on 19 of 20 receipts" is. So the first thing we build is data with known
answers.

## The project layout

```text title="layout"
snapshelf/
├── data.py          # this lesson: receipts, products, one collection list
├── patches.py       # last lesson: patch and token arithmetic
├── embed.py         # module 2: CLIP and SigLIP embeddings
├── zero_shot.py     # module 2: zero-shot categories
├── index.py         # module 3: FAISS search index
├── search_eval.py   # module 3: recall@k for search
├── vlm.py           # module 4: open VLMs with transformers
├── api.py           # module 5: a hosted multimodal API
├── schema.py        # module 5: the Receipt model
├── extract.py       # module 5: photo -> validated JSON
├── evaluate.py      # module 6: accuracy and hallucination checks
├── assistant.py     # module 6: the finished assistant
└── data/
    ├── receipts/    # r000.png ... r059.png and labels.jsonl
    └── products/    # p<id>.jpg and products.csv
```

Create a virtual environment and install what the whole course uses:

```bash title="terminal"
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch transformers accelerate datasets pillow numpy faiss-cpu pydantic anthropic
```

Everything runs on a laptop CPU. Modules 2 and 3 take a few minutes on CPU; module 4's 2-billion
parameter VLM is slow on CPU (tens of seconds per answer) and much faster on any GPU, including a free
Colab one. Module 4 shows smaller models for weak machines.

## Receipts with ground truth

`make_receipts` invents 60 purchases at four shops, with two to four items each, a tax rate per shop,
and a payment method. It draws each receipt as an image with Pillow, tilts it by up to 2.5 degrees,
adds a little blur, and saves the true fields to `labels.jsonl`. Every number on the image is
computed, so the labels are exactly right: line totals are quantity times unit price, the subtotal is
their sum, and the total is subtotal plus tax.

```python title="data.py"
"""SnapShelf data: synthetic receipts with ground truth, product photos, and one collection list."""
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DATA = Path("data")
RECEIPTS = DATA / "receipts"
PRODUCTS = DATA / "products"

MERCHANTS = {
    "Blue Fern Cafe": [("Flat white", 3.40), ("Croissant", 2.80), ("Iced latte", 3.90), ("Banana bread", 3.10), ("Green tea", 2.50)],
    "Northside Grocers": [("Oat milk 1L", 1.95), ("Bananas", 1.20), ("Rice 2kg", 4.60), ("Eggs x12", 3.75), ("Olive oil", 6.40), ("Tomatoes", 2.10)],
    "Volt Electronics": [("USB-C cable", 9.99), ("Phone case", 14.50), ("AA batteries x4", 4.25), ("Wireless mouse", 19.90)],
    "Paper Lantern Books": [("Paperback novel", 11.99), ("Notebook A5", 5.50), ("Gel pens x3", 3.80), ("Bookmark", 1.50)],
}
TAX_RATE = {"Blue Fern Cafe": 0.05, "Northside Grocers": 0.0, "Volt Electronics": 0.15, "Paper Lantern Books": 0.05}
PAYMENTS = ["cash", "card", "mobile"]


def _font(size):
    return ImageFont.load_default(size=size)  # bundled font, Pillow 10.1 or later


def _receipt_lines(r):
    lines = [(r["merchant"].upper(), 30), (f"Date: {r['date']}", 22), ("-" * 30, 22)]
    for it in r["items"]:
        lines.append((f"{it['quantity']} x {it['name']}", 22))
        lines.append((f"    @ {it['unit_price']:.2f}{it['line_total']:>14.2f}", 22))
    lines += [("-" * 30, 22), (f"Subtotal{r['subtotal']:>20.2f}", 22), (f"Tax{r['tax']:>25.2f}", 22),
              (f"TOTAL {r['currency']}{r['total']:>18.2f}", 26), (f"Paid by {r['payment_method']}", 22), ("Thank you!", 22)]
    return lines


def render_receipt(r, rng):
    lines = _receipt_lines(r)
    height = 40 + sum(size + 10 for _, size in lines)
    img = Image.new("RGB", (480, height), (250, 248, 240))
    draw = ImageDraw.Draw(img)
    y = 20
    for text, size in lines:
        draw.text((24, y), text, fill=(30, 30, 30), font=_font(size))
        y += size + 10
    img = img.rotate(rng.uniform(-2.5, 2.5), expand=True, fillcolor=(90, 90, 90))  # a slightly crooked photo
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 0.8)))


def make_receipts(n=60, seed=7):
    """Write n receipt images and labels.jsonl with the true fields of each one."""
    rng = random.Random(seed)
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    labels = []
    for i in range(n):
        merchant = rng.choice(list(MERCHANTS))
        picks = rng.sample(MERCHANTS[merchant], rng.randint(2, 4))
        items = []
        for name, price in picks:
            q = rng.randint(1, 3)
            items.append({"name": name, "quantity": q, "unit_price": price, "line_total": round(q * price, 2)})
        subtotal = round(sum(it["line_total"] for it in items), 2)
        tax = round(subtotal * TAX_RATE[merchant], 2)
        r = {"id": f"r{i:03d}", "merchant": merchant, "date": f"2026-{rng.randint(9, 12):02d}-{rng.randint(1, 28):02d}",
             "currency": "USD", "items": items, "subtotal": subtotal, "tax": tax,
             "total": round(subtotal + tax, 2), "payment_method": rng.choice(PAYMENTS)}
        path = RECEIPTS / f"{r['id']}.png"
        render_receipt(r, rng).save(path)
        labels.append({**r, "path": str(path)})
    with open(RECEIPTS / "labels.jsonl", "w") as f:
        for r in labels:
            f.write(json.dumps(r) + "\n")
    return labels


def fetch_products(n=1500):
    """Save the first n product photos of a public fashion catalogue, with their metadata."""
    from datasets import load_dataset  # streaming reads only the rows we take

    PRODUCTS.mkdir(parents=True, exist_ok=True)
    rows = []
    ds = load_dataset("ashraq/fashion-product-images-small", split="train", streaming=True)
    for row in ds.take(n):
        path = PRODUCTS / f"p{row['id']}.jpg"
        row["image"].convert("RGB").save(path, quality=95)
        rows.append({"id": f"p{row['id']}", "path": str(path), "name": row["productDisplayName"],
                     "category": row["articleType"], "colour": row["baseColour"], "gender": row["gender"]})
    with open(PRODUCTS / "products.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_receipts():
    with open(RECEIPTS / "labels.jsonl") as f:
        return [json.loads(line) for line in f]


def load_products():
    with open(PRODUCTS / "products.csv", newline="") as f:
        return list(csv.DictReader(f))


def load_collection():
    """Every image SnapShelf knows about, as dicts with id, path and kind."""
    items = [{"id": p["id"], "path": p["path"], "kind": "product", "name": p["name"],
              "category": p["category"], "colour": p["colour"]} for p in load_products()]
    items += [{"id": r["id"], "path": r["path"], "kind": "receipt", "name": f"receipt from {r['merchant']}"}
              for r in load_receipts()]
    return items


if __name__ == "__main__":
    receipts = make_receipts()
    print(f"receipts: {len(receipts)} images in {RECEIPTS}, first total {receipts[0]['total']:.2f}")
    if (PRODUCTS / "products.csv").exists():
        products = load_products()
    else:
        products = fetch_products()
    print(f"products: {len(products)} images in {PRODUCTS}, e.g. {products[0]['name']!r} ({products[0]['category']})")
    items = load_collection()
    kinds = {k: sum(it["kind"] == k for it in items) for k in ("product", "receipt")}
    print(f"collection: {len(items)} images {kinds}")
```

```bash title="terminal"
python data.py
```

The first run downloads 1,500 product photos, which takes a minute or two. It prints three lines like:

```text title="output"
receipts: 60 images in data/receipts, first total 27.77
products: 1500 images in data/products, e.g. '...' (...)
collection: 1560 images {'product': 1500, 'receipt': 60}
```

The receipt line is the same on every machine because the generator uses a fixed seed. Open
`data/receipts/r000.png`: a tilted till slip from Volt Electronics with a wireless mouse and batteries,
total 27.77. The matching line in `labels.jsonl` holds the same numbers as JSON.

## The product photos

`fetch_products` streams the first 1,500 rows of a public catalogue of fashion products on the Hugging
Face Hub. Each row has an image, a display name such as "Turtle Check Men Navy Blue Shirt", an
`articleType` such as Shirts or Watches, and a `baseColour`. We keep the category and colour because
they will grade the search engine in module 3: a search for "navy blue shirts" should return products
labelled navy blue and shirts.

The images are small, about 60 pixels wide. That is a real limitation: CLIP upsamples them to 224
pixels, which is fine for "a black watch" but not for reading a brand name. Treat it as a reminder that
the right resolution depends on the question. You can add your own photos later; the capstone does.

## One list for everything

`load_collection` returns one dictionary per image with an `id`, a `path`, a `kind` ("product" or
"receipt") and a short `name`. Every later module takes this list as input: the index embeds every
`path`, search results carry the `kind` so we can filter, and the assistant cites `id`s.

Keeping metadata in plain files (CSV and JSON Lines) instead of a database is a deliberate choice for a
course project: you can open them in an editor, diff them, and rebuild everything from them.

## Image hygiene

A few habits prevent bugs that look like model errors:

- **Always `convert("RGB")`.** PNGs can be RGBA or palette images and some JPEGs are CMYK. Processors
  expect three channels.
- **Respect EXIF rotation.** `ImageOps.exif_transpose` applies a phone's rotation tag. The VLM loader in
  module 4 does this.
- **Keep originals.** Resize copies for the model; never overwrite the file the user gave you.
- **Never mix your test images into anything you tune on.** If you tweak prompts on receipts r000 to
  r019, report final accuracy on r020 onwards.

### Key takeaways

- SnapShelf is built in small files that all share `data.py`'s collection list.
- Synthetic receipts give exact ground truth, so extraction can be scored without hand labelling.
- The product photos come with category and colour labels that will grade text-to-image search.
