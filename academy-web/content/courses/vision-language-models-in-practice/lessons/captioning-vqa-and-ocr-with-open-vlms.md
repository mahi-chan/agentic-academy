---
title: "Captioning, visual questions and OCR with open VLMs"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Run an open VLM with transformers' AutoModelForImageTextToText and a chat template"
  - "Caption product photos, answer questions about images and read text from receipts"
  - "Control speed, memory and accuracy with image size, greedy decoding and prompt wording"
resources:
  - title: "Image-text-to-text task guide"
    url: "https://huggingface.co/docs/transformers/tasks/image_text_to_text"
    type: documentation
    source: "Hugging Face"
    note: "apply_chat_template, generate and batch_decode for VLMs, the pattern vlm.py follows."
  - title: "Multimodal chat templates"
    url: "https://huggingface.co/docs/transformers/chat_templating_multimodal"
    type: documentation
    source: "Hugging Face"
    note: "How image blocks sit inside chat messages, and the pipeline alternative."
videos:
  - youtubeId: "_EMfJSmLSKE"
    title: "End-to-End (small) Vision Language Model Fine-tuning Tutorial | On DGX Spark"
    channel: "Daniel Bourke"
    note: "Goes beyond this lesson: once you can run a small VLM, this shows how to fine-tune one on your own data."
exercises:
  - title: "Caption the catalogue"
    prompt: |
      Write `caption_products(n=50)` in a new file captions.py that asks the VLM for a one-line
      caption of each of the first 50 products and saves `data/products/captions.jsonl` with id and
      caption. Then compare each caption with the catalogue's colour and category: in how many does
      the caption mention the right colour?
    hint: "Ask for a fixed format, e.g. 'Describe this product in under 12 words: colour, type, notable details.'"
    solution: |
      ```python
      import json
      from data import load_products
      from vlm import ask

      PROMPT = "Describe this product in under 12 words: colour, type and one notable detail."

      def caption_products(n=50):
          rows = []
          for p in load_products()[:n]:
              rows.append({"id": p["id"], "caption": ask(p["path"], PROMPT, max_new_tokens=40)})
          with open("data/products/captions.jsonl", "w") as f:
              f.writelines(json.dumps(r) + "\n" for r in rows)
          return rows

      if __name__ == "__main__":
          products = {p["id"]: p for p in load_products()}
          rows = caption_products()
          hits = sum(products[r["id"]]["colour"].lower() in r["caption"].lower() for r in rows)
          print(f"colour named correctly in {hits} of {len(rows)} captions")
      ```

      Exact string matching undercounts: the model may say "dark blue" for "Navy Blue" or "grey" for
      "Grey Melange". Read a sample of the misses and you will find three kinds: wording differences
      (not errors), genuine colour mistakes on tiny images, and catalogue labels that are wrong. The
      captions themselves are useful later: you can embed them as text and search them alongside the
      image vectors.
quiz:
  - question: "Why does vlm.py build the prompt with processor.apply_chat_template instead of an f-string?"
    options:
      - "Each model family uses its own special tokens for roles and image positions, and the template inserts them correctly"
      - "f-strings cannot contain images"
      - "apply_chat_template makes generation faster"
    answer: 0
    explanation: "Qwen, SmolVLM and Llama all mark images and turns differently. The chat template stored with each model writes the exact format it was trained on."
  - question: "Why decode only out[:, input_len:] after generate?"
    options:
      - "generate returns the prompt tokens followed by the new ones; slicing keeps only the answer"
      - "The first tokens are always padding"
      - "It removes the image from memory"
    answer: 0
    explanation: "Decoder-only models return the full sequence. Without the slice, every answer would start with the prompt text."
  - question: "A VLM misreads small prices on a large phone photo. What is the first thing to try?"
    options:
      - "Crop to the receipt or raise the image size limit so the digits get more pixels"
      - "Lower max_new_tokens"
      - "Turn on sampling with a high temperature"
    answer: 0
    explanation: "Reading errors on documents are often resolution errors. More pixels per character, by cropping or a larger size limit, usually helps more than prompt changes."
---

Now SnapShelf learns to look. In this lesson you write `vlm.py`, a single `ask(images, question)`
function over an open vision-language model, and use it for the three jobs the assistant needs:
captions for product photos, answers to visual questions, and reading the text on receipts.

## The ask function

```python title="vlm.py"
"""Ask an open vision-language model about one or more images."""
import os
import sys

import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

VLM = os.environ.get("SNAPSHELF_VLM", "Qwen/Qwen3-VL-2B-Instruct")
MAX_SIDE = 1024  # longest image side we send; bigger images cost more visual tokens
_loaded = {}


def load_vlm(name=VLM):
    if name not in _loaded:
        if torch.cuda.is_available():
            device, dtype = "cuda", torch.bfloat16
        elif torch.backends.mps.is_available():
            device, dtype = "mps", torch.float16
        else:
            device, dtype = "cpu", torch.float32
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(device).eval()
        _loaded[name] = (model, AutoProcessor.from_pretrained(name))
    return _loaded[name]


def load_image(path, max_side=MAX_SIDE):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # respect phone rotation tags
    img.thumbnail((max_side, max_side))
    return img


@torch.inference_mode()
def ask(image_paths, question, name=VLM, max_new_tokens=256, system=None):
    """Greedy answer to `question` about the images, in the order given."""
    model, processor = load_vlm(name)
    if isinstance(image_paths, (str, os.PathLike)):
        image_paths = [image_paths]
    images = [load_image(p) for p in image_paths]
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": question}]
    messages = [{"role": "user", "content": content}]
    if system:
        messages.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=images or None, return_tensors="pt")
    inputs = inputs.to(model.device, dtype=model.dtype)  # casts only the float tensors (pixel values)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/receipts/r000.png"
    question = sys.argv[2] if len(sys.argv) > 2 else "Describe this image in one sentence."
    print(f"{VLM}\nQ: {question}\nA: {ask(path, question)}")
```

How it works, step by step:

1. **Load once.** `load_vlm` picks a device and precision: bf16 on an NVIDIA GPU, float16 on Apple
   silicon, float32 on CPU. `AutoModelForImageTextToText` is the generic class for VLMs in transformers,
   so the same code loads Qwen3-VL, Qwen2.5-VL or SmolVLM. Note `dtype=`: current transformers
   documentation uses it, while older tutorials pass the same thing as `torch_dtype=`.
2. **Prepare images.** `load_image` applies the photo's EXIF rotation, converts to RGB and shrinks the
   longest side to 1,024 pixels. This one line sets most of the token cost.
3. **Build the conversation.** Each image becomes a `{"type": "image"}` placeholder in the user's
   message, followed by the question. `apply_chat_template` writes the model's own prompt format with
   image markers in the right places.
4. **Process and generate.** The processor turns the prompt and the PIL images into token ids and pixel
   values. `.to(model.device, dtype=model.dtype)` moves everything to the device and casts only the
   floating-point tensors. `do_sample=False` gives greedy, repeatable answers.
5. **Decode the new part.** `generate` returns prompt plus answer; we slice off the prompt.

The model is set by the `SNAPSHELF_VLM` environment variable. The default, `Qwen/Qwen3-VL-2B-Instruct`,
is Apache-licensed and reads documents well for its size. On a machine with little memory, use
`HuggingFaceTB/SmolVLM-256M-Instruct`; it is fast but much weaker on dense text.

```bash title="terminal"
python vlm.py data/receipts/r000.png "What shop is this receipt from and what is the total?"
SNAPSHELF_VLM=HuggingFaceTB/SmolVLM-256M-Instruct python vlm.py data/receipts/r000.png "What is the total?"
```

The first call downloads the weights (about 4.3 GB for Qwen3-VL-2B). Then the output has the shape:

```text title="output"
Qwen/Qwen3-VL-2B-Instruct
Q: What shop is this receipt from and what is the total?
A: <one or two sentences naming the shop and an amount>
```

For r000 the right answer is Volt Electronics and 27.77. Try both models on five receipts and note
which one gets the total right.

## Three jobs, three prompts

**Captioning** wants short, structured descriptions. Open-ended "describe this image" invites long,
flowery text. Ask for what you will use:

```python title="caption_demo.py"
from vlm import ask

print(ask("data/products/p15970.jpg", "Describe this product in under 12 words: colour, type, one detail."))
```

**Visual question answering (VQA)** works best with direct questions and an allowed way to say no:
"Is the shirt checked or plain? If you cannot tell, say 'cannot tell'." Giving the model an exit
lowers made-up answers, which module 6 measures.

**OCR and document reading** is where VLMs replaced classic OCR pipelines for many tasks. Ask for a
transcription first when you need everything, or for specific fields when you need a few:

```python title="read_receipt.py"
from vlm import ask

text = ask("data/receipts/r003.png", "Transcribe every line of this receipt exactly, one line per output line.",
           max_new_tokens=400)
print(text)
```

A transcription is easy to check by eye and good for search, but the assistant needs numbers in
fields. Module 5 turns this into JSON with a schema.

## Several images at once

`ask` accepts a list. The model sees the images in order and can compare them:

```python title="compare_demo.py"
from vlm import ask

print(ask(["data/receipts/r000.png", "data/receipts/r001.png"],
          "These are two receipts. Which one has the larger total, the first or the second?"))
```

Each image adds its own tokens, so four 1,024-pixel images can mean several thousand tokens of context.
That is fine on a GPU and slow on a CPU. Multimodal RAG in module 6 sends the top few search results in
one call like this.

## Speed and memory

Three settings matter far more than anything else:

- **Image size.** `MAX_SIDE` in vlm.py. Halving it cuts image tokens by about four. For receipts, start
  at 1,024 and lower it until accuracy drops on your test set.
- **Answer length.** `max_new_tokens` caps generation time; JSON for a receipt needs a few hundred
  tokens, a yes/no needs five.
- **Precision and hardware.** bf16 on a GPU is the sweet spot. On a CPU, a 2B model in float32 takes
  roughly 9 GB of RAM and tens of seconds per answer. A 4-bit build (with bitsandbytes on CUDA) halves
  memory again at a small accuracy cost.

For serving many requests, dedicated inference servers such as vLLM batch requests from many users and
are far faster than calling `generate` in a loop. The `ask` interface stays the same; only its body
changes.

## Pitfalls

- **Sampling by accident.** Some models ship a generation config with sampling turned on. Passing
  `do_sample=False` makes evaluation repeatable; transformers may warn that temperature is ignored,
  which is harmless.
- **Forgetting the image placeholder.** If the message has no `{"type": "image"}` block, the model
  never sees the image and will answer from the text alone, often confidently.
- **Chat history leaks.** Each `ask` call here is a fresh conversation. When you add follow-up questions,
  keep the images in the first user message, or the model loses them.
- **Judging a model on one image.** Every VLM gets some receipts right. Measure on 20 before you choose.

### Key takeaways

- `ask(images, question)` wraps load, resize, chat template, generate and decode for any transformers VLM.
- Prompts should ask for exactly what you will use, and give the model a way to say it cannot tell.
- Image size, answer length and precision decide speed and memory; measure accuracy before shrinking.
