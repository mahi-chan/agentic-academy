---
title: "Calling a hosted multimodal API"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Send local images to Claude with the Anthropic Python SDK as base64 content blocks"
  - "Estimate the token cost of an image before sending it, and read usage from the response"
  - "Handle stop reasons and decide when a hosted API is the right backend"
resources:
  - title: "Claude vision guide"
    url: "https://platform.claude.com/docs/en/build-with-claude/vision"
    type: documentation
    source: "Anthropic"
    note: "Image formats, size limits, the visual-token formula, cost tables and known limitations."
  - title: "Structured outputs"
    url: "https://platform.claude.com/docs/en/build-with-claude/structured-outputs"
    type: documentation
    source: "Anthropic"
    note: "messages.parse with a pydantic model, used by parse_api in this lesson and the next."
exercises:
  - title: "Local versus hosted on ten receipts"
    prompt: |
      For receipts r000 to r009, ask both backends "What is the total on this receipt? Reply with the
      number only." Compare each answer with labels.jsonl, and record time per call. Write down the
      accuracy, the mean seconds per call for each backend, and the cost of the hosted calls from the
      token counts printed by ask_api.
    hint: "Parse the reply with float(re.search(r'\\d+\\.\\d{2}', reply).group()) and compare with abs(x - truth) < 0.005."
    solution: |
      ```python
      import re
      import time

      from api import ask_api
      from data import load_receipts
      from vlm import ask

      Q = "What is the total on this receipt? Reply with the number only."
      for name, fn in (("local", ask), ("api", ask_api)):
          right, seconds = 0, []
          for r in load_receipts()[:10]:
              start = time.perf_counter()
              reply = fn(r["path"], Q)
              seconds.append(time.perf_counter() - start)
              m = re.search(r"\d+\.\d{2}", reply)
              right += bool(m) and abs(float(m.group()) - r["total"]) < 0.005
          print(f"{name}: {right}/10 correct, {sum(seconds) / 10:.1f}s per call")
      ```

      Each synthetic receipt is about 500 x 500 pixels, roughly 324 visual tokens, plus a short
      prompt: well under a cent per call at the default model's input price, a few dollars per thousand
      receipts. Expect the hosted model to be at least as accurate as a 2B local model here. The
      interesting result is the gap on your own harder photos (blur, crumpled paper, long receipts),
      which is where the choice between backends is usually made.
quiz:
  - question: "Using the 28 x 28 pixel rule from Anthropic's vision guide, about how many visual tokens does a 1,000 x 1,000 image cost?"
    options:
      - "About 1,300"
      - "About 28"
      - "About 1,000,000"
    answer: 0
    explanation: "ceil(1000 / 28) = 36 on each side, and 36 x 36 = 1,296 tokens, which matches the guide's table."
  - question: "Why does ask_api raise an error when stop_reason is not \"end_turn\"?"
    options:
      - "Other stop reasons such as max_tokens or refusal mean the text may be cut off or missing, and SnapShelf should not treat it as an answer"
      - "The SDK requires it"
      - "end_turn means the image was rejected"
    answer: 0
    explanation: "Checking the stop reason before reading the content is the documented practice. A truncated answer can look like a complete one."
  - question: "Which is a good reason to keep a local VLM backend even when the hosted one is more accurate?"
    options:
      - "Some photos must not leave the user's device, and local inference has no per-image cost"
      - "Hosted models cannot read receipts"
      - "Local models never hallucinate"
    answer: 0
    explanation: "Privacy, offline use and cost at high volume are the usual reasons to run open models, often with a hosted model as a fallback for hard cases."
---

Open models run anywhere, but the strongest vision models are hosted behind APIs. A good assistant
can use both: local by default for private or easy images, hosted for the hard ones or as an accuracy
baseline. This lesson adds `api.py`, a hosted backend with the same shape as `ask` from module 4, using
Anthropic's Claude through the official Python SDK.

## Setup

Install the SDK (already in the course's install line) and sign in once:

```bash title="terminal"
pip install anthropic
ant auth login   # or set ANTHROPIC_API_KEY
```

`anthropic.Anthropic()` with no arguments finds either credential. Never put a key in your code or in
a file you commit.

## The hosted backend

```python title="api.py"
"""Ask a hosted multimodal model (Claude) about images."""
import base64
import mimetypes
import sys
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-6"
_client = None


def client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
    return _client


def image_block(path):
    media_type = mimetypes.guess_type(str(path))[0] or "image/png"
    data = base64.standard_b64encode(Path(path).read_bytes()).decode("utf-8")
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


def _content(image_paths, text):
    if isinstance(image_paths, (str, Path)):
        image_paths = [image_paths]
    return [image_block(p) for p in image_paths] + [{"type": "text", "text": text}]


def ask_api(image_paths, question, model=MODEL, max_tokens=2048, system=None):
    extra = {"system": system} if system else {}
    resp = client().messages.create(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": _content(image_paths, question)}], **extra)
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"no usable answer: stop_reason={resp.stop_reason}")
    print(f"[api] input tokens {resp.usage.input_tokens}, output tokens {resp.usage.output_tokens}", file=sys.stderr)
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def parse_api(image_paths, instruction, schema, model=MODEL, max_tokens=4096):
    """Structured output: the reply is validated against a pydantic model by the SDK."""
    resp = client().messages.parse(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": _content(image_paths, instruction)}],
        output_format=schema)
    if resp.stop_reason != "end_turn":  # e.g. max_tokens, refusal, schema_enforcement_failed
        raise RuntimeError(f"no usable output: stop_reason={resp.stop_reason}")
    return resp.parsed_output


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/receipts/r000.png"
    question = sys.argv[2] if len(sys.argv) > 2 else "What shop is this receipt from, and what is the total?"
    print(ask_api(path, question))
```

**Images as content blocks.** The Messages API takes a list of content blocks per message. An image
block carries the image's media type and its bytes as base64 text; a text block carries the question.
Images go before the question, the order Anthropic's guide shows. PNG, JPEG, GIF and WebP are
accepted.

**One function, same shape.** `ask_api(image_paths, question)` mirrors `vlm.ask`, so the rest of
SnapShelf can switch backends with one flag. `parse_api` is new: it passes a pydantic model as
`output_format` to `client.messages.parse`, and the SDK sends it as a JSON schema, validates the reply
and returns a typed object in `parsed_output`. The next lesson builds the `Receipt` model it fills.

**Stop reasons.** Every response has a `stop_reason`. `end_turn` means the model finished. `max_tokens`
means it was cut off; `refusal` means it declined; with structured outputs, newer models can also
stop with `schema_enforcement_failed`. In all of those cases the text is not a trustworthy answer, so
the function raises instead of returning half a result. The SDK already retries rate limits and
network errors for you, so you do not need your own retry loop.

**The model.** `MODEL = "claude-opus-5-6"` is the current Opus model. The same code works with smaller
models in the family, which cost much less per token; whether they are accurate enough on your
receipts is an evaluation question for module 6, not a guess. Some production setups also turn on the
API's server-side fallbacks so a refused request is retried on another model; for a course project,
handling the stop reason is enough.

```bash title="terminal"
python api.py data/receipts/r000.png "What shop is this receipt from, and what is the total?"
```

It prints a usage line to stderr and then the answer:

```text title="output"
[api] input tokens <n>, output tokens <m>
<a sentence naming Volt Electronics and 27.77>
```

## What an image costs

Anthropic's vision guide gives the rule: Claude processes images in 28 x 28 pixel patches, and an
image costs `ceil(width / 28) x ceil(height / 28)` visual tokens. Images above a model's limits are
downscaled first: 1,568 pixels on the long edge and 1,568 tokens for standard-resolution models, and
2,576 pixels and 4,784 tokens for the high-resolution tier (Claude 4.7 and later). You can estimate the
cost before sending, with `visual_tokens` from module 1:

```python title="api_cost.py"
from PIL import Image

from patches import visual_tokens

PRICE_PER_MTOK = 4.00  # input price in USD per million tokens for the default model; check current pricing

w, h = Image.open("data/receipts/r000.png").size
tokens = visual_tokens(w, h, 28)
print(f"{w}x{h} px -> about {tokens} image tokens -> ${tokens * PRICE_PER_MTOK / 1e6:.5f} per call, before text")
```

The synthetic receipts are small, so a call costs a fraction of a cent. A 12-megapixel phone photo
would be downscaled to the model's limit, costing a few thousand tokens. Compare the estimate with
`resp.usage.input_tokens`, which also counts your prompt text.

The same guide lists limits worth knowing: up to 8,000 x 8,000 pixels per image, up to 10 MB per image
on the API, a stricter size limit when a request has more than 20 images, and known weak spots (exact
counting, precise locations, very small or rotated images).

## Privacy and cost decisions

Sending an image to an API sends everything in it: names on a receipt, faces in the background, a
card's last digits. For SnapShelf, a reasonable policy is:

- **Local first** for anything the user marks private, and whenever the local model's answer passes
  validation (module 5) and consistency checks.
- **Hosted on demand** for receipts the local model fails on, or when the user asks for it.
- **Never silently.** Show which backend answered, as the assistant does with its `route` field.

## Pitfalls

- **Huge base64 payloads.** Resize before encoding; there is no benefit in uploading pixels the API
  will throw away when it downscales.
- **Wrong media type.** Sending a JPEG labelled as PNG can fail. `mimetypes.guess_type` reads the file
  extension, so keep extensions honest.
- **Hidden costs in loops.** Re-sending the same images on every turn of a conversation pays for them
  every time. Cache results such as extracted receipts instead of asking again.

### Key takeaways

- Images go to the Messages API as base64 content blocks before the text; `ask_api` mirrors `vlm.ask`.
- Visual tokens are about width/28 x height/28, capped by each model's resolution limit, so you can
  price a call before sending it.
- Check `stop_reason` before trusting the text, and choose local or hosted per image based on privacy,
  difficulty and cost.
