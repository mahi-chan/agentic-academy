---
title: "Structured extraction from images with schema validation"
type: handsOn
estimatedMinutes: 60
objectives:
  - "Define a receipt schema with pydantic and use it as both the prompt contract and the validator"
  - "Extract receipts to JSON with a local VLM, repairing invalid replies with one guided retry"
  - "Use the hosted API's structured outputs, and check the arithmetic a receipt promises"
resources:
  - title: "Pydantic models"
    url: "https://pydantic.dev/docs/validation/latest/concepts/models/"
    type: documentation
    source: "Pydantic"
    note: "BaseModel, model_validate, model_json_schema and ValidationError, all used in this lesson."
  - title: "Structured outputs"
    url: "https://platform.claude.com/docs/en/build-with-claude/structured-outputs"
    type: documentation
    source: "Anthropic"
    note: "How messages.parse turns a pydantic model into a schema the model must follow."
videos:
  - youtubeId: "yj-wSRJwrrc"
    title: "Pydantic is all you need: Jason Liu"
    channel: "AI Engineer"
    note: "The case for schemas as the interface between language models and code, from the author of instructor."
exercises:
  - title: "Add a field without breaking anything"
    prompt: |
      Some receipts show a discount line. Add an optional `discount: float | None` field to Receipt
      (null when there is no discount), update check_totals so subtotal - discount + tax = total when a
      discount exists, and add a discount to one receipt in five in data.py. Regenerate the receipts
      and confirm the local extractor still validates on the old and new layouts.
    hint: "Make the field required but nullable, like payment_method, so the model must decide and the schema stays strict."
    solution: |
      ```python
      # schema.py: add to Receipt
      discount: float | None = Field(description="Discount amount if a discount line is printed, else null")

      # schema.py: in check_totals, replace the last check
      discount = r.discount or 0.0
      if abs(r.subtotal - discount + r.tax - r.total) > tol:
          problems.append(f"subtotal - discount + tax = {r.subtotal - discount + r.tax:.2f}, total says {r.total:.2f}")
      ```

      In data.py, draw a "Discount" line between subtotal and tax when `rng.random() < 0.2`, compute
      the total from the discounted amount, and store `"discount": None` for receipts without one so
      every label has the same keys. Required-but-nullable is the pattern to remember: an optional
      field with a default lets a model silently leave it out, while a required nullable field forces
      an explicit null that you can count in evaluation.
quiz:
  - question: "Why is Receipt.payment_method declared as Literal[\"cash\", \"card\", \"mobile\"] | None with no default?"
    options:
      - "The model must always fill it, and can only choose one of three values or an explicit null"
      - "Because pydantic does not support default values"
      - "So the field can hold any string"
    answer: 0
    explanation: "A required nullable enum keeps outputs strict: no missing key, no free text like 'Visa ending 1234', and null when the receipt does not say."
  - question: "The local model returns valid JSON whose items add up to 9.20 while the total says 9.70. What does SnapShelf do?"
    options:
      - "Keep the receipt and report the mismatch from check_totals, so a person or a retry can resolve it"
      - "Reject the reply as invalid JSON"
      - "Silently replace the total with the sum of the items"
    answer: 0
    explanation: "Schema validation checks shape; arithmetic checks catch misreads. The mismatch is a signal to review, not a reason to throw away the other fields or to guess."
  - question: "What does the retry in extract_local send back to the model?"
    options:
      - "The same prompt plus the validation error, so it can fix the specific mistake"
      - "Only the word 'again'"
      - "The ground-truth label"
    answer: 0
    explanation: "Telling the model what was wrong (a bad date format, a missing field) fixes most invalid replies in one retry. Ground truth is never available in real use."
---

Captions and answers are text. SnapShelf needs data: a merchant, a date, line items and totals it can
add up, filter and store. This lesson turns a receipt photo into a validated `Receipt` object, with
the same schema driving the local model's prompt, the hosted API's structured output, and the checks
that catch misreads.

## One schema, three jobs

```python title="schema.py"
"""The shape of a receipt, as SnapShelf stores it."""
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class LineItem(BaseModel):
    name: str = Field(description="Item name exactly as printed")
    quantity: int = Field(description="How many were bought")
    unit_price: float = Field(description="Price of one item")
    line_total: float = Field(description="Price printed on the item's line")

    @field_validator("quantity")
    @classmethod
    def positive(cls, v):
        if v < 1:
            raise ValueError("quantity must be at least 1")
        return v


class Receipt(BaseModel):
    merchant: str = Field(description="Shop name at the top of the receipt")
    date: str = Field(description="Purchase date as YYYY-MM-DD")
    currency: str = Field(description="Three-letter currency code, e.g. USD")
    items: list[LineItem]
    subtotal: float
    tax: float
    total: float
    payment_method: Literal["cash", "card", "mobile"] | None = Field(description="null if not printed")

    @field_validator("date")
    @classmethod
    def iso_date(cls, v):
        date.fromisoformat(v)  # raises ValueError for anything that is not YYYY-MM-DD
        return v


def check_totals(r: Receipt, tol=0.011):
    """Arithmetic the receipt itself promises. Returns a list of problems (empty means consistent)."""
    problems = []
    for it in r.items:
        if abs(it.quantity * it.unit_price - it.line_total) > tol:
            problems.append(f"{it.name}: {it.quantity} x {it.unit_price} != {it.line_total}")
    if abs(sum(it.line_total for it in r.items) - r.subtotal) > tol:
        problems.append(f"items sum to {sum(it.line_total for it in r.items):.2f}, subtotal says {r.subtotal:.2f}")
    if abs(r.subtotal + r.tax - r.total) > tol:
        problems.append(f"subtotal + tax = {r.subtotal + r.tax:.2f}, total says {r.total:.2f}")
    return problems
```

The pydantic model is the contract:

1. **Prompt.** `Receipt.model_json_schema()` produces a JSON Schema, with each field's description,
   that we paste into the local model's prompt.
2. **Validator.** `Receipt.model_validate(data)` checks types, required fields and the custom rules:
   quantity at least 1, and a date in `YYYY-MM-DD` form. Anything else raises `ValidationError`.
3. **Structured output.** The hosted API's `messages.parse` takes the same class and returns an
   instance of it.

Design choices that make extraction reliable:

- **Every field required.** Optional fields with defaults let a model skip what it did not see, and you
  cannot tell "absent" from "forgot". `payment_method` is required but can be null.
- **Enums for closed sets.** "card" is easier to aggregate than "VISA CONTACTLESS".
- **Descriptions on fields.** "Purchase date as YYYY-MM-DD" in the schema is the instruction the model
  reads.
- **Validation rules for formats, not for arithmetic.** A receipt whose numbers do not add up is still
  worth keeping. `check_totals` reports problems separately instead of rejecting the receipt.

## The extractor

```python title="extract.py"
"""Turn a receipt photo into a validated Receipt."""
import json
import re
import sys

from pydantic import ValidationError

from schema import Receipt, check_totals

INSTRUCTION = (
    "Read this receipt. Copy the shop name, date, every line item, subtotal, tax, total and payment method "
    "exactly as printed. Use null for payment_method if it is not printed. Do not add items that are not on it."
)
LOCAL_PROMPT = INSTRUCTION + "\nReturn only one JSON object matching this JSON Schema, with no other text:\n{schema}"


class ExtractionError(Exception):
    pass


def parse_json_block(text):
    """The JSON object inside a model reply, with or without ```json fences."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start:end + 1])


def extract_local(path, retries=1):
    from vlm import ask

    schema = json.dumps(Receipt.model_json_schema())
    prompt = LOCAL_PROMPT.format(schema=schema)
    for attempt in range(retries + 1):
        reply = ask(path, prompt, max_new_tokens=768)
        try:
            return Receipt.model_validate(parse_json_block(reply))
        except (ValueError, ValidationError) as err:  # bad JSON or wrong fields: show the model its mistake once
            error = " ".join(str(err).split())[:300]  # one line: which field failed and why
            prompt = LOCAL_PROMPT.format(schema=schema) + f"\nYour last reply was rejected: {error}. Fix it."
    raise ExtractionError(f"{path}: no valid receipt after {retries + 1} tries ({error})")


def extract_receipt(path, backend="local"):
    """Returns (Receipt, problems), where problems lists totals that do not add up."""
    if backend == "api":
        from api import parse_api

        receipt = parse_api(path, INSTRUCTION, Receipt)
    else:
        receipt = extract_local(path)
    return receipt, check_totals(receipt)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/receipts/r000.png"
    backend = sys.argv[2] if len(sys.argv) > 2 else "local"
    receipt, problems = extract_receipt(path, backend)
    print(receipt.model_dump_json(indent=2))
    print("checks:", "all totals add up" if not problems else "; ".join(problems))
```

**Local path.** `extract_local` asks the VLM for JSON matching the schema, then:

- `parse_json_block` strips Markdown fences and anything around the outermost braces. Small models
  often wrap JSON in fences or add a sentence before it.
- `Receipt.model_validate` checks the result. Both `json.JSONDecodeError` and pydantic's
  `ValidationError` are subclasses of `ValueError`, so one `except` catches bad JSON and bad fields.
- On failure, the prompt is sent again with the error squeezed onto one line and appended, for
  example `1 validation error for Receipt date Value error, Invalid isoformat string: '12/09/2026'`.
  That names the field and the problem. One guided retry fixes most format slips; more retries rarely
  help and add cost.

**Hosted path.** `extract_receipt(path, "api")` calls `parse_api` from the last lesson with the same
instruction and the `Receipt` class. Anthropic's structured outputs constrain the reply to the schema,
so invalid JSON is not something you handle; you still check `stop_reason` and run `check_totals`.

```bash title="terminal"
python extract.py data/receipts/r000.png
python extract.py data/receipts/r000.png api
```

A successful run prints the receipt as JSON and one line of checks:

```text title="output"
{
  "merchant": "...",
  "date": "2026-..-..",
  "currency": "USD",
  "items": [ {"name": "...", "quantity": 1, "unit_price": ..., "line_total": ...}, ... ],
  "subtotal": ...,
  "tax": ...,
  "total": ...,
  "payment_method": "..."
}
checks: all totals add up
```

For r000 the correct values are in the first line of `data/receipts/labels.jsonl`: Volt Electronics,
2026-09-12, a wireless mouse and AA batteries, total 27.77, paid by mobile. If the checks line lists a
problem instead, compare the JSON with the image: usually one digit was misread, and the arithmetic
check found it.

## Why arithmetic checks matter

Schema validation proves the reply has the right shape. It cannot prove the numbers are right. Receipts
are unusual documents because they contain their own checksums: quantity times price equals line
total, line totals sum to the subtotal, subtotal plus tax equals the total. A misread digit almost
always breaks one of these equations.

This gives SnapShelf a confidence signal for free:

- **All checks pass:** very likely correct. Store it.
- **One check fails:** likely one misread number. Retry with the hosted backend, or flag it for the
  user to confirm.
- **Several fail:** probably a bad photo. Ask for a better one.

The same idea works for other documents: invoices (line totals and VAT), bank statements (running
balances), timesheets (hours per day add up to the weekly total). Look for the redundancy a document
already has before writing any model-based checker.

## Prompting for extraction

The instruction in extract.py follows a few rules that hold across models:

- **Say "exactly as printed".** Without it, models normalise names ("Banana bread" to "banana bread
  slice") and round numbers.
- **Tell it what to do when something is missing.** "Use null if it is not printed" prevents invented
  values.
- **Forbid additions.** "Do not add items that are not on it" reduces hallucinated lines, a common
  failure on blurry receipts.
- **Ask for JSON only.** Small models still sometimes add text; `parse_json_block` tolerates it.

## Pitfalls

- **Floating-point money.** Floats are fine for comparing within a tolerance, as here. For accounting,
  convert to integer cents or `Decimal` before summing many receipts.
- **Dates in local formats.** "12/09/2026" is 12 September in some countries and 9 December in others.
  Asking for ISO dates moves that decision to the model; if your users are in one country, say which
  format the receipt uses in the prompt.
- **Validating too strictly.** Rejecting a receipt because the tax looks odd throws away the merchant,
  date and items that were read correctly. Validate format strictly and consistency softly.

### Key takeaways

- A pydantic model is the prompt contract, the validator and the structured-output type at once.
- Parse leniently (strip fences), validate strictly, and retry once with the error message.
- Receipts carry their own checksums; `check_totals` turns them into a free signal that a number was
  misread.
