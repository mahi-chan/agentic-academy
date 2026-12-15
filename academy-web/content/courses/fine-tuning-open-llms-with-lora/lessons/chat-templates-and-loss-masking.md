---
title: "Chat templates and loss masking"
type: handsOn
estimatedMinutes: 55
objectives:
  - "Render a conversation with the model's own chat template and read the result"
  - "Train only on assistant tokens with assistant_only_loss"
  - "Verify the masking by decoding the tokens that carry loss"
resources:
  - title: "TRL documentation: SFT Trainer"
    url: "https://huggingface.co/docs/trl/sft_trainer"
    type: documentation
    source: "Hugging Face"
    note: "See the sections on assistant_only_loss and completion_only_loss."
exercises:
  - title: "Measure the masked share"
    prompt: |
      Run inspect_masking.py on 100 records from train.jsonl (loop over the first 100
      items of trainer.train_dataset). Report the average fraction of tokens that carry
      loss. Then shorten SYSTEM to one sentence and run it again. What changed, and why
      does it matter for training speed but not for what the model learns?
    hint: "Masked tokens still go through the forward pass; they just add nothing to the loss."
    solution: |
      With the long system prompt only a small share of tokens (often 15 to 30%) carry
      loss. A shorter system prompt raises that share and makes every step cheaper,
      because fewer tokens are processed. What the model learns is the same, because
      the system tokens were masked anyway. Keep the production prompt and the
      training prompt identical, whatever length you pick.
quiz:
  - question: "What does assistant_only_loss=True change?"
    options:
      - "The model only sees assistant messages"
      - "Labels for system and user tokens become -100 so only assistant tokens add to the loss"
      - "Assistant messages are removed from the input"
    answer: 1
    explanation: "The model still reads the whole conversation as context, but gradients come only from the tokens you want it to produce."
  - question: "Why should you never hand-write special tokens like <|im_start|> in training data?"
    options:
      - "They are not allowed in JSON"
      - "The chat template adds them, and doing it yourself risks a mismatch with inference"
      - "They make the dataset larger"
    answer: 1
    explanation: "Inference servers apply the model's template. Training with a different layout teaches the model a format it will never see in use."
videos:
  - youtubeId: "zduSFxRajkE"
    title: "Let's build the GPT Tokenizer"
    channel: "Andrej Karpathy"
---

A chat model does not see "messages". It sees one long token sequence with special
markers around each turn, produced by a **chat template** that ships with the
tokenizer. If your training data is laid out differently from how the model is
prompted in production, it learns habits tied to a layout it will never see again.
This lesson shows you the template, then makes sure the model learns only from the
part of each example you care about.

## Look at the template

Every Hugging Face tokenizer for a chat model has a `chat_template`.
`apply_chat_template` renders a list of messages into the exact string the model
expects:

```python title="show_template.py"
import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
record = json.loads(open("train.jsonl").readline())

text = tok.apply_chat_template(record["messages"], tokenize=False)
print(text)

prompt_only = tok.apply_chat_template(
    record["messages"][:-1],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
print(prompt_only[-200:])
```

For Qwen3 you will see each turn wrapped in `<|im_start|>role` and `<|im_end|>`
markers. Qwen3 models also support a "thinking" mode in which the model writes
reasoning inside `<think>` tags before answering. For a fast classifier you want
non-thinking mode, so pass `enable_thinking=False` when you build prompts for
inference. Other model families accept different template arguments; read the model
card.

The second print shows the prompt with `add_generation_prompt=True`: the string ends
with the opening of an assistant turn. That is exactly what your server will send at
inference time, and generation continues from there.

## Why mask the loss

Each training record contains a long system prompt, the customer's email, and a short
JSON answer. If you compute the loss on every token, most of the gradient comes from
teaching the model to predict the system prompt and the customer's words. That is
wasted effort at best. At worst the model starts imitating customers.

The fix is to set the label of every non-assistant token to `-100`, the value PyTorch's
cross-entropy ignores. The model still reads the system prompt and the email as
context; it is only graded on what it should write.

TRL gives you two switches, depending on the dataset format:

- **Conversational data** (`messages`): set `assistant_only_loss=True` in `SFTConfig`.
  This needs a chat template with `{% generation %}` markers around assistant content.
  Many official templates lack them, so TRL ships training versions of common
  templates (Qwen3 included) and swaps one in automatically when you turn this on.
- **Prompt-completion data** (`prompt` and `completion` columns): loss is computed on
  the completion only by default, controlled by `completion_only_loss`.

## Prove the masking works

Never trust a flag you have not checked. This script builds the trainer without
training, collates one example, and decodes only the tokens that carry loss.

```python title="inspect_masking.py"
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(MODEL)
train = load_dataset("json", data_files="train.jsonl", split="train")

args = SFTConfig(
    output_dir="tmp",
    max_length=1024,
    assistant_only_loss=True,
    report_to="none",
)
trainer = SFTTrainer(
    model=MODEL,
    args=args,
    train_dataset=train,
    peft_config=LoraConfig(r=16, target_modules="all-linear", task_type="CAUSAL_LM"),
)

batch = trainer.data_collator([trainer.train_dataset[0]])
ids, labels = batch["input_ids"][0], batch["labels"][0]
print("Tokens that carry loss:")
print(tok.decode(ids[labels != -100]))
print(f"{int((labels != -100).sum())} of {len(labels)} tokens carry loss")
```

The decoded text should be the assistant's JSON followed by the end-of-turn marker,
and nothing else. The end marker matters: it is how the model learns to stop. If it
is missing from the trained tokens, the model rambles past the answer at inference.
TRL warns you if the stop token is not trained.

## Truncation and length

`max_length` cuts sequences longer than the limit. Truncation removes tokens from the
end, which for chat data is usually the assistant's answer, the one part you need. Find
the longest example in tokens before training and set `max_length` above it, or drop
outliers in the data script. For triage emails, 1,024 tokens is plenty; long email
threads may need 2,048.

## Packing, briefly

Short examples waste compute because each batch is padded to its longest sequence.
`packing=True` groups several examples into one sequence of `max_length` tokens. It
speeds up training on short data, but read the docs before enabling it together with
loss masking on your setup, and compare a short run with and without it.

### Key takeaways

- The chat template turns messages into tokens; use the model's own template for both
  training and inference.
- Pass `enable_thinking=False` for Qwen3 when you want direct answers.
- Mask the loss to assistant turns and verify it by decoding the trained tokens.
- Make sure the end-of-turn token is trained and `max_length` never cuts answers.
