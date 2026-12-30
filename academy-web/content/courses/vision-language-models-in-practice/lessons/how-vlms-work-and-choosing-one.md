---
title: "How vision-language models work, and how to choose one"
type: concept
estimatedMinutes: 45
objectives:
  - "Describe how a VLM is assembled from a vision encoder, a projector and a language model, and how it is trained"
  - "Estimate the memory a VLM needs from its parameter count and precision"
  - "Choose between open VLM families and a hosted API for a given task, licence and budget"
resources:
  - title: "Image-text-to-text task guide"
    url: "https://huggingface.co/docs/transformers/tasks/image_text_to_text"
    type: documentation
    source: "Hugging Face"
    note: "The current transformers recipe for running VLMs, with Qwen3-VL and SmolVLM examples."
  - title: "Qwen3-VL-2B-Instruct"
    url: "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
    type: documentation
    source: "Qwen on Hugging Face"
    note: "The default open VLM in this course: Apache 2.0, about 4.3 GB of bf16 weights."
  - title: "SmolVLM2-2.2B-Instruct"
    url: "https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    type: documentation
    source: "Hugging Face"
    note: "A small, Apache-licensed VLM with a SigLIP encoder and a SmolLM2 decoder."
  - title: "SmolVLM-256M-Instruct"
    url: "https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct"
    type: documentation
    source: "Hugging Face"
    note: "A 256M-parameter VLM that runs on one image in under 1 GB of GPU memory."
videos:
  - youtubeId: "vAmKB7iPkWw"
    title: "Coding a Multimodal (Vision) Language Model from scratch in PyTorch with full explanation"
    channel: "Umar Jamil"
    note: "Long, but the clearest build of a VLM (PaliGemma) from encoder to decoder. Watch the architecture overview first."
exercises:
  - title: "Size up three models"
    prompt: |
      Using the Hub sizes script in this lesson, list the weight size of Qwen/Qwen3-VL-2B-Instruct,
      HuggingFaceTB/SmolVLM2-2.2B-Instruct and HuggingFaceTB/SmolVLM-256M-Instruct. For each, estimate
      the memory needed in bf16 and in 4-bit, and decide which you would run on (a) an 8 GB laptop
      CPU, (b) a free 16 GB Colab GPU, (c) a phone-class device.
    hint: "Weights in bf16 are about 2 bytes per parameter; 4-bit is about 0.5 bytes plus overhead. Add 1 to 2 GB for activations and image tokens."
    solution: |
      ```python
      from huggingface_hub import HfApi

      api = HfApi()
      for repo in ("Qwen/Qwen3-VL-2B-Instruct", "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
                   "HuggingFaceTB/SmolVLM-256M-Instruct"):
          info = api.model_info(repo, files_metadata=True)
          gb = sum(f.size or 0 for f in info.siblings if f.rfilename.endswith(".safetensors")) / 1e9
          print(f"{repo:<40} {gb:5.2f} GB of weights")
      ```

      Qwen3-VL-2B's weights are about 4.3 GB in bf16, so it needs roughly 6 GB to run and around 2 GB
      in 4-bit. SmolVLM2-2.2B is similar. SmolVLM-256M is well under 1 GB. On an 8 GB laptop CPU, the
      256M model is comfortable and a 2B model in float32 (about 9 GB) will not fit, so use bf16 or a
      quantised build. A 16 GB Colab GPU runs either 2B model easily, with room for several images.
      A phone-class device needs the 256M model or a 4-bit 2B build in a runtime made for phones.
quiz:
  - question: "During the first training stage of a typical VLM, which part is usually trained while the rest stays frozen?"
    options:
      - "The projector, so image features learn to land where the language model can use them"
      - "Only the language model's output layer"
      - "Only the patch embedding of the vision encoder"
    answer: 0
    explanation: "Alignment pretraining on image-caption pairs often trains just the projector. Later stages unfreeze more of the model and train on instructions, documents and question answering."
  - question: "A 2-billion-parameter VLM in bf16 needs roughly how much memory just for its weights?"
    options:
      - "About 4 GB"
      - "About 2 MB"
      - "About 40 GB"
    answer: 0
    explanation: "bf16 uses 2 bytes per parameter: 2 billion x 2 bytes = 4 GB. Activations, the image tokens and the generation cache come on top."
  - question: "When is a hosted multimodal API the better choice than an open VLM?"
    options:
      - "When you need the best accuracy on hard documents and can send the images to a third party"
      - "When the images must never leave your machine"
      - "When you need to fine-tune the model on your own data"
    answer: 0
    explanation: "Hosted frontier models are usually stronger on hard reading and reasoning. Open models win on privacy, cost at volume, offline use and fine-tuning."
---

CLIP gives you one vector per image. That finds photos, but it cannot read a receipt or answer "which
of these shoes has white soles?". For that you need a model that writes text about images: a
vision-language model. This lesson opens one up, explains how it is trained, and gives you a way to
choose between the many on offer, open and hosted.

## The three parts

As the first lesson showed, a typical open VLM joins three pretrained pieces:

1. **Vision encoder.** A ViT, usually trained contrastively (CLIP, SigLIP or a successor). It outputs
   one vector per patch, not just a summary. SmolVLM2-2.2B uses a SigLIP encoder; SmolVLM-256M uses a
   reduced 93M-parameter SigLIP.
2. **Projector.** A small network, often a two-layer MLP, that maps patch vectors into the language
   model's embedding space. Many models first merge neighbouring patches (for example 2 x 2 into one)
   to cut the number of image tokens; Qwen2.5-VL does this, so one token covers 28 x 28 pixels.
3. **Language model.** A decoder-only LLM. The prompt it sees is a sequence such as
   `<system> <user> [image tokens ...] What is the total? <assistant>`, and it generates the answer
   token by token, attending to the image tokens like any other context.

The chat template decides where image tokens go. That is why you build VLM prompts with
`processor.apply_chat_template` instead of writing strings by hand: each model family has its own
special tokens such as image start and end markers.

## How they are trained

Recipes differ, but most follow three stages:

- **Alignment.** Freeze the encoder and the LLM and train the projector on image-caption pairs, so
  image features land where the LLM can use them.
- **Instruction tuning.** Unfreeze more (often the LLM and sometimes the encoder) and train on
  question-answer pairs, conversations, charts, documents, OCR and grounding data.
- **Preference tuning.** Optional extra training to make answers more helpful and to reduce
  hallucination, for example by preferring "the image does not show that" over a confident guess.

Stage two is where document skills come from. A model trained on lots of receipts, invoices and
forms reads them well; one trained mostly on natural photos may describe a receipt beautifully and
still get the total wrong. Model cards usually list document benchmarks such as DocVQA and OCRBench;
for example, the SmolVLM2-2.2B card reports gains on OCRBench over the first SmolVLM.

## Memory arithmetic

Before downloading anything, estimate whether it fits:

- **Weights:** parameters x bytes per parameter. float32 is 4 bytes, bf16 and float16 are 2, 8-bit is 1,
  4-bit is about 0.5.
- **Activations and cache:** image tokens are context. A receipt that becomes 1,000 tokens plus a
  300-token answer needs a key-value cache proportional to that, typically a few hundred MB to a few GB
  for small models.

Qwen3-VL-2B-Instruct ships about 4.3 GB of bf16 weights, so plan for about 6 GB of GPU memory, or about
9 GB of RAM in float32 on a CPU. SmolVLM-256M-Instruct's card says one image runs in under 1 GB of GPU
memory. You can check sizes without downloading the weights:

```python title="hub_sizes.py"
from huggingface_hub import HfApi

api = HfApi()
for repo in ("Qwen/Qwen3-VL-2B-Instruct", "HuggingFaceTB/SmolVLM-256M-Instruct"):
    info = api.model_info(repo, files_metadata=True)
    gb = sum(f.size or 0 for f in info.siblings if f.rfilename.endswith(".safetensors")) / 1e9
    print(f"{repo:<40} {gb:5.2f} GB of weights")
```

## Choosing a model

There is no best VLM, only a best fit for a task, a machine, a licence and a budget. A short guide to
the families used in this course, as of December 2026:

| Model | Size | Licence | Good for |
|---|---|---|---|
| Qwen3-VL Instruct (2B, 4B and larger) | 2B: about 4.3 GB bf16 | Apache 2.0 | documents, OCR, multi-image questions; the course default |
| Qwen2.5-VL Instruct (3B, 7B, larger) | 3B: about 7.5 GB bf16 | check each size's card | widely used, many fine-tunes and tutorials |
| SmolVLM2-2.2B-Instruct | 2.2B | Apache 2.0 | small GPUs, video, quick experiments |
| SmolVLM-256M-Instruct | 256M | Apache 2.0 | CPUs and edge devices; weak on dense text |
| Llama 3.2 11B Vision Instruct | 11B | Llama 3.2 Community License, gated | English image+text tasks on a larger GPU |

Licences matter for a product: Apache 2.0 allows commercial use with attribution, while community
licences carry conditions you must read. Llama 3.2 Vision's card also says English is the only
language supported for image+text use.

The decision rules that hold up in practice:

- **Start with the task, not the leaderboard.** For SnapShelf the hard part is reading prices on
  receipts. Choose two or three candidates and measure them on 20 of your own receipts (module 6 builds
  that test).
- **Prefer the smallest model that passes.** It is cheaper, faster and easier to run in more places.
- **Hosted APIs are the strong baseline.** Frontier hosted models are usually more accurate on hard
  documents and reasoning, need no GPU, and cost per image. They also send images to a third party,
  which may rule them out for private data. Module 5 adds one so you can compare.
- **Fine-tuning is the last step, not the first.** If a 2B model is close but makes systematic errors
  on your layout, a small LoRA fine-tune on a few hundred labelled images often fixes it.

## Pitfalls

- **Old code against new releases.** Model classes and processors changed a lot in 2025 and 2026.
  Use the generic `AutoModelForImageTextToText` and `AutoProcessor` and check the date of any tutorial.
- **Trusting "supports OCR".** Ask for numbers on your own documents before you rely on it.
- **Forgetting the image budget.** A model that fits in memory for one image may not fit for four
  images in one prompt, which is what multimodal RAG sends in module 6.

### Key takeaways

- A VLM is a vision encoder, a projector and an LLM; the projector turns patches into tokens the LLM
  reads beside your words.
- Weights need about 2 bytes per parameter in bf16; image tokens add context memory on top.
- Pick a model by measuring two or three candidates on your own images, smallest first, and keep a
  hosted API as the accuracy baseline.
