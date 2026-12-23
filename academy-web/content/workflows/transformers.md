---
name: huggingface/transformers
kind: repo
url: 'https://github.com/huggingface/transformers'
area: AI
addedOn: '2026-12-17'
description: "\U0001F917 Transformers: the model-definition framework for state-of-the-art machine learning models in text, vision, audio, and multimodal models, for both inference and training."
tags:
  - audio
  - deep-learning
  - deepseek
  - gemma
  - glm
whyUseful: |
  **170k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-23.

  Topics: `audio`, `deep-learning`, `deepseek`, `gemma`, `glm`, `hacktoberfest`, `llm`, `machine-learning`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  Copy the prompt below into your coding agent. It has the agent check your installed version, read the docs for that version, and use the current Transformers v5 APIs.

  ```text
  I'm building with Hugging Face Transformers. Before you write any Transformers code:

  1. Check the installed version with `python -c "import transformers; print(transformers.__version__)"`. If Transformers isn't installed, install it with `pip install "transformers[torch]"`.
  2. Read the docs index for that version at https://huggingface.co/docs/transformers/v/llms.txt, for example v5.22.2. For a .dev version, use https://huggingface.co/docs/transformers/main/llms.txt. Add .md to any docs page URL to read it as Markdown. Look up each class and argument there instead of relying on memory.
  3. If the version is 5.0 or later, read https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md. Don't use APIs from older versions.
  4. Read the model card of each model you use on the Hugging Face Hub. Many models need specific arguments, like a chat template option or a minimum Transformers version.
  ```

  Full and current steps are in the [README](https://github.com/huggingface/transformers#readme).
usage: |
  Load a pretrained model and run it on text, images, audio, video, or any combination of modalities.

  - [Pipeline](https://huggingface.co/docs/transformers/pipeline_tutorial): Preprocess the input, run the model, and postprocess the output for a task with one class.
  - [Text generation](https://huggingface.co/docs/transformers/llm_tutorial): Generate text with LLMs and VLMs, and control the decoding strategy and streaming.
  - [Chat with models](https://huggingface.co/docs/transformers/conversations): Start a chat in your terminal with `transformers chat`, or pass a chat history to a pipeline.
---
