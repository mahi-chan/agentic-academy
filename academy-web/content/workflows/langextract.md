---
name: google/langextract
kind: repo
url: 'https://github.com/google/langextract'
area: AI
addedOn: '2026-12-26'
description: A Python library for extracting structured information from unstructured text using LLMs with precise source grounding and interactive visualization.
tags:
  - gemini
  - gemini-ai
  - gemini-api
  - gemini-flash
  - gemini-pro
whyUseful: |
  **40k stars** on GitHub, written mostly in Python, Apache-2.0 license, last updated 2026-12-23.

  Topics: `gemini`, `gemini-ai`, `gemini-api`, `gemini-flash`, `gemini-pro`, `information-extration`, `large-language-models`, `llm`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  > **Note:** Using cloud-hosted models like Gemini requires an API key. See the [API Key Setup](#api-key-setup-for-cloud-models) section for instructions on how to get and configure your key.

  Extract structured information with just a few lines of code.

  **1. Define Your Extraction Task**
  First, create a prompt that clearly describes what you want to extract. Then, provide a high-quality example to guide the model.

  ```python
  import langextract as lx
  import textwrap

  **1. Define the prompt and extraction rules**
  prompt = textwrap.dedent("""\
      Extract characters, emotions, and relationships in order of appearance.
      Use exact text for extractions. Do not paraphrase or overlap entities.
      Provide meaningful attributes for each entity to add context.""")

  **2. Provide a high-quality example to guide the model**
  examples = [
      lx.data.ExampleData(
          text="ROMEO. But soft! What light through yonder window breaks? It is the east, and Juliet is the sun.",
          extractions=[
              lx.data.Extraction(
                  extraction_class="character",
                  extraction_text="ROMEO",
                  attributes={"emotional_state": "wonder"}
              ),
              lx.data.Extraction(
                  extraction_class="emotion",
                  extraction_text="But soft!",
                  attributes={"feeling": "gentle awe"}
              ),
              lx.data.Extraction(
                  extraction_class="relationship",
                  extraction_text="Juliet is the sun",
                  attributes={"type": "metaphor"}
              ),
          ]
      )
  ]
  ```

  Full and current steps are in the [README](https://github.com/google/langextract#readme).
usage: |
  Provide your input text and the prompt materials to the `lx.extract` function.

  ```python
  **The input text to be processed**
  input_text = "Lady Juliet gazed longingly at the stars, her heart aching for Romeo"

  **Run the extraction**
  result = lx.extract(
      text_or_documents=input_text,
      prompt_description=prompt,
      examples=examples,
      model_id="gemini-3.5-flash",
  )
  ```

  For advanced constraints beyond examples, such as enum values on extraction
  attributes, Gemini and OpenAI support `output_schema` with or without
  few-shot examples. See
  [Custom output schemas](https://github.com/google/langextract/blob/main/docs/examples/output_schema.md).

  > **Model Selection**: `gemini-3.5-flash` is the recommended default, offering strong extraction quality for LangExtract's schema-constrained workflows. For high-volume or cost-sensitive workloads, consider the current stable Flash-Lite model, `gemini-3.1-flash-lite`; for highly complex tasks requiring deeper reasoning, evaluate a current Gemini Pro model from the official model documentation. For large-scale or production use, a paid Gemini tier is suggested to increase throughput and avoid rate limits. See the [rate-limit documentation](https://ai.google.dev/gemini-api/docs/rate-limits#usage-tiers) for details.
  >
  > **Model Lifecycle**: Note that Gemini models have a lifecycle with defined retirement dates. Users should consult the [official model version documentation](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions) to stay informed about the latest stable and legacy versions.
---
