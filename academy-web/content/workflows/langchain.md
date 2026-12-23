---
name: langchain-ai/langchain
kind: repo
url: 'https://github.com/langchain-ai/langchain'
area: Agentic AI
addedOn: '2026-12-18'
description: The agent engineering platform.
tags:
  - agents
  - ai
  - ai-agents
  - anthropic
  - chatgpt
whyUseful: |
  **151k stars** on GitHub, written mostly in Python, MIT license, last updated 2026-12-23.

  Topics: `agents`, `ai`, `ai-agents`, `anthropic`, `chatgpt`, `deepagents`, `enterprise`, `framework`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  uv add langchain
  ```

  ```python
  from langchain.chat_models import init_chat_model

  model = init_chat_model("openai:gpt-5.5")
  result = model.invoke("Hello, world!")
  ```

  If you're looking for more advanced customization or agent orchestration, check out [LangGraph](https://github.com/langchain-ai/langgraph), our framework for building controllable agent workflows.

  For an equivalent JS/TS library, check out [LangChain.js](https://github.com/langchain-ai/langchainjs).

  > [!TIP]
  > For developing, debugging, and deploying AI agents and LLM applications, see [LangSmith](https://docs.langchain.com/langsmith/home).

  Full and current steps are in the [README](https://github.com/langchain-ai/langchain#readme).
usage: |
  The [README](https://github.com/langchain-ai/langchain#readme) shows how to use it, with examples.
---
