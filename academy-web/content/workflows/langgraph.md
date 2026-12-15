---
name: langchain-ai/langgraph
kind: repo
url: 'https://github.com/langchain-ai/langgraph'
area: Agentic AI
addedOn: '2026-12-15'
description: 'A Python library for building agents as graphs of steps with shared state, loops and branches.'
tags:
  - agents
  - python
  - orchestration
whyUseful: |
  When a single prompt loop is not enough, LangGraph lets you draw the agent as nodes and edges, so
  retries, tool loops and human review steps are explicit code you can test, not hidden prompt logic.
setup: |
  ```bash
  pip install -U langgraph
  ```
usage: |
  A minimal graph with one node. Real agents add an LLM node, a tool node and a conditional edge
  that loops between them (see the official quickstart).

  ```python
  from typing import TypedDict
  from langgraph.graph import StateGraph, START, END

  class State(TypedDict):
      text: str

  def shout(state: State):
      return {"text": state["text"].upper()}

  graph = StateGraph(State)
  graph.add_node("shout", shout)
  graph.add_edge(START, "shout")
  graph.add_edge("shout", END)
  app = graph.compile()
  print(app.invoke({"text": "hello"}))  # {'text': 'HELLO'}
  ```
---
