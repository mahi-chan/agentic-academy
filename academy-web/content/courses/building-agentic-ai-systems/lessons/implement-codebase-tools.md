---
title: "Implement filesystem and test tools"
type: handsOn
estimatedMinutes: 45
objectives:
  - "Implement read, list, search and test tools"
  - "Return tool results into the loop as observations"
  - "Handle tool errors safely"
---

Now we make the tools real. These four give Repo Copilot everything it needs to observe and act on an actual repository: read a file, list a directory, search the code, and run the tests.

```python title="tools.py"
import pathlib, subprocess

def read_file(path):
    return pathlib.Path(path).read_text()

def list_dir(path="."):
    return [str(p) for p in pathlib.Path(path).iterdir()]

def search(query):
    return subprocess.run(["rg", "-n", query], capture_output=True, text=True).stdout

def run_tests():
    r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
    return r.stdout + r.stderr
```

## The read-act-observe cycle

Wire these into the loop from module 2: the model chooses a tool, your dispatcher runs the matching function, and you send the return value back as the next message. The model reads that observation and decides what to do next. Read, act, observe — repeat. That cycle is the beating heart of every agent.

## Make failures observations, not crashes

Wrap each tool so an exception becomes a returned string like "error: no such file" instead of killing the process. The model can recover from an observation; it cannot recover from a traceback it never sees. Also cap output — truncate very long search results — so a single tool call doesn't blow the context window.

## Milestone 3

Point the agent at a small real repository and ask it a question that requires looking around — "where is the database connection configured?" It should list a directory, search, read a file, and answer. When it can do that unaided, milestone 3 is done.

### Key takeaways

- Four tools — read, list, search, test — cover most codebase tasks.
- Feed every tool result back as an observation; that closes the loop.
- Turn errors into messages and truncate large output.
