---
title: "Your first repo Q&A call"
type: handsOn
estimatedMinutes: 40
objectives:
  - "Make a working Claude API call"
  - "Put file contents into the prompt as context"
  - "See the agent loop in its smallest form"
videos:
  - youtubeId: "LP5OCa20Zpg"
    title: "Tips for building AI agents"
    channel: "Anthropic"
---

Time to make the loop concrete. We'll build the smallest useful version of Repo Copilot: a script that reads one file and answers a question about it. There is exactly one "tool" here (reading the file) and exactly one step, but the shape is the same one every later milestone grows from.

## Setup

Install the SDK with pip install anthropic, then set your key in the environment as ANTHROPIC_API_KEY. The client reads it automatically, so you never hard-code secrets.

## The code

```python title="copilot.py"
import anthropic, sys, pathlib

client = anthropic.Anthropic()
path, question = sys.argv[1], sys.argv[2]
source = pathlib.Path(path).read_text()

msg = client.messages.create(
    model="claude-sonnet-5",  # current Sonnet; swap for your chosen Claude model
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": f"File {path}:\n\n{source}\n\nQuestion: {question}",
    }],
)
print(msg.content[0].text)
```

## Reading it line by line

- We read the file ourselves and paste its text into the prompt. The model never touches the disk — your code is the tool.
- The message is a single user turn that bundles context (the file) and the task (the question). Clear separation helps the model.
- max_tokens caps the reply length; content[0].text is where the answer lives.

## Run it, then make it fail

Try python copilot.py copilot.py "What does this script do?" and read the answer. Now try a file that doesn't exist. It crashes with a raw traceback — that's your first milestone task: catch the missing file and print a friendly message instead. Handling failure cleanly is part of every tool you'll build.

### Key takeaways

- Your code supplies context and runs actions; the model only reasons over text.
- This one-file, one-step script is Repo Copilot, milestone 1 — the seed everything else grows from.
