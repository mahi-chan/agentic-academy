---
title: "How a language model predicts text"
type: concept
estimatedMinutes: 40
objectives:
  - "Describe a language model as a function that turns a context into a probability for every possible next token"
  - "Explain how repeated next-token prediction produces long text"
  - "Read cross-entropy loss as a number of nats and compare it with a uniform guess"
resources:
  - title: "Attention Is All You Need"
    url: "https://arxiv.org/abs/1706.03762"
    type: paper
    source: "Vaswani et al., 2017"
    note: "The paper that introduced the transformer. Read the abstract and figure 1 now, the rest after module 4."
  - title: "Language Models are Unsupervised Multitask Learners (GPT-2)"
    url: "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"
    type: paper
    source: "Radford et al., OpenAI, 2019"
    note: "The GPT-2 paper. The model you build is the same shape, about 150 times smaller."
videos:
  - youtubeId: "wjZofJX0v4M"
    title: "Transformers, the tech behind LLMs | Deep Learning Chapter 5"
    channel: "3Blue1Brown"
quiz:
  - question: "What does a GPT-style model output for each position in its input?"
    options:
      - "The single most likely next word"
      - "A score (logit) for every token in the vocabulary, which softmax turns into a probability distribution over the next token"
      - "A summary of the whole input"
    answer: 1
    explanation: "The model outputs one logit per vocabulary entry. Softmax turns those into probabilities, and generation samples from them."
  - question: "A model has a vocabulary of 65 characters and guesses uniformly. What is its cross-entropy loss?"
    options:
      - "0"
      - "ln(65), about 4.17"
      - "65"
    answer: 1
    explanation: "Each correct character gets probability 1/65, and the loss is the negative log of that probability: ln(65) ≈ 4.17 nats."
exercises:
  - title: "Loss as surprise"
    prompt: |
      A model gives the correct next character probability 0.5 at one position and 0.05 at
      another. Work out the loss at each position, then the average. What single probability
      would give the same average loss?
    hint: "Loss is −ln(p). The average of the two losses is the exponent you need."
    solution: |
      −ln(0.5) = 0.693 and −ln(0.05) = 2.996, so the average loss is 1.845. A model that gave
      the right answer the same probability everywhere would need p = e^(−1.845) ≈ 0.158 to
      match. This is why a loss of 1.5 on characters means the model gives the right next
      character about e^(−1.5) ≈ 22% probability on average, far better than 1/65 ≈ 1.5%.
---

ChatGPT, Claude and every other large language model start from one simple job: given
some text, predict what comes next. In this course you build that machine yourself, in
about 300 lines of PyTorch, and train it on your own computer. By the end it writes
passable fake Shakespeare, and, more importantly, you understand every line of a
transformer, so the papers and libraries you meet later stop being magic.

## The one job: predict the next token

Text is first cut into **tokens**. A token can be a word, part of a word or a single
character. In this course you start with characters, because there are only 65 of them
in our data and you can see every one. Each token gets an integer id.

A language model is a function. It takes a sequence of token ids, the **context**, and
returns a score for every token in the vocabulary. These scores are called **logits**.
A softmax turns them into probabilities that add up to one:

- Context: `"To be or not to b"`
- Output: probability 0.91 for `e`, 0.03 for `u`, 0.01 for `a`, and small numbers for the
  other 62 characters.

Nothing more is happening inside, however large the model. A GPT with 175 billion
parameters still produces one probability distribution over the next token.

## From one prediction to a whole page

To write text, the model **generates**, one token at a time:

1. Feed in the context and get the distribution for the next token.
2. Sample one token from that distribution.
3. Append it to the context and go back to step 1.

Because step 2 samples rather than always taking the top choice, the same prompt gives
different text each time. In module 6 you control this with temperature and top-k.

A GPT does one more clever thing during training. For an input of 128 tokens it makes 128
predictions at once: after token 1, after tokens 1 and 2, and so on. Each position is a
training example. This is why the model needs **causal masking**: position 10 must not be
allowed to peek at token 11, the answer it is trying to predict. You build that mask by
hand in module 3.

## How we measure a guess: cross-entropy

Training needs a single number that says how wrong the model is. For each position we
look at the probability the model gave to the token that really came next, `p`, and take
`−ln(p)`. This is the **cross-entropy loss**, averaged over all positions in a batch.

- If the model is certain and right, `p = 1` and the loss is 0.
- If it gives the right answer probability 0.5, the loss is 0.69.
- If it gives it 0.01, the loss is 4.6.

The loss is a measure of surprise. A useful reference point is the uniform guess: with 65
characters, a model that knows nothing gives each one probability 1/65, so its loss is
`ln(65) ≈ 4.17`. Every model you build in this course is judged against that number and
against the models before it:

| Model | Val loss you will reach |
| --- | --- |
| Uniform guess | 4.17 |
| Bigram (module 2) | about 2.48 |
| Small GPT (module 5) | about 1.68 |

## What makes a transformer special

Older models read text one token at a time and squeezed everything they had seen into a
fixed-size memory. A transformer lets every position look directly at every earlier
position and decide which ones matter. That operation is **self-attention**. Stacking
attention with small feed-forward networks, residual connections and layer normalisation
gives the **transformer block**, and stacking blocks gives a GPT. The name stands for
Generative Pre-trained Transformer: it generates text, it is trained first on a large
pile of raw text, and its core is the transformer.

The video for this lesson walks through the whole picture with excellent animations:
embeddings, attention, the feed-forward layers and the final softmax. Watch it once now
without worrying about details. You will rebuild each part in code over the next five
modules, and it is worth watching again after module 4.

## The plan for the course

You build one project, **MiniBard**, a small character-level GPT trained on about one
million characters of Shakespeare:

1. Turn text into tokens and batches.
2. Train the simplest possible model, a bigram table, with a real PyTorch training loop.
3. Write causal self-attention from scratch and test that it never looks ahead.
4. Assemble transformer blocks into a GPT.
5. Train it properly with AdamW, a learning-rate schedule and checkpoints.
6. Sample from it, and compare characters with a byte-pair-encoding tokenizer.

Everything runs on a laptop CPU. A GPU or an Apple-silicon Mac makes training faster, and
the code uses one automatically if it finds it.
