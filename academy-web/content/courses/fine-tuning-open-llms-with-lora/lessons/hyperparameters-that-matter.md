---
title: "Hyperparameters that matter"
type: concept
estimatedMinutes: 50
objectives:
  - "Rank the hyperparameters by how much they affect a LoRA run"
  - "Diagnose underfitting and overfitting from loss curves"
  - "Run a small, disciplined sweep instead of guessing"
exercises:
  - title: "A three-run learning-rate sweep"
    prompt: |
      Train the 0.6B triage adapter three times with learning rates 5e-5, 2e-4 and 5e-4,
      everything else fixed, one epoch each. Plot eval_loss against steps for all three
      on one chart and measure category accuracy on the validation set. Which would you
      keep, and what did the curves show for the other two?
    hint: "Read trainer.state.log_history after each run; entries with 'eval_loss' are the evaluation points."
    solution: |
      ```python
      import json, matplotlib.pyplot as plt
      for lr in ["5e-05", "0.0002", "0.0005"]:
          hist = json.load(open(f"runs/lr-{lr}/trainer_state.json"))["log_history"]
          pts = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
          plt.plot(*zip(*pts), label=lr)
      plt.legend(); plt.xlabel("step"); plt.ylabel("eval_loss"); plt.savefig("lr_sweep.png")
      ```
      Typically 5e-5 is still falling at the end (underfit), 5e-4 drops fast then
      flattens higher or becomes noisy, and 2e-4 reaches the lowest eval_loss.
      Your exact numbers will differ; trust the curves and the accuracy, not the folklore.
quiz:
  - question: "Training loss keeps falling but validation loss has risen for three evaluations. What is happening?"
    options:
      - "Underfitting; train longer"
      - "Overfitting; stop earlier, add data or lower epochs"
      - "The learning rate is too low"
    answer: 1
    explanation: "Diverging train and validation loss is the classic sign of memorising the training set."
  - question: "Which single change most often rescues a LoRA run whose loss barely moves?"
    options:
      - "Raising the learning rate from the 2e-5 default to around 2e-4"
      - "Doubling lora_dropout"
      - "Changing the random seed"
    answer: 0
    explanation: "The SFTConfig default learning rate suits full fine-tuning. LoRA adapters need roughly ten times more."
---

There are dozens of knobs in `SFTConfig` and `LoraConfig`, but only a handful change
results in a way you would notice. This lesson ranks them, shows you how to read the
curves that tell you which one to turn, and gives you a sweep routine that costs a few
GPU hours instead of a few days.

## The ranking

Roughly in order of impact for LoRA on a narrow task:

1. **Data quality and quantity.** Not a hyperparameter, but the biggest lever by far.
   If a run disappoints, look at the data first.
2. **Learning rate.** For LoRA, try values between `5e-5` and `5e-4`; `2e-4` is a
   good start. Too low and nothing changes; too high and the loss becomes noisy or the
   model's general abilities collapse.
3. **Number of epochs.** For a few hundred to a few thousand examples, 2 to 3 epochs
   is typical. More epochs on small data leads to memorisation.
4. **Target modules.** All linear layers beat attention-only in almost every report,
   including the QLoRA paper.
5. **Rank (`r`) and `lora_alpha`.** Rank 8 to 32 covers most tasks. Higher rank adds
   capacity you rarely need for narrow behaviour. Keep `lora_alpha` at about twice the
   rank, or set `use_rslora=True` in `LoraConfig`, which scales by `alpha / sqrt(r)` and
   makes higher ranks behave more stably.
6. **Effective batch size.** 8 to 32 examples per update. If you change it a lot, the
   learning rate that works may shift too.
7. **Everything else** (dropout, weight decay, scheduler type, warmup length) usually
   moves results by less than run-to-run noise. Leave the defaults until the rest is
   settled.

## Reading the curves

Plot training loss and validation loss against steps. Four patterns cover most runs:

- **Healthy.** Both fall quickly in the first epoch and then flatten, with validation
  slightly above training. Keep it.
- **Underfitting.** Both are still falling steadily at the end, or barely moved at
  all. Raise the learning rate or train longer.
- **Overfitting.** Training loss keeps dropping, validation loss bottoms out and then
  rises. Use the checkpoint at the bottom (`load_best_model_at_end=True` does this),
  reduce epochs, or add more varied data.
- **Unstable.** Loss spikes or becomes NaN. Lower the learning rate, check for broken
  examples (very long, empty answers), and consider `max_grad_norm` below the default
  of 1.0.

One trap: loss is an average over tokens, and it does not measure what you care about.
A run can have a lower validation loss and worse JSON validity, for example because it
got better at predicting reply text and slightly worse at the label. Always confirm a
"winner" with your task metrics from module 4.

## A disciplined sweep

Random guessing wastes compute. A simple routine works well:

1. **Smoke test.** Twenty steps on a slice of data to check the pipeline runs and the
   loss falls.
2. **Learning-rate sweep.** Three runs at about `5e-5`, `2e-4` and `5e-4`, one epoch
   each, everything else default. Keep the best.
3. **Epoch check.** One full run at the best rate for 3 epochs, evaluating often.
   The validation curve tells you where to stop.
4. **Optional rank check.** Rank 8 versus 32 at the chosen settings. If they tie,
   keep the smaller one: the adapter is smaller and less likely to overfit.

Change one thing at a time and give each run a name that encodes its settings, such as
`runs/lr-0.0002-r16-ep3`. The Trainer writes `trainer_state.json` into each output
folder; its `log_history` holds every logged loss, so comparing runs takes a few lines
of plotting code.

## Seeds and noise

Two runs with different seeds can differ by a point or two of accuracy on a 60-item
test set. Before you call a 1-point gain real, rerun the winning and the losing setting
with a second seed. If the ranking flips, the difference was noise. On small test sets,
also look at which items changed, not only the total.

## Track your runs

For anything beyond a handful of runs, use an experiment tracker. `report_to` in
`SFTConfig` accepts integrations such as `"trackio"`, `"wandb"` and `"tensorboard"`.
Pick one and keep every run, including failures; a failed run tells you what not to
try again.

### Key takeaways

- Data first, then learning rate, then epochs; most other knobs barely matter.
- Read train and validation curves together to spot under- and overfitting.
- Sweep one variable at a time, starting with learning rate.
- Confirm winners with task metrics and a second seed, not loss alone.
