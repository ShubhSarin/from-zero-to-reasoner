# Week 2: Language models as policies

Goal: see an LLM the way RL sees it (a policy that picks one token at a time), then find out what Qwen2.5-0.5B-Instruct can already do on three candidate tasks, and pick the one you'll train for the rest of the project.
About 8-10 hours. Due **Sunday 27 Dec, end of day**. Tag: `week2`.

## Read

You may go through these in order:

1. [Hugging Face LLM Course](https://huggingface.co/learn/llm-course), chapters 1 and 2 (~2 h): how transformer models work, tokenizers, and calling a model from the Transformers library
2. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (~45 min): if attention still feels fuzzy
3. [How to generate text](https://huggingface.co/blog/how-to-generate) (~45 min): greedy, sampling, temperature, top-k and top-p
4. [Karpathy, Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE): skim the start to see why models trip over numbers and spelling
5. [PEFT, the LoRA guide](https://huggingface.co/docs/peft/main/conceptual_guides/lora) (~20 min): the adapter you'll train from week 4
6. Want more? [Karpathy, Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)

By the end you may be able to explain what a token is and why numbers get split into digits, what temperature does to the next-token distribution, why the probability of a whole completion is a product of token probabilities, and why LoRA trains so few weights.

## Set up

On your fork press **Sync fork**, then `git pull` (or clone again):

```
git clone https://github.com/<your-username>/from-zero-to-reasoner
cd from-zero-to-reasoner/week2
pip install torch transformers peft accelerate
```

In Colab, put `!` before `git` and `pip`, and use `%cd` instead of `cd`. Switch on a GPU with Runtime > Change runtime type > T4 GPU. Kaggle works too (Accelerator: GPU T4, internet on). The first run downloads Qwen, about 1 GB.

## Run

```
python lm_basics.py                                          # tokens, sampling, log-probs
python lm_basics.py --lora                                   # plus a LoRA parameter count
python scorecard.py --task example_task.py --level 1 --n 50 --k 4
```

`lm_basics.py` shows how Qwen splits text into tokens, samples one prompt at four temperatures, and, once you finish the TODO, prints your log-probs next to the ones `generate()` reports.

`scorecard.py` samples `k` completions for each of `n` problems, scores them with your `reward()`, and prints the accuracy, the average length, and how the groups of `k` samples split into all wrong, all right and mixed. Mixed matters most: if every sample in a group gets the same reward, GRPO has nothing to learn from (you'll see why in week 3). A GPU is much faster than a CPU here, so on a CPU you may try `--n 10 --k 2` first.

## Your tasks

1. Finish `completion_logprobs` in `lm_basics.py`. The script checks your numbers against `generate()` and tells you when they match.
2. Poke around. Change the strings in section 1 (a long number, a typo, some code), try other temperatures, and run `--lora` to see how little of the model it trains.
3. Write three candidate tasks. Copy `example_task.py` to `task_<name>.py` three times and fill in `generate(level, n, seed=0)` and `reward(problem, completion)`. Pick from the ideas in the [main README](../README.md#picking-a-task) or bring your own. Give each a difficulty knob.
4. Run `scorecard.py` on each task, level 1 and a harder level if you can, with at least `--n 50 --k 4`. Then read at least 10 completions per task. How does the model fail: wrong answer, no `<answer>` tags, rambling, cut off by the length limit?
5. Pick one. Roughly, the base model should solve 5-60% at level 1, and a good share of groups should be mixed. If a score is low only because the model skips the `<answer>` tags, that's a format problem and not a hard task, so look at the samples before deciding.
6. Write `RESULTS.md` (below), and drop your pick in the group so no two of you end up with the same setup.

## Submit

You may push these to your fork and add the tag `week2`:

- `week2/lm_basics.py`: with the TODO done
- `week2/task_*.py`: your three candidates
- `week2/RESULTS.md`: a table with one row per task (level, base accuracy, share of mixed groups, average length), the task you picked, and a short paragraph of your own on why, including what the failures looked like
- the `scorecard_*.json` files, if you like

How to tag is in the [main README](../README.md#submitting).

## Think about

- Qwen's default settings quietly add top-k, top-p and a repetition penalty. If you sample with those but compute log-probs from the plain model, what goes wrong? Why does GRPO want to sample from the policy itself?
- The log-prob of a completion is a sum over its tokens. What does that do when you compare a short completion with a long one?
- If all 4 samples for a problem get reward 0, the group average is 0 and every advantage is 0. What does the update look like? And if all 4 get 1?
- What share of Qwen's weights does your `--lora` run train, and why can a small share still be enough?
