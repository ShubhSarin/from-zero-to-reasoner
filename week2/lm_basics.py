"""Week 2: a language model is a policy.

At every step the model sees the text so far (the state) and picks the next token (the action).
One whole completion is one trajectory, and its probability is the product of its token
probabilities. GRPO in week 3 is built around one quantity: log pi(completion | prompt).
You write that function here.

    python lm_basics.py            # tokens, sampling, log-probs
    python lm_basics.py --lora     # also shows how few parameters LoRA trains

Free Colab T4: Runtime > Change runtime type > T4 GPU. A CPU works too, just slower.
"""
import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "Think step by step, then give your final answer inside <answer></answer> tags."


def load(model_name=MODEL):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32  # the free T4 has no bf16
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    return tok, model


def chat_text(tok, question, system=SYSTEM):
    """The exact string the model is shown: system + user turn + the start of its own turn."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def sample(model, prompt_ids, temperature=1.0, max_new_tokens=128):
    """Sample one completion. Returns the generate() output with per-step scores.

    Qwen's own defaults quietly use top-k, top-p and a repetition penalty, which change the
    distribution you sample from. We switch them off here, so temperature 1.0 means "sample
    from exactly the policy". Keep that in mind for week 3.
    """
    if temperature > 0:
        kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
    else:
        kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None)  # greedy
    with torch.no_grad():
        return model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
            **kw,
        )


def completion_logprobs(model, prompt_ids, completion_ids):
    """log p(token | everything before it), for every token of the completion.

    prompt_ids, completion_ids: 1-D LongTensors on the model's device.
    Returns a 1-D float tensor with len(completion_ids) entries.

    TODO, in three steps:
      1. Join prompt and completion into one sequence and run the model ONCE (no loop over
         tokens). Add a batch dimension: input_ids of shape (1, T).
      2. The logits at position i predict token i+1. So the completion's tokens are predicted
         by the positions len(prompt)-1 ... T-2. Slice those out.
      3. log_softmax over the vocabulary (do it in float32, fp16 is too coarse), then pick,
         for each position, the log-prob of the token that actually came next (torch.gather).

    Don't wrap this in torch.no_grad(). In week 3 you backpropagate through it. The caller
    here does that when it only wants numbers.
    """
    raise NotImplementedError("Finish the TODO in completion_logprobs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--lora", action="store_true", help="attach a LoRA adapter and count parameters")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    tok, model = load(args.model)
    device = model.device

    # 1. Tokens: the model never sees characters. Look at how numbers and typos get split.
    print("\n== 1. tokens ==")
    for text in ["Hello world", "12345 + 67890", "strawberry", "def f(x): return x * x"]:
        print(f"{text!r:28} -> {tok.tokenize(text)}")

    # 2. Sampling: same prompt, different temperatures.
    question = "What is 17 + 25?"
    prompt = chat_text(tok, question)
    prompt_ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    print("\n== 2. sampling ==")
    print(f"the model is shown:\n{prompt}")
    for temperature in (0.0, 0.7, 1.0, 1.5):
        out = sample(model, prompt_ids, temperature)
        completion = tok.decode(out.sequences[0, prompt_ids.shape[1]:], skip_special_tokens=True)
        print(f"--- temperature {temperature} ---\n{completion.strip()}")

    # 3. Log-probs: your function against the numbers generate() itself reports.
    print("\n== 3. log-probs ==")
    out = sample(model, prompt_ids, temperature=1.0)
    completion_ids = out.sequences[0, prompt_ids.shape[1]:]
    reference = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
    try:
        with torch.no_grad():
            mine = completion_logprobs(model, prompt_ids[0], completion_ids)
    except NotImplementedError as e:
        print(f"{e} to see this part.")
    else:
        print(f"{'token':>14} {'generate()':>11} {'yours':>9}")
        for t, ref, my in list(zip(completion_ids.tolist(), reference.tolist(), mine.tolist()))[:8]:
            print(f"{tok.decode(t)!r:>14} {ref:11.4f} {my:9.4f}")
        diff = (mine.float() - reference.float()).abs().max().item()
        tol = 0.1 if model.dtype == torch.float16 else 1e-3
        print(f"\nlog p(whole completion): {mine.sum().item():.3f}   ({len(completion_ids)} tokens)")
        print(f"biggest difference from generate(): {diff:.5f}  ->", "OK" if diff < tol else "doesn't match yet")

    # 4. LoRA: train a tiny adapter instead of all the weights.
    if args.lora:
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        print("\n== 4. LoRA ==")
        get_peft_model(model, cfg).print_trainable_parameters()


if __name__ == "__main__":
    main()
