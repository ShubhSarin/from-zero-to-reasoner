"""Base-model scorecard: how often does the model solve your task before any training?

    python scorecard.py --task example_task.py --level 1 --n 50 --k 4

Samples k completions for each of n problems at temperature 1 (the same way GRPO will),
scores them with your reward(), prints a summary and saves scorecard_<task>_L<level>.json.
"""
import argparse
import importlib.util
import json
import pathlib

import torch

from lm_basics import MODEL, SYSTEM, load


def load_task(path):
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="a .py file with generate() and reward()")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--n", type=int, default=50, help="number of problems")
    ap.add_argument("--k", type=int, default=4, help="samples per problem")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8, help="problems per generate() call")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    task = load_task(args.task)
    problems = task.generate(args.level, args.n)
    tok, model = load(args.model)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    rows = []
    for i in range(0, len(problems), args.batch):
        chunk = problems[i:i + args.batch]
        texts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p["question"]}],
            tokenize=False, add_generation_prompt=True) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                repetition_penalty=1.0, max_new_tokens=args.max_new_tokens,
                num_return_sequences=args.k, pad_token_id=tok.pad_token_id)
        gen = out[:, enc.input_ids.shape[1]:]  # row j belongs to chunk[j // k]
        for j, g in enumerate(gen):
            problem = chunk[j // args.k]
            completion = tok.decode(g, skip_special_tokens=True)
            ids = g.tolist()
            rows.append({
                "problem": i + j // args.k,
                "question": problem["question"],
                "answer": problem.get("answer"),
                "completion": completion,
                "reward": float(task.reward(problem, completion)),
                "tokens": sum(t != tok.pad_token_id for t in ids),
                "truncated": not any(t in eos for t in ids),
            })
        print(f"  {min(i + args.batch, len(problems))}/{len(problems)} problems done", flush=True)

    # one group = the k samples of one problem
    solved = [r["reward"] >= 0.999 for r in rows]
    groups = [solved[p * args.k:(p + 1) * args.k] for p in range(len(problems))]
    all_wrong = sum(not any(g) for g in groups) / len(groups)
    all_right = sum(all(g) for g in groups) / len(groups)
    summary = {
        "task": args.task, "level": args.level, "n": args.n, "k": args.k,
        "temperature": args.temperature, "max_new_tokens": args.max_new_tokens, "model": args.model,
        "accuracy": sum(solved) / len(solved),
        "mean_reward": sum(r["reward"] for r in rows) / len(rows),
        "groups_all_wrong": all_wrong,
        "groups_all_right": all_right,
        "groups_mixed": 1 - all_wrong - all_right,
        "mean_tokens": sum(r["tokens"] for r in rows) / len(rows),
        "truncated": sum(r["truncated"] for r in rows) / len(rows),
    }

    print(f"\n== {args.task}, level {args.level}: {args.n} problems x {args.k} samples ==")
    print(f"accuracy (reward 1.0)     {summary['accuracy']:.1%}")
    print(f"mean reward               {summary['mean_reward']:.3f}")
    print(f"groups all wrong          {all_wrong:.1%}")
    print(f"groups all right          {all_right:.1%}")
    print(f"groups with a mix         {summary['groups_mixed']:.1%}   <- GRPO can only learn from these")
    print(f"mean completion length    {summary['mean_tokens']:.0f} tokens")
    print(f"cut off at the max length {summary['truncated']:.1%}")

    print("\nthree samples, read them:")
    for r in rows[::args.k][:3]:
        print(f"--- {r['question']}  (answer: {r['answer']}, reward {r['reward']})")
        print(r["completion"].strip()[:500])

    path = f"scorecard_{pathlib.Path(args.task).stem}_L{args.level}.json"
    with open(path, "w") as f:
        json.dump({**summary, "samples": rows[:40]}, f, indent=1, default=str)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
