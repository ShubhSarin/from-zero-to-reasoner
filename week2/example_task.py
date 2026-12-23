"""Example task: add two numbers. Copy this file and turn it into your own candidates.

Every task is two functions:
    generate(level, n, seed=0) -> list of {"question": str, "answer": ...}
    reward(problem, completion) -> float in [0, 1]

Keep generate() deterministic for a given (level, n, seed), so scorecards are comparable.
"""
import random
import re


def generate(level, n, seed=0):
    rng = random.Random(f"add-{level}-{seed}")
    digits = level + 1  # level 1 = 2-digit numbers, level 2 = 3-digit, ...
    lo, hi = 10 ** (digits - 1), 10 ** digits - 1
    problems = []
    for _ in range(n):
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        problems.append({"question": f"What is {a} + {b}?", "answer": a + b})
    return problems


def extract_answer(completion):
    """The text inside the last <answer>...</answer>, or None."""
    found = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
    return found[-1].strip() if found else None


def reward(problem, completion):
    answer = extract_answer(completion)
    if answer is None:
        return 0.0
    try:
        return 1.0 if int(answer.replace(",", "")) == problem["answer"] else 0.0
    except ValueError:
        return 0.0
