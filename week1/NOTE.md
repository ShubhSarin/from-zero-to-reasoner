# Week 1 Note: REINFORCE with and without a Learned Baseline

## Setup

I ran REINFORCE on `CartPole-v1` for 500 episodes (`gamma = 0.99`, `lr = 1e-2`) across 3 seeds (`0`, `1`, `2`) in two modes using `reinforce_cartpole.py --compare` (see `baseline_vs_vanilla.png`):

- **Vanilla:** normalizes discounted returns per episode: `advantages = (returns - returns.mean()) / (returns.std() + 1e-8)`.
- **Baseline:** trains a small value network `V(s)` (`4 -> 64 -> 1`, `Tanh`, separate Adam optimizer) with MSE loss against empirical returns, and uses `advantages = returns - V(s).detach()`.

## Did the baseline help?

| Mode | Seed | Mean (all 500) | Final 50-ep mean | First 50-ep mean >= 475 | First 50-ep mean == 500 |
| --- | --- | --- | --- | --- | --- |
| Vanilla | 0 | 334.4 | 500.0 | 314 | 322 |
| Vanilla | 1 | 295.0 | 500.0 | 255 | 260 |
| Vanilla | 2 | 364.5 | 442.2 | 267 | 385 |
| Baseline `V(s)` | 0 | 316.2 | 500.0 | 291 | 299 |
| Baseline `V(s)` | 1 | 361.1 | 500.0 | 169 | 470 |
| Baseline `V(s)` | 2 | 392.9 | 263.6 | 175 | 187 |

Across the 3 seeds:
- **Vanilla:** `mean_all = 331.3 ± 28.5`, `final50 = 480.7 ± 27.3`, average cross-seed std `= 72.4`
- **Baseline:** `mean_all = 356.8 ± 31.4`, `final50 = 421.2 ± 111.4`, average cross-seed std `= 94.4`

- **Speed:** Yes, slightly. The learned baseline reached a rolling 50-episode mean of `475+` ~67 episodes earlier on average (episodes `169, 175, 291` vs. `255, 267, 314`) and had a higher overall 500-episode mean (`356.8` vs. `331.3`).
- **Seed agreement / stability:** No. Vanilla was actually more consistent (`72.4` vs. `94.4` average cross-seed std; `final50` std `27.3` vs. `111.4`), mostly because baseline seed `2` solved the task very early (episode `187`) and then collapsed from `500` down to around `100` in the last ~30 episodes.

## Why a baseline should help mathematically

In CartPole, every step yields `+1`, so every raw return `G_t` is positive. Without a baseline, REINFORCE pushes *both* good and bad actions up (good ones just more than bad ones), which adds a lot of noise. Subtracting a state-dependent baseline `b(s)` centers the signal around what is typical for state `s`: better-than-usual actions get positive advantage and are pushed up, while worse-than-usual actions get negative advantage and are pushed down.

As long as `b(s)` depends only on the state `s` (and not on the action `a` or policy parameters `θ`), it introduces **zero bias** in expectation:

$$\mathbb{E}_{a \sim \pi_\theta}\!\big[\nabla_\theta \log \pi_\theta(a \mid s)\, b(s)\big] = b(s)\sum_a \pi_\theta(a \mid s)\,\nabla_\theta \log \pi_\theta(a \mid s) = b(s)\,\nabla_\theta\!\sum_a \pi_\theta(a \mid s) = b(s)\,\nabla_\theta(1) = 0$$

So `b(s)` reduces gradient variance without changing the expected update direction. In code, calling `values.detach()` enforces that `V(s)` acts like a constant during the policy update so `policy_loss.backward()` cannot push gradients into `V(s)`.

## Why the learned baseline was noisier here

1. **The "vanilla" starter already uses a baseline and rescales it.** Dividing by `returns.std()` keeps step sizes bounded across episodes. My `--baseline` branch used unnormalized `returns - values.detach()`, so large raw advantage spikes at `lr = 1e-2` can knock a solved policy off a cliff.
2. **`V(s)` chases a moving target.** Fitting `V(s)` online on a single episode at a time means its predictions lag behind whenever the policy improves rapidly from length `20` to `500`.
3. **Preview of GRPO (Week 3):** Instead of training a separate value network `V(s)` to estimate `b(s)`, GRPO estimates the baseline directly from the average reward of a group of sampled completions for the same prompt.
