# Full results

All numbers are catch success rates with the deterministic policy, on the full
task of each stage, with a 95% Wilson score interval where 1000 episodes were
run. Episode start states are randomised; there is no sensor noise or wind
(see the README's *Limitations*). The raw evaluation outputs (outcome counts,
failed catch clauses, terminal errors, fuel) are the JSON files in
[`evals/`](evals).

The two checkpoints shipped in [`../checkpoints`](../checkpoints) are the rows
marked **shipped**.

## Stage 2: fixed-azimuth catch (arms frozen)

| Method | Success | Episodes |
|---|---|---|
| Hand-coded cascaded controller | 95.2% | 1000 |
| BC warm start + PPO (best checkpoint, 2.5M steps) | 86.7% | 300 |
| **Residual PPO, 50 Hz, scale 0.3 (shipped)** | **95.8%** | 1000 |

## Stage 3: full catch (arms live)

| Method | Success (95% CI) | Episodes |
|---|---|---|
| Hand-coded cascaded controller | 57.9% (54.8-60.9) | 1000 |
| Behaviour cloning only | 62.2% | 1000 |
| BC + PPO (best checkpoint, 0.5M steps) | 63.2% | 1000 |
| Residual PPO, 50 Hz, scale 0.3 | 62.0% | 1000 |
| Residual PPO, 10 Hz, scale 0.3, seed 0 | 69.7% (66.8-72.5) | 1000 |
| Residual PPO, 10 Hz, scale 0.3, seed 1 | 62.3% (59.3-65.3) | 1000 |
| Residual PPO, 10 Hz, scale 0.3, seed 2 | 64.9% (61.9-67.8) | 1000 |
| Residual PPO, 10 Hz, scale 0.3, seed 3 | 63.8% (60.8-66.7) | 1000 |
| Residual PPO, 10 Hz, scale 0.3, 10M steps (best at 3.5M) | 69.2% (66.3-72.0) | 1000 |
| **Residual PPO, 10 Hz, scale 0.5, seed 0 (shipped)** | **72.5% (69.7-75.2)** | 1000 |
| Residual PPO, 10 Hz, scale 0.5, seed 1 | 61.1% (58.0-64.1) | 1000 |
| Residual PPO, 10 Hz, scale 0.7, seed 0 | 67.4% (64.4-70.2) | 1000 |
| PPO from scratch, 10 Hz, no controller or BC (10M steps) | 0% | 100 |

Across four seeds of the 10 Hz, scale 0.3 recipe the mean is
**65.2% ± 3.2%** (pooled 2617/4000 = 65.4%), and every seed beats the
controller. Seed-to-seed spread is larger than the effect of the residual
scale, so treat the 72.5% policy as the best single policy, not the expected
result of one training run.

## Why the decision rate matters

At 50 Hz a stage 3 episode is about 1,400 decisions and the catch is judged
once at the end. Every 50 Hz variant (BC + PPO, lower learning rate,
gamma 0.999, residual) peaked at its first evaluation and then degraded:

- BC + PPO, stage 2: 79% at 4M steps, 32% at the end.
- BC + PPO with a fading BC loss, stage 2: 86.7% at 2.5M, 1% at the end.
- BC + PPO, stage 3: best 62% at 0.5M, later 16-55%.
- Learning rate 2e-5: best 60% at 0.5M, 37% at the end.
- Gamma 0.999: best 61% at 0.5M, 1% at the end.

Holding each residual correction for 5 simulator steps (10 Hz decisions, about
280 per episode) is the first setting where PPO improved steadily on its
starting point: 55% to 70% over 3M decisions, with no collapse. Training for
10M steps does not help further: PPO peaks around 3-3.5M and then degrades.

## Controller fade (stage 3, 1000 episodes each)

How much of the work is the learned policy doing? Starting from the shipped
72.5% policy, the controller's weight `w` was lowered step by step while PPO
kept training (`--controller-fade`). The executed action is
`clip(w * controller + s(w) * policy)` with `s(w) = scale + (1 - scale)(1 - w)`.
"Controller alone" is the same weighted controller with the policy output set
to zero (`evaluate.py --zero-policy --controller-weight w`).

| Controller weight w | Residual PPO (95% CI) | Controller alone (95% CI) | PPO gain | PPO share of control |
|---|---|---|---|---|
| 1.00 | 72.5% (69.7-75.2) | 57.9% (54.8-60.9) | +14.6 | 33% |
| 0.95 | 59.5% (56.4-62.5) | 53.4% (50.3-56.5) | +6.1 | 47% |
| 0.90 | 55.2% (52.1-58.3) | 44.9% (41.8-48.0) | +10.3 | 48% |
| 0.85 | 53.3% (50.2-56.4) | 35.4% (32.5-38.4) | +17.9 | 49% |
| 0.80 | 51.8% (48.7-54.9) | 26.2% (23.6-29.0) | +25.6 | 48% |
| 0.75 | 46.6% (43.5-49.7) | 22.3% (19.8-25.0) | +24.3 | 52% |
| 0.70 | 32.3% (29.5-35.3) | 20.1% (17.7-22.7) | +12.2 | 53% |

The learned policy beats the weakened controller at every weight, and at
w = 0.8 it doubles it (51.8% vs 26.2%), but no faded policy beats the
full-strength controller plus residual. Regenerate the figure with
`python scripts/plot_controller_fade.py results/evals docs/figures`.

![Controller fade](../docs/figures/controller_fade.png)

## Where stage 3 still fails

For the shipped 72.5% policy, 1000 episodes end as 725 catches, 216 misses
(crossed the catch plane outside the tolerances) and 59 fuel-outs. Of the
misses, the radial clause (rocket more than 1 m from the grip point in
radius) is by far the most common failure (193 of 941 plane crossings),
followed by the grip not being closed in time (79) and lateral speed (60).
