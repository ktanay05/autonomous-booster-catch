# CSCE 642 — Deep Reinforcement Learning for Autonomous Rocket Recovery

Joint continuous-control policy that simultaneously commands a descending
rocket booster **and** an actuated, Mechazilla-inspired catcher tower.

| | |
|---|---|
| Course | CSCE 642 — Deep Reinforcement Learning, Texas A&M University |
| Authors | Priyank Dubey, Tanay Kumar |
| Algorithm | PPO (primary), SAC (alternative) — Stable-Baselines3 |
| Environment | Custom Gymnasium env, NumPy 6-DoF rigid-body integrator |

---

## Repository layout

```
Project/
├── Documents/              # Proposal, literature review, references (LaTeX)
└── Codebase/
    ├── rocketcatch/        # The environment package
    │   ├── config.py       # Frozen dataclasses: vehicle, catcher, reward, noise
    │   ├── dynamics.py     # 6-DoF rigid-body integrator (quaternion state)
    │   ├── geometry.py     # Catcher kinematics, reachable set, catch detection
    │   ├── rewards.py      # Potential-based shaping, per-component logging
    │   ├── randomize.py    # Domain randomization + observation/actuation noise
    │   └── env.py          # Gymnasium environment, observation assembly
    ├── scripts/            # train.py, evaluate.py, visualize.py
    ├── configs/            # Curriculum stage definitions (YAML)
    ├── tests/              # Physics + geometry correctness tests
    └── analysis/           # Figures and result tables for the report
```

## Setup

```bash
conda activate csce642          # or: conda env create -f Codebase/environment.yml
pip install -r Codebase/requirements.txt
```

No SWIG / Box2D / MuJoCo required — the dynamics are integrated directly,
because the problem has no contact physics. The catch is evaluated as a
terminal condition at a plane crossing, not as a collision.

---

## The problem

A rocket booster must fly a powered descent and arrive inside the catch
envelope of a **fixed** tower, with both vehicles commanded by a single policy.

**Rocket** — 6-DoF rigid body under gravity, controlled by a throttleable,
gimbaled engine plus roll authority, with a finite propellant budget.

**Catcher** — mounted at a fixed location. It *cannot translate*. Its only
controllable motions are:
- rotation of the arm assembly about the vertical $z$ axis,
- radial extension/retraction of the arms,
- opening/closing the grip gap between the two arms.

All three are rate-limited, and the arms are **fixed in altitude**.

### Why the geometry matters

Because the arms cannot move vertically, the set of achievable catch points is
an **annulus at a single fixed altitude**:

$$\mathcal{C} = \{(r\cos\theta,\; r\sin\theta,\; z_{\text{catch}}) \;:\; r \in [r_{\min}, r_{\max}],\; \theta \in [0, 2\pi)\}$$

Two consequences drive the whole design:

1. **Altitude is the rocket's problem alone.** The catcher offers no vertical
   authority, so the terminal condition in $z$ is a plane-crossing event that
   the rocket must get right by itself.
2. **Azimuth must be committed early.** Arm rotation is slow relative to the
   descent, so the policy must choose the catch azimuth long before arrival
   and then hold the rocket to it.

The second point is the interesting part: the policy must *allocate the closing
error* between two actuated subsystems with asymmetric costs — rocket
maneuvering burns propellant and risks attitude excursions, while arm motion is
cheap but rate-limited. This behavior has no counterpart in the prior
literature (see `Documents/literature_review.tex`).

---

## State and action spaces

### Action (6-D, continuous, all in `[-1, 1]`)

| Index | Action | Mapping |
|---|---|---|
| 0 | Throttle | $[-1,1] \to [T_{\min}, T_{\max}]$, lower-bounded (engine cannot throttle to zero) |
| 1–2 | Gimbal deflection | clipped into a cone $\lVert\delta\rVert \le \delta_{\max}$ |
| 3 | Roll torque | RCS / grid-fin roll authority |
| 4 | Arm rotation rate | rate-limited |
| 5 | Arm extension rate | rate-limited |

A gimbaled engine produces pitch/yaw torque through the *thrust vector*, which
is why attitude and translation are coupled and why the feasible control set is
non-convex — precisely the structure that motivates learning over convex
optimization.

### Observation

Built from **named slices** (`rocket` / `catcher` / `relative`) so the
decoupled two-policy ablation is a config flag rather than a rewrite. Design
choices that matter:

- **Attitude is never fed as Euler angles.** The policy receives the body-frame
  gravity direction plus body rates, avoiding gimbal lock and wrap
  discontinuities.
- **Angles enter as $(\sin\theta, \cos\theta)$ pairs.**
- **Relative azimuth** $\theta_{\text{rel}} = \theta_{\text{rocket}} - \theta_{\text{arm}}$
  is used instead of two absolute angles, which exploits the problem's
  rotational symmetry about the tower axis and removes a nuisance dimension.

---

## Usage

```bash
# Train a curriculum stage
python Codebase/scripts/train.py --config Codebase/configs/stage3_catch.yaml

# Evaluate success rate over randomized episodes, with confidence intervals
python Codebase/scripts/evaluate.py --model <path> --episodes 1000

# Render a 3D trajectory
python Codebase/scripts/visualize.py --model <path>

# Physics and geometry tests
pytest Codebase/tests -q
```

## Curriculum

Training proceeds through staged tasks, with policy transfer between stages:

1. **Hover / descend** — attitude stabilization and soft vertical arrival.
2. **Fixed-azimuth catch** — catcher held still; rocket learns the approach.
3. **Free-azimuth catch** — arms enabled; the coordination problem appears.
4. **Noise** — observation, actuation, and dynamics noise injected; failure
   modes characterized.
5. **Randomized retraining** — domain randomization to recover performance.

Stage 5 versus stage 3 under noise is the project's headline comparison.

## Implementation notes

Two details that are easy to get wrong and expensive to debug later:

- **Catch detection interpolates the plane crossing.** At realistic timesteps
  the vehicle advances a significant distance per step, so a pointwise
  `|z - z_catch| < tol` test straddles the catch plane and discards valid
  catches. The crossing state is interpolated instead.
- **Shaping is potential-based** ($r = \gamma\Phi(s') - \Phi(s)$), which is
  policy-invariant and therefore cannot create a loitering optimum — a failure
  mode that a naively integrated position penalty would introduce. Every reward
  component is logged separately to TensorBoard.

---

## Reinforcement learning design

### Algorithm: PPO

**Proximal Policy Optimization** ([Schulman et al. 2017](https://arxiv.org/abs/1707.06347)),
via Stable-Baselines3, with GAE($\lambda$) advantage estimation.

Chosen because it is the de facto standard for this problem class — the
6-DoF powered-descent literature (Gaudet et al.) uses it, it handles the
6-D continuous action space natively, and it is robust to hyperparameters,
which matters when there is no budget for a large sweep. **SAC** is retained
as the designated alternative: it is roughly an order of magnitude more
sample-efficient, so if simulator throughput rather than gradient steps
becomes the bottleneck, the trade favours it.

Implementation hygiene is treated as mandatory rather than optional, following
the finding that much of PPO's reported advantage comes from ancillary details
rather than the clipped objective itself: observation normalization, advantage
normalization, orthogonal initialization, gradient clipping, learning-rate
annealing, and value-loss clipping.

Results are reported over **multiple seeds with dispersion**, never a single
best run.

### Action space (6-D continuous, all in `[-1, 1]`)

| Index | Action | Mapping |
|---|---|---|
| 0 | Throttle | affine onto $[0.4, 1.0] \times T_{max}$ — the floor is enforced by construction |
| 1–2 | Gimbal | clipped into a **cone** $\lVert\delta\rVert \le 8°$, rate-limited to 30°/s |
| 3 | Roll torque | separate effector (RCS / grid fins); a gimbal on the roll axis produces no roll torque |
| 4 | Arm yaw rate | rate target, reached under an acceleration limit |
| 5 | Arm extension rate | rate target, with hard travel stops |

The gimbal is clipped to a cone rather than per-axis: independent clipping
would permit $\sqrt2$ times the deflection on the diagonal, overstating
control authority by 41%. The throttle floor makes the admissible thrust set
non-convex, which is the structural property that motivates a learned policy
over convex-optimization guidance.

### Reward function

The proposal's structure, with the dense terms delivered as **potential-based
shaping**:

$$R_t = \underbrace{R_{\text{term}}}_{\text{sparse}} + \underbrace{\sum_i w_i\left[\gamma\Phi_i(s') - \Phi_i(s)\right]}_{\text{shaped, policy-invariant}} - \underbrace{\left(c_f \dot m \Delta t + c_a \lVert u_{\text{arm}}\rVert + c_g \lVert\delta\rVert + c_t\right)}_{\text{rate costs}}$$

**Why shaping rather than penalties.** A per-step position penalty integrates
over time, so return depends on how *long* the vehicle spends away from the
target. That creates a perverse optimum: when a catch is risky, hovering near
the tower accumulating small penalties can beat committing to an approach that
might fail. Ng et al.'s result is the structural fix — a shaping term
$\gamma\Phi(s') - \Phi(s)$ leaves the optimal policy unchanged for *any*
$\Phi$, and telescopes over a trajectory to $\gamma^T\Phi(s_T) - \Phi(s_0)$.
It therefore depends only on endpoints, never on the path or its duration, so
it cannot make loitering attractive. This is verified numerically in
`tests/test_rewards.py::TestPolicyInvariance`: a detour and a direct path to
the same endpoint earn identical shaping.

Quantities whose time integral *is* the physical quantity of interest —
propellant flow, arm effort, elapsed time — remain ordinary accumulating
costs. A constant per-step cost `c_time` is what makes loitering strictly
unprofitable, since shaping alone is path-independent.

**The five potentials**, each bounded in $[-1, 0]$ and maximal at the goal:

| Term | Form | Purpose |
|---|---|---|
| Position | $-d/(d + 60)$ | approach to the grip |
| Velocity | proximity-gated speed | slow down *near* the target only |
| **Envelope** | $-v_{\text{excess}}/(v_{\text{excess}} + 10)$ | **burn timing** |
| Attitude | $(\cos\phi_{\text{tilt}} - 1)/2$ | stay upright |
| Alignment | proximity-gated $\lvert\theta_{\text{rel}}\rvert$ | arm/vehicle coordination |

Bounded potentials matter: an unbounded $\Phi$ makes the shaping increment
scale with the initial standoff, so the effective learning rate would depend
on the initial condition.

The **descent envelope** carries the burn-timing signal, which proximity
gating alone cannot provide:

$$v_{\text{limit}}(h) = \min\left(v_{\max},\ \sqrt{2 a_{\text{eff}} h} + v_{\text{td}}\right)$$

This is the hoverslam profile — the fastest descent from which the vehicle can
still stop. It is a speed *limit*, not a setpoint, so only exceeding it is
penalized; a symmetric penalty would punish a cautious descent equally and
push the policy to dive at the ceiling. With $a_{\text{eff}} = 9$ m/s²
(49% of peak deceleration) the profile is flyable with authority in reserve at
every altitude, and its 1.5 m/s floor sits under the 2 m/s terminal tolerance
so flying it exactly yields a valid catch.

**Terminal rewards**, ordered so every gradient is informative:

```
catch +400  >  timeout -20  >  miss -50  >  crash = out_of_bounds -100
```

A near-miss at the right altitude beats hitting the ground, so "reached the
catch plane" registers as progress. `out_of_bounds` is matched to `crash` so
that flying away is not an escape from a bad approach.

**Weight validation.** `RewardConfig.validate()` checks the weights against
known degenerate optima before a run starts: catch bonus below the reachable
accumulated cost, bounds penalty softer than crash, arm cost high enough to
park the arms, zero time cost. It caught a real misconfiguration on first
run — the initial 200 bonus sat below the 258 worst-case cost, making a cheap
failure preferable to an expensive success.

**Per-component logging.** Every reward term is logged separately to
TensorBoard. The degenerate solutions above are each distinguishable only by
their signature *across* components and are invisible in the scalar sum, so
logging only the total would make them undiagnosable.

### Observation

Assembled from named slices (`rocket` / `catcher` / `relative`) so the
decoupled two-policy ablation is a config flag, not a rewrite.

- **Attitude is never Euler angles.** The policy receives the body-frame
  gravity direction (what an accelerometer actually measures) plus body rates.
  Continuous everywhere on SO(3), no gimbal lock, no wrap discontinuity.
- **Angles enter as $(\sin\theta, \cos\theta)$.**
- **Relative azimuth** $\theta_{\text{rel}} = \theta_{\text{rocket}} - \theta_{\text{arm}}$
  replaces two absolute angles, exploiting rotational symmetry about the tower
  axis to remove a nuisance dimension.

### Evaluation

- Catch success rate over large randomized episode sets, with confidence
  intervals
- Terminal error distributions in position, velocity, and attitude
- **Failure mode breakdown by clause** — "missed the annulus" and "arrived too
  fast" are different control failures with different remedies
- Propellant consumed
- Sensitivity of success rate to each noise channel independently
- Stage 5 (randomized retraining) vs. stage 3 (deterministic) evaluated under
  noise — the project's headline robustness comparison

---

## Running training

Measured throughput: **~12,000 steps/s** at `--n-envs 24` on an RTX 4000 Ada,
so 5M steps takes roughly 7 minutes. The whole curriculum runs in well under
an hour.

```bash
conda activate csce642
cd "<repo>/Codebase"
```

### Curriculum sequence

Each stage warm-starts from the previous one via `--init-from`. Run them in
order; policy transfer between stages is what makes the final task learnable.

```bash
# Stage 1 — attitude hold and controlled descent (arms frozen, loose tolerances)
python scripts/train.py --stage stage1_hover --steps 3000000 --n-envs 24

# Stage 2 — precision approach to a stationary catcher
python scripts/train.py --stage stage2_fixed_azimuth --steps 5000000 --n-envs 24 \
    --init-from runs/stage1_hover_s0/final_model.zip

# Stage 3 — the full task: arms live, full dispersion, fuel limited
python scripts/train.py --stage stage3_full_catch --steps 10000000 --n-envs 24 \
    --init-from runs/stage2_fixed_azimuth_s0/final_model.zip
```

### Monitoring

```bash
tensorboard --logdir runs/
```

Watch `outcome/success_rate` first. If it stays flat, the diagnostic is
`clause_fail/*` — it says *which* terminal condition is failing, and the
remedies differ:

| Dominant failure | Meaning | Likely remedy |
|---|---|---|
| `vertical_speed` | arriving too fast | raise `w_envelope`, lower `envelope_decel` |
| `tilt` / `angular_rate` | attitude not settled | raise `w_attitude`; check `cp_offset_fraction` |
| `radial` / `azimuth` | missing the annulus | raise `w_position` / `w_alignment` |
| `grip` | arms not closed in time | widen the grip schedule window |

Also watch `reward/*`: the degenerate solutions are visible only as a
signature across components, never in the scalar return. Parked arms show as
`reward/shaping_alignment` flat at zero; loitering as a large negative
`reward/cost_time` with no progress in `reward/shaping_position`.

### Evaluation

```bash
# Success rate with a Wilson 95% confidence interval, plus failure breakdown
python scripts/evaluate.py --model runs/stage3_full_catch_s0/final_model.zip \
    --episodes 1000 --out analysis/results/stage3.json
```

### Multiple seeds

Reported results need dispersion across seeds, not a single best run:

```bash
for s in 0 1 2; do
  python scripts/train.py --stage stage3_full_catch --steps 10000000 \
      --n-envs 24 --seed $s --init-from runs/stage2_fixed_azimuth_s0/final_model.zip
done
```

### Hyperparameters

Defaults match where the two reference rocket-landing codebases converge
independently (lr 3e-4, GAE λ 0.95, clip 0.2, 4 epochs), with two deliberate
deviations:

- **`--gamma 0.995`** rather than 0.99. At 50 Hz an episode is hundreds of
  steps, and 0.99 gives an effective horizon of ~2 s — shorter than the
  descent itself, so early decisions would carry almost no credit for the
  terminal outcome.
- **`--n-steps 4096`** (98k-sample rollouts at 24 envs). The decisive event is
  terminal, so a rollout must contain whole episodes for the catch reward to
  propagate back through GAE.

`--device cuda` is the default despite SB3 warning that MLP policies belong on
CPU. That warning assumes small batches; measured here it is 12,400 fps on GPU
versus 600 on CPU, because 24 parallel envs produce batches large enough for
the GPU to win decisively.

If the policy collapses to a degenerate action early, raise `--ent-coef`
(default 0.002) to 0.01.
