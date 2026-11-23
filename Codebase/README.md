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
