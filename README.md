# Autonomous Rocket Booster Catch with Deep RL

[![tests](https://github.com/ktanay05/autonomous-booster-catch/actions/workflows/tests.yml/badge.svg)](https://github.com/ktanay05/autonomous-booster-catch/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A MuJoCo + Gymnasium environment where **one policy flies a descending
rocket booster and steers the catch arms of a fixed tower** at the same time,
plus the training code, a hand-coded baseline controller and trained
checkpoints that reproduce the results below.

**Authors:** Tanay Kumar, Priyank Dubey

**Video:** [project overview on YouTube (about 6 min)](https://youtu.be/D9tDWOWoL_4)

<p align="center">
  <img src="docs/media/stage3_catch.gif" width="760" alt="A booster descends and is caught by the tower arms (shipped stage 3 policy, 2x speed)">
</p>

<p align="center"><i>The shipped stage 3 policy catching the booster (2x speed). Left: chase camera. Right: catcher close-up and overhead view.</i></p>

## Highlights

- **A hard, coupled control task.** A 45 t booster with a gimbaled engine
  (throttle floor 40%), a finite propellant budget and a rate-limited catcher
  that can only rotate its arms and extend them radially. A catch requires
  seven conditions to hold at once at the catch plane.
- **Residual PPO beats the classical controller.** On the full task the
  learned policy catches the booster in **72.5%** of 1000 randomised episodes,
  against **57.9%** for the hand-tuned cascaded controller it builds on.
- **The decision rate is what made RL work.** At 50 Hz every PPO variant we
  tried degraded its starting policy. Holding each learned correction for
  0.1 s (10 Hz decisions) made PPO improve steadily for the first time. PPO
  from scratch, without the controller, reaches 0%.
- **Reproducible.** Trained checkpoints are in the repo, so the headline
  numbers can be checked with one command and no training. The exact training
  commands are below.

## Results

Success rate = catches / episodes with the deterministic policy, 95% Wilson
score interval in brackets.

| Stage | Method | Success | Episodes |
|---|---|---|---|
| 2: fixed-azimuth catch (arms frozen) | Hand-coded controller | 95.2% | 1000 |
| | BC warm start + PPO | 86.7% | 300 |
| | **Residual PPO** (`checkpoints/stage2_residual`) | **95.8%** | 1000 |
| 3: full catch (arms live) | Hand-coded controller | 57.9% (54.8-60.9) | 1000 |
| | BC warm start + PPO | 63.2% | 1000 |
| | Residual PPO at 10 Hz, 4 seeds | 65.2% ± 3.2 (mean ± std) | 4 × 1000 |
| | **Residual PPO at 10 Hz, best policy** (`checkpoints/stage3_residual`) | **72.5% (69.7-75.2)** | 1000 |
| | PPO from scratch at 10 Hz (ablation) | 0% | 100 |

Every one of the four 10 Hz seeds beats the controller. The full table, the
failed experiments, and a "controller fade" study of how much of the control
the learned policy does are in [`results/RESULTS.md`](results/RESULTS.md).

<p align="center">
  <img src="docs/figures/learning_curves.png" width="760" alt="Stage 3 learning curves at 50 Hz and 10 Hz">
</p>

<p align="center"><i>Stage 3 evaluation success during training. (a) At 50 Hz, PPO never improves on its starting point. (b) At 10 Hz, residual PPO climbs above the controller (dashed).</i></p>

## Contents

- [Installation](#installation)
- [Quick start: reproduce the results without training](#quick-start-reproduce-the-results-without-training)
- [Using the environment in your own code](#using-the-environment-in-your-own-code)
- [Training](#training)
- [Visualisation](#visualisation)
- [The task](#the-task)
- [Method](#method)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Limitations and future work](#limitations-and-future-work)

## Installation

Requires Python 3.10 or newer. Tested on Linux.

```bash
git clone https://github.com/ktanay05/autonomous-booster-catch.git
cd autonomous-booster-catch

# Option A: conda
conda env create -f environment.yml
conda activate rocketcatch

# Option B: venv
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

MuJoCo comes as a pip wheel, so there is nothing else to install. For GPU
training, install the CUDA build of PyTorch first by following
[pytorch.org](https://pytorch.org/get-started/locally/), then run the
commands above. A CPU-only machine is enough for evaluation, the tests and
rendering.

Check the install:

```bash
pytest -q        # 217 tests, about 10 s
```

## Quick start: reproduce the results without training

The two best policies are in [`checkpoints/`](checkpoints). Each folder holds
the PPO weights (`model.zip`), the observation normalisation statistics
(`vecnormalize.pkl`) and the exact training arguments (`args.json`).
`evaluate.py` reads `args.json` to rebuild the same controller wrapper and
decision rate the policy was trained with.

```bash
# Stage 3, best policy: expect 725/1000 = 72.5%, 95% CI [69.7%, 75.2%]
python scripts/evaluate.py --model checkpoints/stage3_residual/model.zip --episodes 1000

# Stage 3, hand-coded controller alone: expect 579/1000 = 57.9%
python scripts/run_controller.py --stage stage3_full_catch --episodes 1000

# Stage 2: expect 958/1000 = 95.8% for the policy and 952/1000 = 95.2% for the controller
python scripts/evaluate.py --model checkpoints/stage2_residual/model.zip --episodes 1000
python scripts/run_controller.py --stage stage2_fixed_azimuth --episodes 1000
```

All four numbers were re-checked on a fresh install from this repository and
match exactly. `evaluate.py --zero-policy` also runs the controller alone, but
on the evaluation script's own episode set, so it gives a slightly different
number (596/1000 = 59.6% on stage 3, within the confidence interval).

Episode start states are drawn from a fixed seed (`--seed`, default 12345),
so the same software versions give the same numbers. A different MuJoCo,
NumPy or PyTorch version can shift individual episodes and move the rate by
about a point. Evaluation runs on the CPU, one episode at a time: 1000
episodes take roughly 10 minutes (controller alone) to an hour (stage 3
policy) on one core. Use `--episodes 200` for a quick check, or run several
evaluations in parallel.

Besides the success rate, `evaluate.py` prints the outcome breakdown (catch,
miss, crash, fuel exhausted, ...), which catch clauses failed, terminal
errors at the catch plane against the tolerances, fuel used and, for residual
policies, how much of the control effort comes from the learned policy.
`--out results.json` saves all of it.

`run_controller.py` works on any stage (`stage0_descend` to `stage3_full_catch`).

## Using the environment in your own code

`RocketCatchEnv` is a standard Gymnasium environment with a 36-dim
observation and a 6-dim action in [-1, 1].

```python
from rocketcatch.env import RocketCatchEnv
from rocketcatch.controller import controller_action, make_residual, make_action_repeat

env = RocketCatchEnv("stage3_full_catch", heading_obs=True)
obs, info = env.reset(seed=0)
done = False
while not done:
    action = env.action_space.sample()          # your policy here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["terminal_kind"])                     # "catch", "miss", "crash", ...

# The hand-coded controller reads the simulator state directly:
action = controller_action(env.unwrapped)

# Residual RL: the controller flies, the agent's action is a bounded correction
# (executed action = clip(controller + 0.5 * agent_action)), held for 5 steps.
env = make_action_repeat(make_residual(RocketCatchEnv("stage3_full_catch", heading_obs=True), 0.5),
                         k=5, gamma_env=0.995)
```

Stages: `stage0_descend`, `stage1_hover`, `stage2_fixed_azimuth`,
`stage3_full_catch` (see [The task](#the-task)). All physical constants,
start-state ranges and catch tolerances are frozen dataclasses in
[`rocketcatch/config.py`](rocketcatch/config.py), each documented with its
reasoning.

## Training

Runs are written to `runs/<run-name>/`: TensorBoard logs, periodic
checkpoints, `args.json`, the final model, and with `--eval-every` the best
policy so far in `runs/<run-name>/best/`. `scripts/evaluate.py --model
runs/<run-name>/best/model.zip` evaluates it. Training uses CUDA when it is
available and falls back to the CPU otherwise (`--device cpu` to force it).
`--n-envs` sets the number of parallel simulator processes; use about the
number of CPU cores you have.

### Reproduce the stage 3 best policy (residual PPO at 10 Hz)

```bash
python scripts/train.py --stage stage3_full_catch --steps 3000000 --seed 0 \
    --n-envs 24 --n-steps 1024 --batch-size 8192 --lr 1e-4 --log-std-init -1.1 \
    --fuel-cost-scale 0.25 --w-horizontal 10 \
    --residual 0.5 --action-repeat 5 \
    --eval-every 200000 --eval-episodes 200 \
    --run-name stage3_res05_s0
```

`--steps` counts policy decisions, so 3M decisions at action repeat 5 is 15M
simulator steps. The shipped checkpoint is the best periodic evaluation, at
2.2M decisions. With `--residual 0.3` instead of `0.5` this is the 4-seed
recipe (`--seed 0` to `3`) behind the 65.2% ± 3.2 figure. Results vary
between seeds by several points, as the table above shows.

### Reproduce the stage 2 policy (residual PPO at 50 Hz)

```bash
python scripts/train.py --stage stage2_fixed_azimuth --steps 6000000 --seed 0 \
    --n-envs 24 --lr 1e-4 --fuel-cost-scale 0.25 --w-horizontal 10 \
    --residual 0.3 --eval-every 500000 --eval-episodes 100 \
    --run-name stage2_resid_s0
```

The shipped checkpoint is the best evaluation, at 0.5M steps.

### Other experiments from the results table

```bash
# Behaviour cloning warm start + PPO with a BC loss, annealed from stage 2 into stage 3
python scripts/train.py --stage stage2_fixed_azimuth --anneal-to stage3_full_catch \
    --curriculum-start 0.1 --anneal-threshold 0.5 --steps 10000000 --n-envs 24 \
    --lr 1e-4 --fuel-cost-scale 0.25 --w-horizontal 10 \
    --bc-episodes 2000 --bc-coef 1.0 --eval-every 500000 --run-name stage3_bc_ppo

# Ablation: PPO from scratch at 10 Hz (no controller, no BC), same curriculum
python scripts/train.py --stage stage2_fixed_azimuth --anneal-to stage3_full_catch \
    --curriculum-start 0.1 --anneal-threshold 0.5 --steps 10000000 --n-envs 24 \
    --lr 1e-4 --fuel-cost-scale 0.25 --w-horizontal 10 \
    --action-repeat 5 --eval-every 500000 --run-name stage3_scratch10hz

# Controller fade: start from the best policy and lower the controller's weight
# by 0.05 each time the evaluation success rate reaches 50%
python scripts/train.py --stage stage3_full_catch --init-from checkpoints/stage3_residual/model.zip \
    --steps 10000000 --n-envs 24 --n-steps 1024 --batch-size 8192 --lr 1e-4 \
    --fuel-cost-scale 0.25 --w-horizontal 10 --residual 0.5 --action-repeat 5 \
    --eval-every 200000 --eval-episodes 200 \
    --controller-fade --fade-step 0.05 --fade-threshold 0.5 --run-name stage3_fade
```

`python scripts/train.py --help` documents every flag.

### Monitoring

```bash
tensorboard --logdir runs/
```

Watch `outcome/success_rate` first. If it stays flat, `clause_fail/*` shows
which catch condition is failing (`vertical_speed`, `radial`, `azimuth`,
`tilt`, `grip`, ...). Every reward component is logged separately under
`reward/*`, because degenerate solutions such as parked arms or loitering
show up only as a pattern across components, never in the total.

## Visualisation

`scripts/visualize.py` renders rollouts and report figures from any
checkpoint. On a headless Linux machine set `MUJOCO_GL=egl`. Outputs go to
`outputs/visuals/` (ignored by git).

```bash
# Rollout video (MP4 + GIF): chase camera, catcher close-up, overhead view, telemetry
MUJOCO_GL=egl python scripts/visualize.py video --model checkpoints/stage3_residual/model.zip --stage stage3_full_catch

# Side by side: controller alone vs learned policy from the same start state
MUJOCO_GL=egl python scripts/visualize.py compare --model checkpoints/stage3_residual/model.zip --stage stage3_full_catch

# Figures: 3D trajectories, top-down approach, time series, terminal states vs tolerances
python scripts/visualize.py figures --model checkpoints/stage3_residual/model.zip --stage stage3_full_catch
```

<p align="center">
  <img src="docs/figures/stage3_trajectories3d.png" width="48%" alt="3D trajectories of 40 stage 3 episodes">
  <img src="docs/figures/stage3_topdown.png" width="48%" alt="Top-down view of the approach to the tower">
  <img src="docs/figures/stage3_timeseries.png" width="48%" alt="Time series of one stage 3 catch">
  <img src="docs/figures/stage3_terminal_states.png" width="48%" alt="Terminal states at the catch plane against the tolerances">
</p>

<p align="center"><i>Shipped stage 3 policy on 40 episodes (seeds 1000-1039, 23 catches): 3D trajectories, top-down approach, one catch over time, and terminal states against the catch tolerances.</i></p>

An overview of the whole project, including rollout videos, is on
[YouTube](https://youtu.be/D9tDWOWoL_4).

## The task

A booster starts 250-350 m up, 20-60 m from the tower, descending at
25-45 m/s with up to 10° of tilt. It must arrive at the **catch plane at
50 m altitude** inside the reach of the tower's arms, which sit at a fixed
height and can only **rotate about the tower** and **extend between 6 and
14 m**. Because the arms cannot move vertically, altitude is the rocket's
problem alone, and because arm rotation is slow, the catch azimuth has to be
committed long before arrival.

| | |
|---|---|
| Booster | 45 t, one gimbaled 845 kN engine, throttle 40-100%, gimbal cone 8°, roll control, 6000 kg propellant |
| Simulator | MuJoCo, RK4 at 500 Hz, control at 50 Hz, no arm contact (the catch is checked geometrically) |
| Action (6) | throttle, gimbal x/y, roll torque, arm rotation rate, arm extension rate (grip closing is scheduled) |
| Observation (36) | rocket state with attitude as body-frame gravity direction (no Euler angles), catcher state, rocket-to-grip relative state, heading block |
| Catch (stage 3) | at the plane crossing (interpolated between steps): vertical speed ≤ 2 m/s, lateral speed ≤ 1 m/s, radial error ≤ 1 m, azimuth error ≤ 5°, tilt ≤ 5°, angular rate ≤ 5°/s, grip closed |
| Episode ends | catch, miss (crossed the plane outside tolerance), crash, out of bounds, fuel exhausted |

### Curriculum stages

| Stage | What changes |
|---|---|
| `stage0_descend` | short, slow descent right above the frozen arms, very loose tolerances |
| `stage1_hover` | attitude hold and controlled vertical descent onto the frozen arms |
| `stage2_fixed_azimuth` | off-axis start at realistic speeds, arms frozen: precision approach |
| `stage3_full_catch` | full start dispersion, arms live, full tolerances: the complete problem |

### Reward

A large terminal bonus for a catch and penalties for a miss, crash or
leaving the bounds, plus **potential-based shaping** terms (position,
velocity, descent-speed envelope, attitude, arm alignment) of the form
`gamma * phi(s') - phi(s)`, which cannot change the optimal policy and
cannot reward loitering. Per-step costs on propellant, arm effort, gimbal and
time make dawdling strictly worse. The weights are checked against known
degenerate optima before every run (`RewardConfig.validate()` in
[`rocketcatch/rewards.py`](rocketcatch/rewards.py)).

## Method

1. **Hand-coded cascaded controller** ([`rocketcatch/controller.py`](rocketcatch/controller.py)).
   An outer PD loop on the horizontal offset to the grip and a braking
   profile in altitude give a desired thrust vector; an inner PD loop on
   attitude maps it to the gimbal; the arms track the rocket's azimuth and
   radius. It reads the true simulator state.
2. **Residual PPO.** The policy observes the normal 36-dim observation and
   outputs a correction that is added to the controller's action:
   `clip(controller + scale * policy)`. Training starts at the controller's
   own success rate, and the correction is bounded, so PPO cannot wander far
   from a working solution.
3. **10 Hz decisions.** The controller still runs at 50 Hz, but each policy
   correction is held for 5 steps (rewards inside the hold summed with the
   per-step discount, and the agent's discount set to `gamma^5`, so shaping
   still telescopes exactly). This cuts a stage 3 episode from about 1,400 to
   about 280 decisions, each long enough to visibly change the trajectory, and
   it is what let PPO's advantage estimates carry signal.

PPO itself is Stable-Baselines3 with observation and reward normalisation,
gamma 0.995, GAE lambda 0.95 and clip 0.2. Behaviour cloning from the
controller (`--bc-episodes`, optionally with a BC loss during PPO,
`--bc-coef`) is implemented as an alternative warm start and is the
"BC + PPO" baseline in the results.

## Repository layout

```
rocketcatch/            the environment package
  config.py             all physical constants, curriculum stages, catch tolerances
  env.py                Gymnasium environment
  scene.py              MuJoCo model (MJCF) of the booster and tower
  forces.py             action decoding: thrust, gimbal, roll, arm rates
  geometry.py           catcher kinematics, plane-crossing interpolation, catch checks
  observation.py        observation assembly (named slices)
  rewards.py            terminal rewards, potential-based shaping, weight validation
  controller.py         hand-coded controller, residual and action-repeat wrappers, BC data
scripts/
  train.py              PPO training (curriculum, BC warm start, residual, action repeat, controller fade)
  evaluate.py           success rate with Wilson CI, failure breakdown, terminal errors
  run_controller.py     evaluate the hand-coded controller alone
  visualize.py          rollout videos, comparison videos, figures
  plot_controller_fade.py
checkpoints/            the two trained policies behind the headline numbers
results/                RESULTS.md (full table) and raw evaluation JSONs
docs/                   figures and the demo GIF used in this README
tests/                  physics, geometry, reward and regression tests
```

## Tests

```bash
pytest -q
```

The suite covers attitude and torque frames, catcher geometry and catch
detection, reward shaping (including a numerical check that shaping is
path-independent), and regression tests for bugs found during development:
a world/body torque-frame mix-up, an unobservable heading, and a shaping
discount that did not match the agent's. CI runs it on every push, together
with a short evaluation of both checkpoints.

## Limitations and future work

- **No noise yet.** Start states are randomised, but there is no sensor
  noise, actuator noise or wind. `stage4_noisy` exists only as a placeholder
  and is currently identical to stage 3. A noise model and robustness study
  are the natural next step.
- **The controller has privileged state.** It reads the true simulator
  state, while the policy sees the observation vector. A fair
  partial-observation comparison would need an estimator in the loop.
- **No contact dynamics.** The catch is judged geometrically at the plane
  crossing, with the speed limits chosen so that contact loads would stay
  below the static design load (reasoning in `CatchConditions` in
  `config.py`).
- **Radial error is the main stage 3 failure** (193 of 941 plane crossings
  for the best policy). The learned policy does not yet take over from the
  controller: when the controller's weight is faded below about 0.8, success
  drops below the controller's own full-strength rate.

## Acknowledgements

Started as a course project for CSCE 642 (Deep Reinforcement Learning) at
Texas A&M University. Built on [MuJoCo](https://mujoco.org),
[Gymnasium](https://gymnasium.farama.org) and
[Stable-Baselines3](https://stable-baselines3.readthedocs.io).

## License

[MIT](LICENSE)
