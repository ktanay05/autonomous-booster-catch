"""Evaluate a trained policy: success rate, terminal errors, failure modes.

Usage:
    python scripts/evaluate.py --model checkpoints/stage3_residual/model.zip --episodes 1000
    python scripts/evaluate.py --model checkpoints/stage3_residual/model.zip --zero-policy

Reports a Wilson score interval on the success rate rather than a bare
percentage. With a few hundred episodes the sampling error is several points
wide, so quoting a point estimate alone would overstate precision -- and the
project's headline claim is a *comparison* between two policies, which needs
intervals to be meaningful.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rocketcatch.config import CURRICULUM
from rocketcatch.env import RocketCatchEnv

DEG = 180.0 / math.pi


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because success rates here are
    often near 0 or 1, where the normal interval extends past [0, 1] and
    understates uncertainty badly at small counts.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("--model", required=True, help="path to a .zip checkpoint")
    ap.add_argument("--vecnormalize", default=None,
                    help="path to vecnormalize.pkl; inferred from --model if omitted")
    ap.add_argument("--stage", default=None, choices=sorted(CURRICULUM),
                    help="stage to evaluate on; defaults to the training stage")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--deterministic", action="store_true", default=True,
                    help="use the mean action rather than sampling")
    ap.add_argument("--stochastic", dest="deterministic", action="store_false")
    ap.add_argument("--out", default=None, help="write results as JSON here")
    ap.add_argument("--zero-policy", action="store_true",
                    help="residual runs: replace the policy output with 0, "
                         "i.e. evaluate the (weighted) controller alone")
    ap.add_argument("--controller-weight", type=float, default=None,
                    help="residual runs: weight on the scripted controller "
                         "(1 = plain residual, 0 = policy alone). Default: "
                         "controller_weight from info.json next to the "
                         "model (controller-fade runs), else 1.")
    args = ap.parse_args()

    model_path = Path(args.model)
    stage = args.stage
    if stage is None:
        # Recover the training stage from the run's saved args.
        cand = model_path.parent / "args.json"
        if not cand.exists():
            cand = model_path.parent.parent / "args.json"
        if cand.exists():
            stage = json.loads(cand.read_text())["stage"]
        else:
            stage = "stage3_full_catch"

    # Use the same discount as training so the shaping part of return_mean
    # is the quantity the policy was actually optimising.
    gamma = 0.995
    # Runs from before 2026-11-30 have no heading_obs key and were trained
    # on the original 30-dim observation, so default to False for them.
    heading_obs = False
    residual = 0.0
    action_repeat = 1
    for cand in (model_path.parent / "args.json",
                 model_path.parent.parent / "args.json",
                 model_path.parent.parent.parent / "args.json"):
        if cand.exists():
            run_args = json.loads(cand.read_text())
            gamma = float(run_args.get("gamma", gamma))
            heading_obs = bool(run_args.get("heading_obs", False))
            residual = float(run_args.get("residual") or 0.0)
            action_repeat = int(run_args.get("action_repeat") or 1)
            break
    controller_weight = args.controller_weight
    if controller_weight is None:
        info_path = model_path.parent / "info.json"
        if info_path.exists():
            controller_weight = json.loads(info_path.read_text()).get(
                "controller_weight")
    controller_weight = 1.0 if controller_weight is None else float(controller_weight)
    residual_envs = []
    print(f"Evaluating {model_path.name} on {stage}, {args.episodes} episodes")
    print(f"Actions: {'deterministic' if args.deterministic else 'stochastic'}")
    print()

    def _make():
        env = RocketCatchEnv(stage, gamma=gamma, warn_on_bad_weights=False,
                             heading_obs=heading_obs)
        if residual or action_repeat > 1:
            # Residual-RL / action-repeat run: rebuild the same wrappers as
            # training so the policy's actions mean the same thing.
            from rocketcatch import controller as mod
            if residual:
                env = mod.make_residual(env, residual)
                env.set_controller_weight(controller_weight)
                residual_envs.append(env)
            if action_repeat > 1:
                env = mod.make_action_repeat(env, action_repeat, gamma)
        return env

    if args.zero_policy:
        print("Policy output set to 0: evaluating the controller alone")
    if residual:
        s_w = residual + (1.0 - residual) * (1.0 - controller_weight)
        print(f"Residual-RL policy: {controller_weight:.2f} x controller + "
              f"{s_w:.2f} x policy action")
    if action_repeat > 1:
        print(f"Action repeat: policy decides every {action_repeat} steps")
    venv = DummyVecEnv([_make])

    vn = args.vecnormalize
    if vn is None:
        for cand in (
            model_path.parent / "vecnormalize.pkl",
            model_path.parent.parent / "vecnormalize.pkl",
        ):
            if cand.exists():
                vn = str(cand)
                break
    if vn:
        print(f"Loading observation normalisation from {vn}")
        venv = VecNormalize.load(vn, venv)
        # Freeze the running statistics: updating them during evaluation
        # would let the policy's own behaviour shift its input distribution
        # mid-measurement, so runs would not be comparable.
        venv.training = False
        venv.norm_reward = False
    else:
        print("! No vecnormalize.pkl found. If the policy was trained with "
              "observation normalisation, these numbers will be wrong.")
    print()

    loader = PPO if args.algo == "ppo" else SAC
    model = loader.load(str(model_path), device="auto")

    outcomes: collections.Counter[str] = collections.Counter()
    clauses: collections.Counter[str] = collections.Counter()
    errors: dict[str, list[float]] = collections.defaultdict(list)
    fuel: list[float] = []
    times: list[float] = []
    returns: list[float] = []

    rng = np.random.default_rng(args.seed)
    for ep in range(args.episodes):
        obs = venv.reset()
        venv.seed(int(rng.integers(0, 2**31 - 1)))
        done = False
        total = 0.0
        steps = 0
        while not done and steps < 6000:
            action, _ = model.predict(obs, deterministic=args.deterministic)
            if args.zero_policy:
                action = np.zeros_like(action)
            obs, reward, dones, infos = venv.step(action)
            total += float(reward[0])
            steps += 1
            done = bool(dones[0])
            info = infos[0]
            if done:
                kind = info.get("terminal_kind", "unknown")
                outcomes[kind] += 1
                returns.append(total)
                if "fuel_used" in info:
                    fuel.append(info["fuel_used"])
                if "flight_time" in info:
                    times.append(info["flight_time"])
                catch = info.get("catch")
                if catch:
                    for c in catch["failed_clauses"]:
                        clauses[c] += 1
                    for key in ("vertical_speed", "lateral_speed", "radial_error",
                                "azimuth_error", "tilt", "angular_rate"):
                        errors[key].append(abs(catch[key]))

        if (ep + 1) % max(args.episodes // 10, 1) == 0:
            sr = outcomes["catch"] / (ep + 1)
            print(f"  {ep + 1:5d}/{args.episodes}  success so far: {sr:.1%}")

    n = sum(outcomes.values())
    catches = outcomes["catch"]
    lo, hi = wilson_interval(catches, n)

    print()
    print("=" * 62)
    print(f"SUCCESS RATE   {catches}/{n} = {catches / n:.1%}   "
          f"95% CI [{lo:.1%}, {hi:.1%}]")
    print("=" * 62)
    print()
    print("Outcomes:")
    for kind, count in outcomes.most_common():
        print(f"  {kind:18s} {count:5d}  {count / n:6.1%}")

    crossings = outcomes["catch"] + outcomes["miss"]
    if clauses and crossings:
        print()
        print(f"Failed clauses (as a fraction of {crossings} plane crossings):")
        for clause, count in clauses.most_common():
            print(f"  {clause:18s} {count:5d}  {count / crossings:6.1%}")

    if errors:
        print()
        print("Terminal errors at the catch plane:")
        print(f"  {'metric':18s} {'median':>9s} {'p90':>9s} {'best':>9s}   tol")
        spec = [
            ("vertical_speed", "vert speed m/s", 1.0, 2.0),
            ("lateral_speed", "lat speed m/s", 1.0, 1.0),
            ("radial_error", "radial err m", 1.0, 1.0),
            ("azimuth_error", "azimuth deg", DEG, 5.0),
            ("tilt", "tilt deg", DEG, 5.0),
            ("angular_rate", "ang rate deg/s", DEG, 5.0),
        ]
        for key, label, conv, tol in spec:
            v = np.array(errors[key]) * conv
            print(f"  {label:18s} {np.median(v):9.3f} "
                  f"{np.percentile(v, 90):9.3f} {v.min():9.3f}   {tol}")

    print()
    if fuel:
        print(f"Fuel used:    {np.mean(fuel):8.1f} +/- {np.std(fuel):.1f} kg")
    if times:
        print(f"Flight time:  {np.mean(times):8.2f} +/- {np.std(times):.2f} s")
    print(f"Return:       {np.mean(returns):8.2f} +/- {np.std(returns):.2f}")

    share = None
    if residual_envs:
        st = residual_envs[0].get_share_stats()
        tot = st["ctrl"] + st["policy"]
        share = {"controller_weight": controller_weight,
                 "mean_abs_controller": st["ctrl"],
                 "mean_abs_policy": st["policy"],
                 "policy_share": st["policy"] / tot if tot else 0.0}
        print()
        print("Control effort (mean |action| per dimension, before clipping):")
        print(f"  controller part  {st['ctrl']:.3f}")
        print(f"  PPO part         {st['policy']:.3f}")
        print(f"  PPO share        {share['policy_share']:.1%}")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "model": str(model_path), "stage": stage, "episodes": n,
            "success_rate": catches / n, "ci_low": lo, "ci_high": hi,
            "outcomes": dict(outcomes), "clause_failures": dict(clauses),
            "terminal_errors": {
                k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                    "best": float(np.min(v))} for k, v in errors.items()
            },
            "fuel_mean": float(np.mean(fuel)) if fuel else None,
            "return_mean": float(np.mean(returns)),
            "control_share": share,
        }, indent=2))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
