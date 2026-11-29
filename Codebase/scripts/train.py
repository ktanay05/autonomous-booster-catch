"""Train a PPO policy on the rocket-catch task.

Usage:
    python scripts/train.py --stage stage1_hover --steps 2000000

See README.md for the curriculum and the recommended sequence. Checkpoints
and TensorBoard logs land in runs/<stage>_<seed>/.

---- Hyperparameters ----

Defaults follow the values that the two reference rocket-landing codebases
converge on independently (gamma 0.99, GAE lambda 0.95, lr 3e-4, clip 0.2,
4 epochs), with the implementation details that the PPO-ablation literature
identifies as load-bearing turned on explicitly rather than left to chance:
observation and reward normalisation, advantage normalisation, orthogonal
initialisation, gradient clipping, and learning-rate annealing.

Two deviations from SB3's defaults are deliberate:

  * `n_steps` is large (4096 per env). The decisive event in an episode is
    terminal, so a rollout must contain whole episodes for the catch reward
    to propagate back through GAE. Short rollouts truncate before the
    outcome and the advantage estimate never sees why a trajectory mattered.

  * `gamma` is 0.995 rather than 0.99. At 50 Hz an episode is hundreds of
    steps; 0.99 gives an effective horizon of ~100 steps = 2 s, which is
    shorter than the descent itself, so early decisions would carry almost
    no credit for the terminal outcome. 0.995 gives ~200 steps = 4 s.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from rocketcatch.config import CURRICULUM, get_stage
from rocketcatch.env import RocketCatchEnv
from rocketcatch.rewards import RewardConfig


class ComponentLogger(BaseCallback):
    """Log reward components and failure modes separately to TensorBoard.

    This is not optional instrumentation. The degenerate solutions the reward
    design guards against -- loitering, controlled destruction, parked arms --
    are each distinguishable only by their signature *across* reward
    components, and are invisible in the scalar episode return. Likewise,
    "missed the annulus" and "arrived too fast" are different control
    failures with different remedies, so the per-clause breakdown is what
    makes a flat learning curve diagnosable.
    """

    def __init__(self, window: int = 100):
        super().__init__()
        self.window = window
        self._components: dict[str, list[float]] = {}
        self._outcomes: list[str] = []
        self._clauses: dict[str, int] = {}
        self._terminal_errors: dict[str, list[float]] = {}
        self._fuel: list[float] = []
        self._flight_time: list[float] = []
        self._episodes = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            comps = info.get("reward_components")
            if comps:
                for key, val in comps.items():
                    self._components.setdefault(key, []).append(val)

            kind = info.get("terminal_kind")
            if not kind:
                continue

            self._episodes += 1
            self._outcomes.append(kind)
            if "fuel_used" in info:
                self._fuel.append(info["fuel_used"])
            if "flight_time" in info:
                self._flight_time.append(info["flight_time"])

            catch = info.get("catch")
            if catch:
                for clause in catch["failed_clauses"]:
                    self._clauses[clause] = self._clauses.get(clause, 0) + 1
                for key in (
                    "vertical_speed",
                    "lateral_speed",
                    "radial_error",
                    "azimuth_error",
                    "tilt",
                    "angular_rate",
                ):
                    self._terminal_errors.setdefault(key, []).append(
                        abs(catch[key])
                    )

        if self._episodes >= self.window:
            self._flush()
        return True

    def _flush(self) -> None:
        rec = self.logger.record

        for key, vals in self._components.items():
            if vals:
                rec(f"reward/{key}", float(np.mean(vals)))

        n = max(len(self._outcomes), 1)
        for kind in (
            "catch",
            "miss",
            "crash",
            "out_of_bounds",
            "fuel_exhausted",
            "timeout",
        ):
            rec(f"outcome/{kind}", self._outcomes.count(kind) / n)
        rec("outcome/success_rate", self._outcomes.count("catch") / n)

        # Clause failures are reported as a fraction of plane crossings, not
        # of all episodes: an episode that crashed never attempted a catch,
        # so including it would dilute the diagnostic.
        crossings = self._outcomes.count("catch") + self._outcomes.count("miss")
        if crossings:
            for clause, count in self._clauses.items():
                rec(f"clause_fail/{clause}", count / crossings)

        for key, vals in self._terminal_errors.items():
            if vals:
                rec(f"terminal_error/{key}_median", float(np.median(vals)))
                rec(f"terminal_error/{key}_best", float(np.min(vals)))

        if self._fuel:
            rec("episode/fuel_used_mean", float(np.mean(self._fuel)))
        if self._flight_time:
            rec("episode/flight_time_mean", float(np.mean(self._flight_time)))

        self._components.clear()
        self._outcomes.clear()
        self._clauses.clear()
        self._terminal_errors.clear()
        self._fuel.clear()
        self._flight_time.clear()
        self._episodes = 0


def make_env(stage: str, seed: int, rank: int, reward_cfg=None):
    def _init():
        env = RocketCatchEnv(
            stage, reward_cfg=reward_cfg, warn_on_bad_weights=(rank == 0)
        )
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _init


def main() -> None:
    p = argparse.ArgumentParser(
        description="Train PPO on the rocket-catch task.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--stage", default="stage1_hover", choices=sorted(CURRICULUM),
        help="curriculum stage to train",
    )
    p.add_argument("--steps", type=int, default=2_000_000,
                   help="total environment steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=16,
                   help="parallel environments (<= physical cores)")
    p.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    p.add_argument(
        "--init-from", default=None,
        help="path to a .zip checkpoint to warm-start from; this is how "
             "curriculum stages transfer policy weights",
    )
    p.add_argument("--run-name", default=None,
                   help="output directory name (default: <stage>_s<seed>)")
    p.add_argument("--n-steps", type=int, default=4096,
                   help="rollout length per env; must span whole episodes")
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument(
        "--miss-penalty", type=float, default=None,
        help="override the miss penalty; use a small value (e.g. -5) on early "
             "stages so a plane crossing is not a guaranteed loss before the "
             "policy can satisfy the terminal conjunction",
    )
    p.add_argument(
        "--shaping-scale", type=float, default=1.0,
        help="multiply all shaping weights. Below 1 makes the terminal catch "
             "dominate the return; above 1 makes the path dominate.",
    )
    p.add_argument(
        "--log-std-init", type=float, default=-2.0,
        help="initial policy log-std. SB3's default of 0 (std=1) saturates a "
             "[-1,1] action space and prevents any success from being "
             "sampled; -2.0 gives std=0.14.",
    )
    p.add_argument("--ent-coef", type=float, default=0.002,
                   help="entropy bonus; raise if the policy collapses early")
    p.add_argument(
        "--device", default="cuda",
        help="cuda despite SB3's MLP-on-CPU warning, which is wrong for this "
             "setup: measured 12,400 fps on GPU vs 600 on CPU. The warning "
             "assumes small batches, but 24 parallel envs with n_steps=4096 "
             "give 98k-sample rollouts and 16k minibatches, which are large "
             "enough that the GPU wins decisively.",
    )
    p.add_argument("--save-every", type=int, default=250_000)
    args = p.parse_args()

    run_name = args.run_name or f"{args.stage}_s{args.seed}"
    out = Path(__file__).resolve().parent.parent / "runs" / run_name
    out.mkdir(parents=True, exist_ok=True)

    cfg = get_stage(args.stage)

    # Early stages use a small miss penalty. A large one makes every plane
    # crossing a guaranteed loss before the policy can satisfy the terminal
    # conjunction, so avoiding the plane becomes locally optimal -- observed
    # as a policy that descended cleanly then gimballed itself over to stay
    # airborne. Shrinking the penalty lets the first accidental catches
    # happen and bootstrap the signal.
    reward_overrides = {}
    if args.miss_penalty is not None:
        reward_overrides["miss_penalty"] = args.miss_penalty
    if args.shaping_scale != 1.0:
        # Scale every shaping weight together. Shaping pays each step while
        # the catch pays once, so if the weights are large the return is
        # dominated by the path and a policy can score well while never
        # succeeding. This knob trades density of signal against how much
        # the goal actually matters.
        base = RewardConfig()
        k = args.shaping_scale
        reward_overrides.update(
            w_position=base.w_position * k,
            w_velocity=base.w_velocity * k,
            w_envelope=base.w_envelope * k,
            w_attitude=base.w_attitude * k,
            w_rate=base.w_rate * k,
            w_alignment=base.w_alignment * k,
        )
    reward_cfg = RewardConfig(**reward_overrides)
    print(cfg.summary())
    print()

    # Refuse to start on a task that cannot be done. Zero success rate has
    # two very different causes -- an untrained policy and an impossible
    # configuration -- and they look identical on a training curve, so the
    # configuration is ruled out before any compute is spent.
    problems = cfg.validate_feasibility()
    if problems:
        print("TASK FEASIBILITY: FAILED")
        for pr in problems:
            print(f"  ! {pr}")
        if not args.force:
            print()
            print("Refusing to train. Pass --force to override.")
            raise SystemExit(1)
        print("  (overridden by --force)")
    else:
        print("Task feasibility: OK")
    print()
    reward_warnings = reward_cfg.validate()
    if reward_warnings:
        print("Reward weight warnings:")
        for w in reward_warnings:
            print(f"  ! {w}")
    else:
        print("Reward weights: OK")
    print()
    print(f"Run directory: {out}")
    print(f"Algorithm: {args.algo.upper()}  envs: {args.n_envs}  "
          f"steps: {args.steps:,}")
    print()

    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    venv = SubprocVecEnv(
        [
            make_env(args.stage, args.seed, i, reward_cfg)
            for i in range(args.n_envs)
        ]
    )
    # Normalising observations is one of the implementation details the PPO
    # ablation literature finds actually matters. Rewards are normalised too,
    # but clipped generously so the terminal catch bonus is not flattened
    # into the noise of the dense shaping terms.
    venv = VecNormalize(
        venv, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=50.0,
        gamma=args.gamma,
    )

    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
    if args.algo == "ppo":
        # Initial exploration width. SB3's default is log_std = 0, i.e.
        # std = 1.0 over a [-1, 1] action space -- so 32% of sampled actions
        # saturate at a limit and the policy effectively flails. Measured on
        # stage0_descend: std = 1.0 gives 0/40 catches, std = 0.1 gives 12/40,
        # while doing nothing at all gives 18/40. With the default the policy
        # never observes a single success, so there is nothing for the
        # terminal reward to reinforce and training cannot start.
        #
        # This was the actual cause of a flat 0% curve that survived 5M steps,
        # a 10x reduction in shaping weight, and every terminal-penalty
        # setting tried. It is an exploration failure, not a reward failure.
        policy_kwargs["log_std_init"] = args.log_std_init

    if args.algo == "ppo":
        if args.init_from:
            print(f"Warm-starting from {args.init_from}")
            model = PPO.load(
                args.init_from, env=venv, device=args.device,
                tensorboard_log=str(out),
            )
            model.learning_rate = args.lr
        else:
            model = PPO(
                "MlpPolicy", venv,
                learning_rate=args.lr,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                clip_range=args.clip_range,
                ent_coef=args.ent_coef,
                vf_coef=0.5,
                max_grad_norm=0.5,
                normalize_advantage=True,
                policy_kwargs=policy_kwargs,
                tensorboard_log=str(out),
                seed=args.seed,
                device=args.device,
                verbose=1,
            )
    else:
        model = SAC(
            "MlpPolicy", venv,
            learning_rate=args.lr,
            buffer_size=1_000_000,
            batch_size=1024,
            gamma=args.gamma,
            train_freq=8,
            gradient_steps=8,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(out),
            seed=args.seed,
            device=args.device,
            verbose=1,
        )

    callbacks = [
        ComponentLogger(),
        CheckpointCallback(
            save_freq=max(args.save_every // args.n_envs, 1),
            save_path=str(out / "checkpoints"),
            name_prefix="model",
            save_vecnormalize=True,
        ),
    ]

    try:
        model.learn(
            total_timesteps=args.steps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nInterrupted; saving current policy.")

    model.save(str(out / "final_model"))
    venv.save(str(out / "vecnormalize.pkl"))
    print(f"\nSaved to {out}")
    print(f"TensorBoard:  tensorboard --logdir {out}")


if __name__ == "__main__":
    main()
