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


class VerticalToleranceAnneal(BaseCallback):
    """Shrink the catch vertical-speed tolerance as the policy earns it.

    Why: with a fixed loose tolerance (stage 0 allows 10 m/s) PPO learns to
    arrive as fast as the tolerance permits, because every m/s of braking
    costs propellant. The stage-0 policy arrived at a median 9.7 m/s and
    never under 6 m/s, so stage 1 (4 m/s) never sampled a catch. A fixed
    intermediate stage has the same problem. Instead the limit starts loose
    and steps down each time the recent success rate clears a threshold, so
    catches keep being sampled while the arrival speed is pushed down.
    """

    def __init__(self, start: float, end: float, step: float = 0.5,
                 threshold: float = 0.3, window: int = 400):
        super().__init__()
        self.current = start
        self.end = end
        self.step = step
        self.threshold = threshold
        self.window = window
        self._results: list[bool] = []

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_max_vertical_speed", self.current)
        print(f"Vertical-speed tolerance annealing: {self.current:.1f} -> "
              f"{self.end:.1f} m/s, step {self.step}, when success >= "
              f"{self.threshold:.0%} over {self.window} episodes")

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            kind = info.get("terminal_kind")
            if kind:
                self._results.append(kind == "catch")
        if len(self._results) >= self.window:
            rate = float(np.mean(self._results))
            self._results.clear()
            if rate >= self.threshold and self.current > self.end:
                self.current = max(self.end, self.current - self.step)
                self.training_env.env_method(
                    "set_max_vertical_speed", self.current
                )
                print(f"  [anneal] success {rate:.0%} -> vertical tolerance "
                      f"now {self.current:.1f} m/s "
                      f"(step {self.num_timesteps:,})")
        self.logger.record("curriculum/max_vertical_speed", self.current)
        return True


class StageCurriculum(BaseCallback):
    """Move the task smoothly from the training stage to a harder one.

    Why: tightening only the vertical-speed limit got arrivals down to
    3.5 m/s, but the policy still drifted (tilt creeping ~1 deg/s while
    braking), which the loose stage-0 lateral/radial/tilt limits tolerated
    and stage 1 does not. Stage 1 also starts higher and faster, so the
    jump was still too large to ever sample a catch. Here one progress value
    in [0, 1] sets all catch tolerances AND the initial-condition ranges
    between the two stages; it advances whenever recent success clears a
    threshold, so catches keep being sampled all the way to the target.
    """

    def __init__(self, target_stage: str, step: float = 0.1,
                 threshold: float = 0.3, window: int = 400,
                 start: float = 0.0):
        super().__init__()
        self.target = target_stage
        self.step = step
        self.threshold = threshold
        self.window = window
        self.progress = min(max(start, 0.0), 1.0)
        self._results: list[bool] = []

    def _on_training_start(self) -> None:
        self.training_env.env_method(
            "set_curriculum_progress", self.progress, self.target
        )
        print(f"Stage curriculum -> {self.target}: start {self.progress:.0%}, "
              f"+{self.step:.2f} progress "
              f"when success >= {self.threshold:.0%} over {self.window} "
              f"episodes")

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            kind = info.get("terminal_kind")
            if kind:
                self._results.append(kind == "catch")
        if len(self._results) >= self.window:
            rate = float(np.mean(self._results))
            self._results.clear()
            if rate >= self.threshold and self.progress < 1.0:
                self.progress = min(1.0, round(self.progress + self.step, 6))
                self.training_env.env_method(
                    "set_curriculum_progress", self.progress, self.target
                )
                print(f"  [curriculum] success {rate:.0%} -> progress "
                      f"{self.progress:.0%} toward {self.target} "
                      f"(step {self.num_timesteps:,})")
        self.logger.record("curriculum/progress", self.progress)
        return True


def bc_warm_start(model, venv, args, reward_kwargs: dict) -> dict:
    """Behaviour-cloning warm start from the hand-coded controller.

    Why: after the torque-frame fix a 40-line cascaded controller catches
    80-95% of stage-1 episodes, while PPO from random init reached only 40%
    of the stage-0 -> stage-1 curriculum in 15M steps -- precise steering is
    too rare to discover by Gaussian exploration. Cloning the controller
    gives PPO a policy that already catches, which it then refines on the
    learned reward. Standard practice (e.g. demo-initialised policy-gradient
    methods); report it as such.

    Steps: roll out the controller (with small action noise, recording the
    clean action), seed VecNormalize's statistics from those rollouts so the
    normalised inputs match what PPO will see, then fit the actor mean to the
    controller's actions and the critic to discounted returns of the
    normalised rewards. The policy's log-std is left at its initial value so
    PPO keeps its exploration width.
    """
    import torch as th
    import torch.nn.functional as F

    from rocketcatch import controller as sc

    lo = args.curriculum_start if args.anneal_to else 0.0
    print(f"BC warm start: collecting {args.bc_episodes} controller episodes "
          f"(curriculum progress {lo:.1f}-1.0)" if args.anneal_to else
          f"BC warm start: collecting {args.bc_episodes} controller episodes")
    data = sc.collect_demonstrations(
        args.stage, args.bc_episodes, args.seed,
        target=args.anneal_to, progress_range=(lo, 1.0), gamma=args.gamma,
        reward_kwargs=reward_kwargs, heading_obs=args.heading_obs,
        action_noise=args.bc_action_noise, workers=args.n_envs,
    )
    print(f"  {len(data['obs']):,} samples; demonstrator caught "
          f"{data['catches']}/{data['episodes']} "
          f"({data['catches'] / max(data['episodes'], 1):.0%}) with action noise "
          f"{args.bc_action_noise}")

    # Seed normalisation statistics from the demonstrations.
    venv.obs_rms.update(data["obs"])
    returns_running, run = [], 0.0
    for r, d in zip(data["rew"], data["done"]):
        run = run * args.gamma + float(r)
        returns_running.append(run)
        if d:
            run = 0.0
    venv.ret_rms.update(np.asarray(returns_running))
    obs_n = venv.normalize_obs(data["obs"]).astype(np.float32)
    rew_n = venv.normalize_reward(data["rew"]).astype(np.float32)

    # Discounted Monte-Carlo returns of the normalised reward, per episode.
    targets = np.zeros_like(rew_n)
    g = 0.0
    for i in range(len(rew_n) - 1, -1, -1):
        if data["done"][i]:
            g = 0.0
        g = rew_n[i] + args.gamma * g
        targets[i] = g

    policy = model.policy
    device = policy.device
    obs_t = th.as_tensor(obs_n, device=device)
    act_t = th.as_tensor(data["act"], device=device)
    ret_t = th.as_tensor(targets, device=device)
    params = [p for n, p in policy.named_parameters() if n != "log_std"]
    opt = th.optim.Adam(params, lr=1e-3)
    n = len(obs_t)
    bs = 4096
    policy.set_training_mode(True)
    for epoch in range(args.bc_epochs):
        perm = th.randperm(n, device=device)
        tot_a = tot_v = 0.0
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            dist = policy.get_distribution(obs_t[idx])
            mean = dist.distribution.mean
            values = policy.predict_values(obs_t[idx]).flatten()
            loss_a = F.mse_loss(mean, act_t[idx])
            loss_v = F.mse_loss(values, ret_t[idx])
            loss = loss_a + 0.5 * loss_v
            opt.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            tot_a += float(loss_a) * len(idx)
            tot_v += float(loss_v) * len(idx)
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == args.bc_epochs:
            print(f"  BC epoch {epoch + 1}/{args.bc_epochs}: action MSE "
                  f"{tot_a / n:.4f}, value MSE {tot_v / n:.4f}")
    policy.set_training_mode(False)
    return data


class BCRegularizer(BaseCallback):
    """Keep an imitation loss on the demonstrations during PPO (DAPG-style).

    Why: run stage2_bc_s0 (BC warm start, then plain PPO) peaked at 79%
    stage-2 success at 4M steps, then PPO steadily drifted away from the
    demonstrated behaviour (mostly throttle and roll) and fell to 32% by
    15M, with its own return falling too. An auxiliary behaviour-cloning
    term anchors the policy to the demonstrator while the RL gradient
    refines it, and fading the term out lets PPO move further away later.
    Reference: Rajeswaran et al. 2018 (DAPG), which decays the demo term
    the same way.

    How: after each rollout (i.e. alternating with every PPO update) take
    `n_batches` gradient steps on coef * MSE(policy mean, demo action),
    using PPO's own optimiser so the learning rate and Adam state are
    shared. Demo observations are stored raw and normalised with the
    *current* VecNormalize statistics each time, so they stay consistent
    with what the policy sees. coef decays linearly from `coef` to 0 over
    `decay_steps` environment steps.
    """

    def __init__(self, obs: np.ndarray, act: np.ndarray, venv, coef: float,
                 decay_steps: int, n_batches: int = 8, batch_size: int = 4096):
        super().__init__()
        self.obs_raw = obs
        self.act = act
        self.venv = venv
        self.coef0 = coef
        self.decay_steps = max(int(decay_steps), 1)
        self.n_batches = n_batches
        self.batch_size = batch_size
        self.rng = np.random.default_rng(0)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        import torch as th
        import torch.nn.functional as F

        frac = max(0.0, 1.0 - self.num_timesteps / self.decay_steps)
        coef = self.coef0 * frac
        self.logger.record("bc/coef", coef)
        if coef <= 0.0:
            return
        policy = self.model.policy
        policy.set_training_mode(True)
        total = 0.0
        for _ in range(self.n_batches):
            idx = self.rng.integers(0, len(self.obs_raw), self.batch_size)
            obs = self.venv.normalize_obs(self.obs_raw[idx]).astype(np.float32)
            obs_t = th.as_tensor(obs, device=policy.device)
            act_t = th.as_tensor(self.act[idx], device=policy.device)
            mean = policy.get_distribution(obs_t).distribution.mean
            loss_bc = F.mse_loss(mean, act_t)
            policy.optimizer.zero_grad()
            (coef * loss_bc).backward()
            th.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            policy.optimizer.step()
            total += float(loss_bc)
        policy.set_training_mode(False)
        self.logger.record("bc/action_mse", total / self.n_batches)


class BestModelSaver(BaseCallback):
    """Periodically evaluate on the *target* stage and keep the best policy.

    Why: in runs stage2_bc_s0 and stage2_bcreg_s0 the policy peaked part-way
    through training (79% and 87% stage-2 success on 300 episodes) and then
    PPO fine-tuning degraded it (final 32% and 1%). The final model is
    therefore not the result; the best evaluated policy is. This is ordinary
    early stopping / model selection on a held-out evaluation.

    How: every `every` environment steps, run `episodes` deterministic
    episodes on the full target stage (not the curriculum blend) in a
    separate set of envs, using a frozen copy of the training observation
    statistics. Seeds are the same at every evaluation, so successive
    scores are comparable. When the success rate beats the best so far,
    save best/model.zip and best/vecnormalize.pkl (evaluate.py finds the
    statistics next to the model automatically). Logs eval/success_rate.
    """

    def __init__(self, stage: str, out: Path, venv, every: int, episodes: int,
                 n_envs: int, seed: int, reward_cfg, gamma: float,
                 heading_obs: bool, residual: float = 0.0,
                 action_repeat: int = 1):
        super().__init__()
        self.stage = stage
        self.out = out / "best"
        self.train_venv = venv
        self.every = max(int(every), 1)
        self.episodes = episodes
        self.n_envs = max(1, min(n_envs, episodes))
        self.seed = seed + 10_000
        self.env_kwargs = dict(reward_cfg=reward_cfg, gamma=gamma,
                               heading_obs=heading_obs, residual=residual,
                               action_repeat=action_repeat)
        self.best = -1.0
        self.next_eval = self.every
        self.eval_venv = None

    def _on_training_start(self) -> None:
        raw = SubprocVecEnv([
            make_env(self.stage, self.seed, i, **self.env_kwargs)
            for i in range(self.n_envs)
        ])
        self.eval_venv = VecNormalize(raw, training=False, norm_obs=True,
                                      norm_reward=False, clip_obs=10.0)

    def _evaluate(self) -> float:
        import copy

        ev = self.eval_venv
        ev.obs_rms = copy.deepcopy(self.train_venv.obs_rms)
        quota = [self.episodes // self.n_envs
                 + (1 if i < self.episodes % self.n_envs else 0)
                 for i in range(self.n_envs)]
        done_count = [0] * self.n_envs
        catches = 0
        ev.seed(self.seed)
        obs = ev.reset()
        while any(d < q for d, q in zip(done_count, quota)):
            act, _ = self.model.predict(obs, deterministic=True)
            obs, _, dones, infos = ev.step(act)
            for i, d in enumerate(dones):
                if d and done_count[i] < quota[i]:
                    done_count[i] += 1
                    catches += int(infos[i].get("terminal_kind") == "catch")
        return catches / self.episodes

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.every
        rate = self._evaluate()
        self.logger.record("eval/success_rate", rate)
        if rate > self.best:
            self.best = rate
            self.out.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.out / "model"))
            self.train_venv.save(str(self.out / "vecnormalize.pkl"))
            (self.out / "info.json").write_text(json.dumps(
                {"steps": int(self.num_timesteps), "success_rate": rate,
                 "episodes": self.episodes, "stage": self.stage}, indent=2))
            print(f"\n[best] {self.stage}: {rate:.1%} at "
                  f"{self.num_timesteps:,} steps -> saved to {self.out}")
        else:
            print(f"\n[eval] {self.stage}: {rate:.1%} at "
                  f"{self.num_timesteps:,} steps (best {self.best:.1%})")
        self.logger.record("eval/best_success_rate", self.best)
        return True

    def _on_training_end(self) -> None:
        if self.eval_venv is not None:
            self.eval_venv.close()


class ControllerFade(BestModelSaver):
    """Hand control from the scripted controller to PPO, step by step.

    Why (2026-12-01): residual PPO at 10 Hz beats the controller (72.5% vs
    57.9% on stage 3), but the controller still flies most of the rocket.
    PPO from scratch gets 0%, so the controller cannot simply be removed.
    Here its weight w starts at 1 and is lowered by `step` each time the
    deterministic evaluation at the current w reaches `threshold`; if it
    does not, training continues at that w until it does. The executed
    action is clip(w * controller + s(w) * policy) with
    s(w) = residual + (1 - residual) * (1 - w) (make_residual), so at w = 0
    the policy flies alone with the full action range.

    Saves, for every weight reached, the best policy at that weight in
    fade/w<w>/ (model.zip, vecnormalize.pkl, info.json with
    controller_weight), plus best/ = best success at the LOWEST weight that
    still met the threshold. evaluate.py reads controller_weight from
    info.json. Logs fade/controller_weight and eval/success_rate.
    """

    def __init__(self, *a, step: float = 0.1, threshold: float = 0.6,
                 **kw):
        super().__init__(*a, **kw)
        self.step = step
        self.threshold = threshold
        self.weight = 1.0
        self.best_at_w: dict[float, float] = {}
        self.lowest_passed = None

    def _set_weight(self, w: float) -> None:
        self.weight = round(min(max(w, 0.0), 1.0), 6)
        self.train_venv.env_method("set_controller_weight", self.weight)
        self.eval_venv.env_method("set_controller_weight", self.weight)

    def _on_training_start(self) -> None:
        super()._on_training_start()
        self._set_weight(1.0)
        print(f"Controller fade: w 1.0 -> 0 in steps of {self.step}, "
              f"lowered when eval success >= {self.threshold:.0%} "
              f"({self.episodes} episodes every {self.every:,} steps)")

    def _save(self, folder: Path, rate: float) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save(str(folder / "model"))
        self.train_venv.save(str(folder / "vecnormalize.pkl"))
        (folder / "info.json").write_text(json.dumps(
            {"steps": int(self.num_timesteps), "success_rate": rate,
             "episodes": self.episodes, "stage": self.stage,
             "controller_weight": self.weight}, indent=2))

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.every
        w = self.weight
        rate = self._evaluate()
        self.logger.record("eval/success_rate", rate)
        self.logger.record("fade/controller_weight", w)
        tag = ""
        if rate > self.best_at_w.get(w, -1.0):
            self.best_at_w[w] = rate
            self._save(self.out.parent / "fade" / f"w{w:.2f}", rate)
            tag = " (best at this weight, saved)"
        print(f"\n[fade] w={w:.2f}: {rate:.1%} at {self.num_timesteps:,} "
              f"steps{tag}")
        if rate >= self.threshold:
            if self.lowest_passed is None or w < self.lowest_passed or (
                    w == self.lowest_passed and rate > self.best):
                self.lowest_passed = w
                self.best = rate
                self._save(self.out, rate)
                print(f"[best] lowest controller weight meeting "
                      f"{self.threshold:.0%}: w={w:.2f} ({rate:.1%})")
            if w > 0.0:
                self._set_weight(w - self.step)
                print(f"[fade] threshold met -> controller weight now "
                      f"{self.weight:.2f}")
        self.logger.record("eval/best_success_rate", max(self.best, 0.0))
        return True


def _controller_module():
    """The hand-coded controller module (rocketcatch/controller.py)."""
    from rocketcatch import controller

    return controller


def make_env(stage: str, seed: int, rank: int, reward_cfg=None,
             gamma: float = 0.995, heading_obs: bool = True,
             residual: float = 0.0, action_repeat: int = 1):
    def _init():
        # gamma MUST match the agent's discount. The shaping term is
        # gamma_env * Phi(s') - Phi(s); if gamma_env != gamma_agent the
        # telescoping breaks and leaves a residual (gamma_env - gamma_agent)
        # * Phi(s') per step. Every potential is <= 0, so with the old
        # default (0.99 env vs 0.995 agent) that residual paid ~0.01*|Phi|
        # per step for being in a BAD state -- tipping over and flying away
        # out-earned a clean descent on every stage harder than stage 0.
        env = RocketCatchEnv(
            stage, reward_cfg=reward_cfg, gamma=gamma,
            warn_on_bad_weights=(rank == 0), heading_obs=heading_obs,
        )
        if residual:
            # Residual RL: the controller flies, the policy adds a bounded
            # correction (see make_residual in the controller file).
            env = _controller_module().make_residual(env, residual)
        if action_repeat > 1:
            # Agent decides every action_repeat sim steps (see
            # make_action_repeat); the agent's gamma is gamma**action_repeat.
            env = _controller_module().make_action_repeat(
                env, action_repeat, gamma)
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
    p.add_argument(
        "--fuel-cost-scale", type=float, default=1.0,
        help="multiply the per-kg propellant cost. Below 1 (e.g. 0.25) on "
             "early stages makes braking cheap enough that the policy stops "
             "trading arrival speed for fuel.",
    )
    p.add_argument(
        "--anneal-vertical", default=None, metavar="START:END",
        help="anneal the catch vertical-speed tolerance from START to END "
             "m/s as success allows, e.g. 10:4 on stage0_descend",
    )
    p.add_argument(
        "--anneal-to", default=None, choices=sorted(CURRICULUM),
        help="blend catch tolerances and start conditions from --stage to "
             "this stage as success allows, e.g. stage1_hover",
    )
    p.add_argument("--curriculum-step", type=float, default=0.1,
                   help="progress added per --anneal-to advance")
    p.add_argument("--curriculum-start", type=float, default=0.0,
                   help="initial --anneal-to progress, e.g. 0.4 to continue "
                        "a run that stopped at 40%% (use with --init-from)")
    p.add_argument(
        "--w-horizontal", type=float, default=0.0,
        help="weight on the horizontal-aim shaping term (5 m scale). 0 keeps "
             "the original reward; ~10 sharpens radial aim at the plane.",
    )
    p.add_argument("--anneal-step", type=float, default=0.5,
                   help="m/s removed from the tolerance per tightening")
    p.add_argument("--anneal-threshold", type=float, default=0.3,
                   help="success rate over the window needed to tighten")
    p.add_argument("--anneal-window", type=int, default=400,
                   help="episodes per success-rate check")
    p.add_argument(
        "--no-heading-obs", dest="heading_obs", action="store_false",
        help="drop the body-frame target/velocity inputs (original 30-dim "
             "observation). Only for warm-starting from pre-2026-11-30 runs; "
             "without them the vehicle's heading is unobservable.",
    )
    p.add_argument(
        "--bc-episodes", type=int, default=0,
        help="behaviour-cloning warm start: roll out the hand-coded "
             "controller this many episodes and fit the policy to it before "
             "PPO (e.g. 2000). 0 disables. Fresh runs only, not --init-from.",
    )
    p.add_argument("--bc-epochs", type=int, default=30,
                   help="passes over the demonstration data")
    p.add_argument("--bc-action-noise", type=float, default=0.1,
                   help="noise added to executed demo actions (recorded "
                        "actions stay clean)")
    p.add_argument(
        "--bc-coef", type=float, default=0.0,
        help="keep a behaviour-cloning loss on the demonstrations during "
             "PPO with this starting weight (e.g. 1.0), fading linearly to 0. "
             "Needs --bc-episodes. 0 disables (plain PPO after the warm start).",
    )
    p.add_argument(
        "--bc-decay-steps", type=int, default=None,
        help="environment steps over which --bc-coef fades to 0 "
             "(default: all of --steps)",
    )
    p.add_argument("--bc-batches", type=int, default=8,
                   help="BC gradient steps (4096 samples each) per PPO update")
    p.add_argument(
        "--residual", type=float, default=0.0,
        help="residual RL: execute controller_action + RESIDUAL * policy "
             "action (e.g. 0.3). Starts at the hand-coded controller's "
             "performance; PPO learns a bounded correction. 0 disables.",
    )
    p.add_argument(
        "--action-repeat", type=int, default=1,
        help="hold each policy action for this many sim steps (e.g. 5 -> "
             "10 Hz decisions). Rewards inside the hold are discounted with "
             "--gamma and the agent uses gamma**action_repeat. 1 disables.",
    )
    p.add_argument(
        "--eval-every", type=int, default=500_000,
        help="evaluate on the target stage (--anneal-to, else --stage) every "
             "this many steps and keep the best policy in runs/<name>/best/. "
             "0 disables.",
    )
    p.add_argument("--eval-episodes", type=int, default=100,
                   help="episodes per periodic evaluation")
    p.add_argument(
        "--controller-fade", action="store_true",
        help="with --residual: start with controller weight 1 and lower it "
             "by --fade-step whenever the periodic evaluation (--eval-every, "
             "--eval-episodes) reaches --fade-threshold, so PPO takes over "
             "control. Saves runs/<name>/fade/w<weight>/ per weight.",
    )
    p.add_argument("--fade-step", type=float, default=0.1,
                   help="controller-weight decrement per passed evaluation")
    p.add_argument("--fade-threshold", type=float, default=0.6,
                   help="eval success needed before lowering the weight")
    p.add_argument("--force", action="store_true",
                   help="train even if the stage fails the feasibility check")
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
    if args.w_horizontal:
        reward_overrides["w_horizontal"] = args.w_horizontal
    if args.fuel_cost_scale != 1.0:
        reward_overrides["c_fuel"] = RewardConfig().c_fuel * args.fuel_cost_scale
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

    # The env's shaping uses --gamma per simulator step; with action repeat
    # the agent sees one decision per action_repeat steps, so its discount
    # (and VecNormalize's return estimate) is gamma**action_repeat.
    if args.action_repeat < 1:
        p.error("--action-repeat must be >= 1")
    if args.action_repeat > 1 and args.bc_episodes:
        p.error("--action-repeat is not supported with --bc-episodes "
                "(demonstrations are recorded per sim step); use --residual")
    agent_gamma = args.gamma ** args.action_repeat
    if args.action_repeat > 1:
        print(f"Action repeat {args.action_repeat}: agent gamma "
              f"{agent_gamma:.4f} per decision")

    venv = SubprocVecEnv(
        [
            make_env(args.stage, args.seed, i, reward_cfg, gamma=args.gamma,
                     heading_obs=args.heading_obs, residual=args.residual,
                     action_repeat=args.action_repeat)
            for i in range(args.n_envs)
        ]
    )
    # Normalising observations is one of the implementation details the PPO
    # ablation literature finds actually matters. Rewards are normalised too,
    # but clipped generously so the terminal catch bonus is not flattened
    # into the noise of the dense shaping terms.
    #
    # When warm-starting, the previous stage's normalisation statistics must
    # come with the weights. The policy was trained on inputs scaled by those
    # statistics; a fresh VecNormalize (mean 0, var 1) feeds it inputs on a
    # completely different scale, so the transferred policy is effectively
    # random at the start of the new stage.
    prev_vn = None
    if args.init_from:
        init_dir = Path(args.init_from).resolve().parent
        for cand in (init_dir / "vecnormalize.pkl",
                     init_dir.parent / "vecnormalize.pkl"):
            if cand.exists():
                prev_vn = cand
                break
    if prev_vn is not None:
        print(f"Loading normalisation statistics from {prev_vn}")
        venv = VecNormalize.load(str(prev_vn), venv)
        venv.training = True
        venv.norm_obs = True
        venv.norm_reward = True
        venv.gamma = agent_gamma
    else:
        if args.init_from:
            print("! No vecnormalize.pkl next to --init-from; starting "
                  "normalisation from scratch (transfer will be degraded)")
        venv = VecNormalize(
            venv, norm_obs=True, norm_reward=True, clip_obs=10.0,
            clip_reward=50.0, gamma=agent_gamma,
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
            # Override via custom_objects so the schedules are rebuilt from
            # these values; assigning model.learning_rate after load does not
            # touch the already-built lr_schedule.
            model = PPO.load(
                args.init_from, env=venv, device=args.device,
                tensorboard_log=str(out),
                custom_objects=dict(
                    learning_rate=args.lr,
                    gamma=agent_gamma,
                    gae_lambda=args.gae_lambda,
                    ent_coef=args.ent_coef,
                    n_epochs=args.n_epochs,
                    batch_size=args.batch_size,
                    clip_range=args.clip_range,
                ),
            )
        else:
            model = PPO(
                "MlpPolicy", venv,
                learning_rate=args.lr,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                gamma=agent_gamma,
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

    if args.bc_episodes:
        if args.init_from or args.algo != "ppo":
            p.error("--bc-episodes is for fresh PPO runs (no --init-from)")
        demos = bc_warm_start(model, venv, args, reward_overrides)
    if args.residual and args.bc_episodes:
        p.error("--residual and --bc-episodes are alternatives; use one")
    elif args.bc_coef:
        p.error("--bc-coef needs --bc-episodes (it reuses those demonstrations)")

    callbacks = []
    if args.bc_coef:
        callbacks.append(BCRegularizer(
            demos["obs"], demos["act"], venv, coef=args.bc_coef,
            decay_steps=args.bc_decay_steps or args.steps,
            n_batches=args.bc_batches,
        ))
    if args.anneal_to and args.anneal_vertical:
        p.error("use either --anneal-to or --anneal-vertical, not both")
    if args.anneal_to:
        callbacks.append(StageCurriculum(
            args.anneal_to, step=args.curriculum_step,
            start=args.curriculum_start,
            threshold=args.anneal_threshold, window=args.anneal_window,
        ))
    if args.anneal_vertical:
        a_start, a_end = (float(x) for x in args.anneal_vertical.split(":"))
        callbacks.append(VerticalToleranceAnneal(
            a_start, a_end, step=args.anneal_step,
            threshold=args.anneal_threshold, window=args.anneal_window,
        ))
    if args.controller_fade and not args.residual:
        p.error("--controller-fade needs --residual")
    if args.controller_fade and not args.eval_every:
        p.error("--controller-fade needs --eval-every > 0")
    if args.controller_fade and args.algo == "ppo":
        callbacks.append(ControllerFade(
            args.anneal_to or args.stage, out, venv, every=args.eval_every,
            episodes=args.eval_episodes, n_envs=args.n_envs, seed=args.seed,
            reward_cfg=reward_cfg, gamma=args.gamma,
            heading_obs=args.heading_obs, residual=args.residual,
            action_repeat=args.action_repeat,
            step=args.fade_step, threshold=args.fade_threshold,
        ))
    elif args.eval_every and args.algo == "ppo":
        callbacks.append(BestModelSaver(
            args.anneal_to or args.stage, out, venv, every=args.eval_every,
            episodes=args.eval_episodes, n_envs=args.n_envs, seed=args.seed,
            reward_cfg=reward_cfg, gamma=args.gamma,
            heading_obs=args.heading_obs, residual=args.residual,
            action_repeat=args.action_repeat,
        ))
    callbacks += [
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
    if (out / "best" / "info.json").exists():
        info = json.loads((out / "best" / "info.json").read_text())
        print(f"Best evaluated policy: {info['success_rate']:.1%} on "
              f"{info['stage']} at {info['steps']:,} steps -> {out / 'best'}")
        if "controller_weight" in info:
            print(f"  controller weight {info['controller_weight']:.2f} "
                  f"(per-weight policies in {out / 'fade'})")
    print(f"TensorBoard:  tensorboard --logdir {out}")


if __name__ == "__main__":
    main()
