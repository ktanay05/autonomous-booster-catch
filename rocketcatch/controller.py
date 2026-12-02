"""Hand-coded cascaded controller for the rocket-catch task.

Two uses:

  1. A **baseline**: a classical controller with full state access.
     Evaluate it on its own with:

         python scripts/run_controller.py --stage stage2_fixed_azimuth --episodes 200

  2. The **base controller** for residual RL (`make_residual`) and a
     **demonstrator** for behaviour-cloning warm starts
     (`collect_demonstrations`, used by train.py with --bc-episodes).

Structure (standard cascaded flight control):

  * Outer loop, horizontal: PD on the in-plane offset to the catch point,
    giving a desired horizontal acceleration (capped).
  * Outer loop, vertical: track a braking profile
    v(h) = sqrt(v_td^2 + 2*a*h), the same arrest profile the reward's
    envelope term uses, with a proportional speed loop.
  * Desired thrust vector = m * (a_horizontal, a_vertical + g); its direction
    (tilt-capped) is the attitude setpoint, its projection on the current
    body axis sets the throttle.
  * Inner loop, attitude: PD on the body-frame rotation error between the
    current and desired thrust axis, mapped onto the two gimbal channels.
    Roll rate is damped with the roll channel. Arms are left alone.

It reads the simulator state directly (true position, velocity, attitude),
so it is a privileged-information baseline.

Measured 2026-11-30 (after the torque-frame fix) with the first gains
(kp 0.25, amax 2.0, wn 1.5): stage0 100%, stage1 89/100, stage2 0/40 (the
horizontal loop oscillated by ~3 m/s). Retuned the same day to kp 0.3,
amax 1.2, wn 2.0: stage0 40/40, stage1 98/100, stage2 196/200. On the
pre-fix physics the first gains got 15% / 0%, which is how the torque-frame
bug was confirmed.

Stage 3 (arms live, added 2026-12-01): the arms track the rocket and the
descent profile is shaped by the remaining horizontal distance (see the
stage-3 gains). 18/24 on stage3_full_catch in testing; was 0/24 with the
stage-2 logic.
"""

from __future__ import annotations

import math

import numpy as np

from .env import RocketCatchEnv
from .geometry import (
    arm_catch_point,
    arm_catch_velocity,
    quat_to_matrix,
    wrap_to_pi,
)
from .rewards import RewardConfig

G = 9.81

DEFAULT_GAINS = dict(
    kp=0.3,       # horizontal position gain [1/s^2]
    kd=2.0,       # horizontal velocity gain [1/s]
    amax=1.2,     # horizontal acceleration cap [m/s^2]
    vtd=0.5,      # braking-profile speed at the catch plane [m/s]
    aenv=1.0,     # braking-profile deceleration [m/s^2]
    kv=4.0,       # vertical speed gain [1/s]
    tiltmax=12.0, # attitude setpoint tilt cap [deg]
    wn=2.0,       # attitude loop natural frequency [rad/s]
    # ---- Stage 3 only (arms enabled); ignored when the arms are frozen ----
    ky=3.0,       # arm yaw gain on the rocket's azimuth error [1/rad]
    kyd=1.0,      # arm yaw-rate damping [s/rad]
    ke=1.0,       # arm extension gain [1/m]
    rmarg=1.0,    # keep the arm radius this far inside [r_min, r_max] [m]
    cd=2.0,       # hold the descent back by cd x horizontal distance [-]
    h1=40.0,      # below this height use aenv, above it ahi [m]
    ahi=3.0,      # braking-profile deceleration above h1 [m/s^2]
    hs=20.0,      # "settle" height: softer steering below it [m]
    wn_end=1.2,   # attitude loop frequency below hs [rad/s]
    amax_end=0.8, # horizontal acceleration cap below hs [m/s^2]
)


def controller_action(env: RocketCatchEnv, gains: dict | None = None) -> np.ndarray:
    """Return a 6-D action in [-1, 1] for the env's current state."""
    p = DEFAULT_GAINS if gains is None else gains
    arms_live = bool(env.cfg.arms_enabled)
    r = env.cfg.rocket
    pos, vel = env.scene.position, env.scene.velocity
    w = env.scene.angular_velocity
    R = quat_to_matrix(env.scene.quaternion)
    tgt = arm_catch_point(env.arms, env.cfg.catcher)
    tgt_vel = arm_catch_velocity(env.arms, env.cfg.catcher)

    h = max(0.0, float(pos[2]) - env.cfg.catcher.catch_altitude)
    amax, wn = p["amax"], p["wn"]
    if arms_live:
        # Stage 3: the rocket starts 20-60 m out with full fuel limits.
        # Descend fast high up, gently below h1, and hold the descent back
        # while still far from the arms so it is over the catch point
        # before the plane; steer softly in the last hs metres.
        dh = float(np.linalg.norm(tgt[:2] - pos[:2]))
        h_eff = max(0.0, h - p["cd"] * dh)
        v2 = (p["vtd"] ** 2 + 2.0 * p["aenv"] * min(h_eff, p["h1"])
              + 2.0 * p["ahi"] * max(0.0, h_eff - p["h1"]))
        if h < p["hs"]:
            amax, wn = p["amax_end"], p["wn_end"]
    else:
        v2 = p["vtd"] ** 2 + 2.0 * p["aenv"] * h

    # Outer loop: horizontal
    a_h = p["kp"] * (tgt[:2] - pos[:2]) + p["kd"] * (tgt_vel[:2] - vel[:2])
    n = float(np.linalg.norm(a_h))
    if n > amax:
        a_h *= amax / n

    # Outer loop: vertical braking profile
    vz_des = -min(40.0, math.sqrt(v2))
    a_z = p["kv"] * (vz_des - float(vel[2]))

    force = r.mass * np.array([a_h[0], a_h[1], a_z + G])
    force[2] = max(force[2], 0.2 * r.mass * G)
    d = force / np.linalg.norm(force)
    tmax = math.radians(p["tiltmax"])
    if math.acos(min(1.0, d[2])) > tmax:
        hz = d[:2] / max(float(np.linalg.norm(d[:2])), 1e-9)
        d = np.array([hz[0] * math.sin(tmax), hz[1] * math.sin(tmax), math.cos(tmax)])

    # Throttle from thrust along the current body axis
    b = R[:, 2]
    f = float(np.dot(force, b)) / r.max_thrust
    f = min(max(f, r.min_throttle), 1.0)
    hov = r.hover_throttle
    u0 = (f - hov) / (1.0 - hov) if f >= hov else (f - hov) / (hov - r.min_throttle)

    # Inner loop: attitude, body frame
    err_b = R.T @ np.cross(b, d)
    alpha = wn ** 2 * err_b - 2.0 * 0.9 * wn * w
    auth = r.pitch_authority * f / hov

    a = np.zeros(6, dtype=np.float32)
    a[0] = np.clip(u0, -1.0, 1.0)
    a[1] = np.clip(-alpha[1] / auth, -1.0, 1.0)  # gimbal x -> body -y torque
    a[2] = np.clip(alpha[0] / auth, -1.0, 1.0)   # gimbal y -> body +x torque
    a[3] = np.clip(-3.0 * w[2], -1.0, 1.0)       # damp roll
    if arms_live:
        # Arms: swing to the rocket's azimuth, extend to its distance from
        # the tower (clamped inside the annulus). Grip is scheduled by env.
        c = env.cfg.catcher
        dx, dy = pos[0] - c.tower_offset[0], pos[1] - c.tower_offset[1]
        rd = min(max(math.hypot(dx, dy), c.r_min + p["rmarg"]),
                 c.r_max - p["rmarg"])
        ey = wrap_to_pi(math.atan2(dy, dx) - env.arms.yaw)
        a[4] = np.clip(p["ky"] * ey - p["kyd"] * env.arms.yaw_rate, -1.0, 1.0)
        a[5] = np.clip(p["ke"] * (rd - env.arms.radius)
                       - 0.3 * env.arms.radius_rate, -1.0, 1.0)
    return a


def make_residual(env, scale: float):
    """Residual-RL wrapper: the controller flies, the policy adds a correction.

    The executed action is clip(controller_action(env) + scale * policy_action).
    SB3 initialises the action head with gain 0.01, so training starts at
    the controller's own success rate, and the correction is bounded by
    `scale`, so PPO cannot drift far from a working controller. References:
    Silver et al. 2018 "Residual Policy Learning"; Johannink et al. 2019
    "Residual Reinforcement Learning for Robot Control".
    """
    import gymnasium as gym

    class _Residual(gym.Wrapper):
        def __init__(self, inner, k):
            super().__init__(inner)
            self.scale = float(k)
            # Controller weight w in [0, 1] (controller fade, 2026-12-01).
            # Executed action = clip(w * controller + s(w) * policy) with
            # s(w) = scale + (1 - scale) * (1 - w): at w = 1 this is the
            # plain residual above; at w = 0 the controller is gone and the
            # policy has the full [-1, 1] range on its own.
            self.controller_weight = 1.0
            self.reset_share_stats()

        def set_controller_weight(self, w):
            self.controller_weight = float(min(max(w, 0.0), 1.0))

        def policy_scale(self):
            w = self.controller_weight
            return self.scale + (1.0 - self.scale) * (1.0 - w)

        def reset_share_stats(self):
            self._abs_ctrl = 0.0
            self._abs_pol = 0.0
            self._n = 0

        def get_share_stats(self):
            """Mean |controller part| and |policy part| per action dim."""
            n = max(self._n, 1)
            return {"ctrl": self._abs_ctrl / n, "policy": self._abs_pol / n,
                    "steps": self._n}

        def step(self, action):
            w = self.controller_weight
            base = (w * controller_action(self.env.unwrapped)
                    if w > 0.0 else 0.0)
            corr = self.policy_scale() * np.asarray(action, dtype=np.float32)
            self._abs_ctrl += float(np.mean(np.abs(base)))
            self._abs_pol += float(np.mean(np.abs(corr)))
            self._n += 1
            a = np.clip(base + corr, -1.0, 1.0).astype(np.float32)
            return self.env.step(a)

    return _Residual(env, scale)


def make_action_repeat(env, k: int, gamma_env: float):
    """Hold each agent action for k simulator steps (decision rate / k).

    Rewards inside the hold are summed with the env's per-step discount,
    R = sum_i gamma_env**i * r_i, and the agent must use gamma_env**k per
    decision. This is the standard semi-MDP (options / frame-skip) form, so
    potential-based shaping still telescopes exactly. Combined with
    make_residual (applied first, i.e. inside), the controller still runs at
    the full rate and only the policy's correction is held.

    Why: with 50 Hz decisions a stage-3 episode is ~1,400 decisions and the
    catch is judged once at the end; per-step Gaussian exploration averages
    out before it moves the trajectory, so PPO's advantage estimates are
    mostly noise. Holding each correction for 0.1 s gives ~280 decisions,
    each long enough to change the outcome.
    """
    import gymnasium as gym

    class _Repeat(gym.Wrapper):
        def __init__(self, inner, k_, g_):
            super().__init__(inner)
            self.k = int(k_)
            self.g = float(g_)

        def step(self, action):
            total, disc = 0.0, 1.0
            for _ in range(self.k):
                obs, r, term, trunc, info = self.env.step(action)
                total += disc * float(r)
                disc *= self.g
                if term or trunc:
                    break
            return obs, total, term, trunc, info

    return _Repeat(env, k, gamma_env)


def _collect_worker(job: tuple) -> dict:
    """Run demonstration episodes in one process (multiprocessing target)."""
    (stage, seeds, progress_lo, progress_hi, target, gamma, reward_kwargs,
     heading_obs, action_noise) = job
    env = RocketCatchEnv(
        stage, reward_cfg=RewardConfig(**reward_kwargs), gamma=gamma,
        warn_on_bad_weights=False, heading_obs=heading_obs,
    )
    rng = np.random.default_rng(seeds[0] + 7919)
    obs_l, act_l, rew_l, done_l = [], [], [], []
    catches = 0
    for s in seeds:
        if target:
            env.set_curriculum_progress(rng.uniform(progress_lo, progress_hi), target)
        obs, _ = env.reset(seed=int(s))
        while True:
            a = controller_action(env)
            obs_l.append(obs)
            act_l.append(a)
            # Execute a perturbed action but record the clean one, so the
            # demonstrations cover the small mistakes a cloned policy makes.
            noisy = np.clip(a + action_noise * rng.standard_normal(6), -1, 1)
            obs, rew, term, trunc, info = env.step(noisy.astype(np.float32))
            rew_l.append(rew)
            done_l.append(term or trunc)
            if term or trunc:
                catches += int(info.get("terminal_kind") == "catch")
                break
    return dict(
        obs=np.asarray(obs_l, dtype=np.float32),
        act=np.asarray(act_l, dtype=np.float32),
        rew=np.asarray(rew_l, dtype=np.float32),
        done=np.asarray(done_l, dtype=bool),
        catches=catches,
        episodes=len(seeds),
    )


def collect_demonstrations(
    stage: str, episodes: int, seed: int, *, target: str | None = None,
    progress_range: tuple[float, float] = (0.0, 1.0), gamma: float = 0.995,
    reward_kwargs: dict | None = None, heading_obs: bool = True,
    action_noise: float = 0.1, workers: int = 8,
) -> dict:
    """Roll out the controller and return concatenated (obs, act, rew, done).

    With `target` set, each episode's task is blended toward that stage at a
    progress drawn uniformly from `progress_range`, so the demonstrations
    cover the whole curriculum the policy will train on.
    """
    import multiprocessing as mp

    seeds = np.arange(seed * 100_000, seed * 100_000 + episodes)
    chunks = [c for c in np.array_split(seeds, max(1, workers)) if len(c)]
    jobs = [
        (stage, list(c), progress_range[0], progress_range[1], target, gamma,
         reward_kwargs or {}, heading_obs, action_noise)
        for c in chunks
    ]
    # Workers only run CPU MuJoCo and never touch CUDA, so forking after
    # torch init is safe where fork is available (Linux); elsewhere the
    # platform default (spawn) works because this module is importable.
    method = "fork" if "fork" in mp.get_all_start_methods() else None
    ctx = mp.get_context(method)
    with ctx.Pool(len(jobs)) as pool:
        parts = pool.map(_collect_worker, jobs)
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("obs", "act", "rew", "done")}
    out["catches"] = sum(p["catches"] for p in parts)
    out["episodes"] = sum(p["episodes"] for p in parts)
    return out
