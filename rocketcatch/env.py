"""Gymnasium environment for the rocket-catch task.

Ties together the MuJoCo scene, the force model, the catcher kinematics, the
observation assembly, and the reward. This module owns the episode lifecycle
and the termination logic; the physics and geometry live in their own modules
so they can be tested without constructing an environment.

---- Step ordering ----

The order of operations within `step` is load-bearing:

  1. Snapshot the pre-step state (needed for both potential shaping and the
     crossing interpolation).
  2. Decode the action into a wrench and advance the arms.
  3. Integrate physics for `frame_skip` substeps.
  4. Check for a catch-plane crossing across the whole control step, and if
     one occurred, interpolate the state to the crossing instant and
     adjudicate the catch there.
  5. Compute the reward from the pre- and post-step potentials.

Step 4 must span the entire control step rather than each substep: a catch is
a single event, and testing each substep separately would both cost time and
risk double-counting. Crucially, it must *interpolate* -- at 50 m/s the
vehicle advances 1 m per control step, so a pointwise altitude test would
straddle the catch plane and discard valid catches.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .config import TaskConfig, get_stage
from .forces import GimbalState, decode_action, world_wrench
from .geometry import (
    ArmState,
    detect_crossing,
    evaluate_catch,
    interpolate_crossing,
    quat_to_matrix,
    relative_geometry,
    quat_from_tilt,
    step_arms,
    tilt_angle,
)
from .observation import build_observation, observation_layout
from .rewards import RewardConfig, compute_reward, potential
from .scene import RocketCatchScene


class RocketCatchEnv(gym.Env):
    """Joint rocket-and-catcher control as a Gymnasium environment.

    A single policy commands both the descending booster and the catcher
    arms, with the terminal condition expressed as a relative state between
    them.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        cfg: TaskConfig | str | None = None,
        reward_cfg: RewardConfig | None = None,
        gamma: float = 0.99,
        render_mode: str | None = None,
        warn_on_bad_weights: bool = True,
        heading_obs: bool = True,
    ) -> None:
        super().__init__()

        if cfg is None:
            cfg = get_stage("stage3_full_catch")
        elif isinstance(cfg, str):
            cfg = get_stage(cfg)
        self.cfg = cfg
        self.reward_cfg = reward_cfg or RewardConfig()
        self.gamma = gamma
        self.render_mode = render_mode

        # Surface reward misconfiguration before a run rather than after it.
        if warn_on_bad_weights:
            for msg in self.reward_cfg.validate():
                import warnings

                warnings.warn(f"reward weights: {msg}", RuntimeWarning, stacklevel=2)

        self.scene = RocketCatchScene(cfg)
        self.gimbal = GimbalState()
        self.arms = ArmState()

        # heading_obs adds body-frame target and relative-velocity inputs so
        # the vehicle's heading is observable (see observation.HEADING_NAMES).
        # False reproduces the original 30-dim layout for old checkpoints.
        self.heading_obs = heading_obs
        layout = observation_layout(heading_obs)
        self.obs_slices = layout
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(layout.total,), dtype=np.float32
        )
        # Six actuators: throttle, gimbal x2, roll, arm yaw rate, arm
        # extension rate. The grip is scheduled from approach geometry rather
        # than commanded, because a policy given a grip channel satisfies the
        # require_grip_closed clause trivially by holding it shut.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )

        self.fuel_remaining = cfg.rocket.propellant_budget
        self.step_count = 0
        self._renderer: Any = None
        self._last_breakdown: Any = None

    # ----------------------------------------------------------------- #
    # Episode lifecycle
    # ----------------------------------------------------------------- #

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        rng = self.np_random
        init, cat = self.cfg.init, self.cfg.catcher

        # ---- Vehicle initial state ----
        altitude = rng.uniform(*init.altitude_range)
        radius = rng.uniform(*init.radial_range)
        azimuth = rng.uniform(*init.azimuth_range)
        pos = np.array(
            [
                cat.tower_offset[0] + radius * math.cos(azimuth),
                cat.tower_offset[1] + radius * math.sin(azimuth),
                altitude,
            ]
        )

        descent = rng.uniform(*init.descent_speed_range)
        lateral = rng.uniform(*init.lateral_speed_range)
        lat_dir = rng.uniform(-math.pi, math.pi)
        vel = np.array(
            [
                lateral * math.cos(lat_dir),
                lateral * math.sin(lat_dir),
                -descent,
            ]
        )

        tilt = rng.uniform(*init.tilt_range)
        tilt_az = rng.uniform(-math.pi, math.pi)
        quat = quat_from_tilt(tilt, tilt_az, roll=rng.uniform(-math.pi, math.pi))

        rate_mag = rng.uniform(*init.angular_rate_range)
        rate_dir = rng.normal(size=3)
        rate_dir /= max(np.linalg.norm(rate_dir), 1e-9)
        omega = rate_mag * rate_dir

        # ---- Arm initial state ----
        self.arms = ArmState(
            yaw=rng.uniform(*init.arm_yaw_range),
            yaw_rate=0.0,
            radius=(
                init.arm_radius_init
                if init.arm_radius_init is not None
                else 0.5 * (cat.r_min + cat.r_max)
            ),
            radius_rate=0.0,
            grip=cat.grip_open,
        )

        self.scene.reset()
        self.scene.set_booster(pos, quat, vel, omega)
        self.scene.set_arms(self.arms.yaw, self.arms.radius, self.arms.grip)
        self.scene.forward()

        self.gimbal.reset()
        self.fuel_remaining = self.cfg.rocket.propellant_budget
        self.step_count = 0
        self._last_breakdown = None

        return self._observe(), {"stage": self.cfg.name}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        cfg, sim = self.cfg, self.cfg.sim
        dt = sim.control_dt

        # ---- 1. Snapshot pre-step state ----
        pos0 = self.scene.position.copy()
        vel0 = self.scene.velocity.copy()
        quat0 = self.scene.quaternion.copy()
        omega0 = self.scene.angular_velocity.copy()
        phi_before = self._potential()

        # ---- 2. Decode action, advance arms ----
        decoded = decode_action(
            action, self.gimbal, cfg.rocket, dt, cfg.arms_enabled
        )
        # Pad the 2-channel arm action to the 3 channels step_arms expects,
        # supplying the scheduled grip command as the third.
        grip_cmd = self._grip_schedule()
        arm_cmd = np.array(
            [decoded.arm_action[0], decoded.arm_action[1], grip_cmd]
        )
        step_arms(self.arms, arm_cmd, cfg.catcher, dt, frozen=not cfg.arms_enabled)
        self.scene.set_arms(self.arms.yaw, self.arms.radius, self.arms.grip)
        self.scene.set_arm_rates(self.arms.yaw_rate, self.arms.radius_rate)

        # ---- 3. Integrate ----
        force_world, torque_body = world_wrench(
            decoded, quat0, vel0, cfg.aero, cfg.rocket, omega_body=omega0
        )
        self.scene.data.xfrc_applied[self.scene.booster_bid, :3] = force_world
        # xfrc_applied takes BOTH force and torque in the world frame. Writing
        # the body-frame torque here directly (as before 2026-11-30) rotated
        # the gimbal's steering response by the vehicle's roll angle: at 180
        # deg roll a correction command turned the vehicle the wrong way.
        self.scene.data.xfrc_applied[self.scene.booster_bid, 3:] = (
            quat_to_matrix(quat0) @ torque_body
        )
        mujoco.mj_step(self.scene.model, self.scene.data, nstep=sim.frame_skip)

        self.fuel_remaining -= decoded.throttle_frac * cfg.rocket.mdot_max * dt
        self.step_count += 1

        pos1 = self.scene.position.copy()
        vel1 = self.scene.velocity.copy()
        quat1 = self.scene.quaternion.copy()
        omega1 = self.scene.angular_velocity.copy()

        # ---- 4. Catch-plane crossing, with interpolation ----
        terminated = False
        truncated = False
        terminal_kind = ""
        outcome = None

        fraction = detect_crossing(
            float(pos0[2]), float(pos1[2]), cfg.catcher.catch_altitude
        )
        if fraction is not None:
            crossing = interpolate_crossing(
                fraction,
                (pos0, vel0, quat0, omega0),
                (pos1, vel1, quat1, omega1),
            )
            outcome = evaluate_catch(
                crossing, self.arms, cfg.catcher, cfg.catch
            )
            terminal_kind = "catch_attempt"
            terminated = True

        # Other terminal conditions, checked only if no catch attempt
        # occurred -- a crossing is the decisive event for the episode.
        if not terminated:
            terminal_kind, terminated, truncated = self._check_termination(pos1)

        # ---- 5. Reward ----
        phi_after = self._potential()
        breakdown = compute_reward(
            phi_before=phi_before,
            phi_after=phi_after,
            throttle_frac=decoded.throttle_frac,
            gimbal=decoded.gimbal_actual,
            arm_action=decoded.arm_action,
            terminal_kind=terminal_kind,
            outcome=outcome,
            cfg=self.reward_cfg,
            rocket=cfg.rocket,
            dt=dt,
            gamma=self.gamma,
            arms_enabled=cfg.arms_enabled,
        )
        self._last_breakdown = breakdown

        info: dict[str, Any] = {"reward_components": breakdown.as_dict()}
        if terminal_kind:
            info["terminal_kind"] = breakdown.terminal_kind
            info["is_success"] = bool(outcome and outcome.success)
            if outcome is not None:
                info["catch"] = {
                    "success": outcome.success,
                    "failed_clauses": outcome.failed_clauses(),
                    "vertical_speed": outcome.vertical_speed,
                    "lateral_speed": outcome.lateral_speed,
                    "radial_error": outcome.radial_error,
                    "azimuth_error": outcome.azimuth_error,
                    "tilt": outcome.tilt,
                    "angular_rate": outcome.angular_rate,
                    "crossing_fraction": crossing.fraction,
                }
            info["fuel_used"] = cfg.rocket.propellant_budget - self.fuel_remaining
            info["flight_time"] = self.step_count * dt

        return self._observe(), breakdown.total, terminated, truncated, info

    # ----------------------------------------------------------------- #
    # Termination
    # ----------------------------------------------------------------- #

    def _check_termination(self, pos: np.ndarray) -> tuple[str, bool, bool]:
        """Evaluate non-catch terminal conditions.

        Returns (kind, terminated, truncated). Timeout is reported as
        `truncated` per the Gymnasium convention, which matters because a
        correct PPO implementation bootstraps the value function on a
        truncation but not on a termination -- conflating them biases the
        value estimate for every episode that runs out the clock.
        """
        cfg, sim = self.cfg, self.cfg.sim

        if pos[2] <= 0.0:
            return "crash", True, False

        horizontal = math.hypot(
            pos[0] - cfg.catcher.tower_offset[0],
            pos[1] - cfg.catcher.tower_offset[1],
        )
        if horizontal > sim.world_radius or pos[2] > sim.max_altitude:
            return "out_of_bounds", True, False

        if cfg.fuel_limited and self.fuel_remaining <= 0.0:
            return "fuel_exhausted", True, False

        if self.step_count >= sim.max_episode_steps:
            return "timeout", False, True

        return "", False, False

    # ----------------------------------------------------------------- #
    # Helpers
    # ----------------------------------------------------------------- #

    def set_max_vertical_speed(self, value: float) -> float:
        """Override the catch vertical-speed tolerance [m/s] mid-training.

        Used by the tolerance-annealing curriculum in scripts/train.py.
        Returns the value now in force. Configs are frozen dataclasses, so
        the task config is rebuilt rather than mutated.
        """
        catch = dataclasses.replace(
            self.cfg.catch, max_vertical_speed=float(value)
        )
        self.cfg = dataclasses.replace(self.cfg, catch=catch)
        return self.cfg.catch.max_vertical_speed

    def set_curriculum_progress(self, progress: float, target_stage: str) -> float:
        """Blend this env's task toward another stage [progress 0..1].

        Interpolates every numeric catch tolerance and every initial-condition
        range linearly between the stage this env was built with (progress 0)
        and `target_stage` (progress 1). The on/off settings (arms enabled,
        grip required) switch to the target's as soon as progress > 0.
        Everything else -- vehicle, catcher, fuel limits -- stays as built. Takes effect on the next catch
        evaluation and the next reset. Used by the curriculum in train.py.
        """
        if not hasattr(self, "_curriculum_base"):
            self._curriculum_base = self.cfg
        base = self._curriculum_base
        target = get_stage(target_stage)
        t = min(max(float(progress), 0.0), 1.0)

        def lerp(a, b):
            if isinstance(a, bool) or a is None or b is None:
                return a
            if isinstance(a, tuple):
                return tuple(lerp(x, y) for x, y in zip(a, b))
            if isinstance(a, (int, float)):
                return (1.0 - t) * a + t * b
            return a

        def blend(a, b):
            changes = {
                f.name: lerp(getattr(a, f.name), getattr(b, f.name))
                for f in dataclasses.fields(a)
            }
            return dataclasses.replace(a, **changes)

        catch = blend(base.catch, target.catch)
        arms_enabled = base.arms_enabled
        if t > 0.0:
            # On/off settings cannot be interpolated. Blending toward a stage
            # with live arms (stage 3) must switch the arms and the grip
            # clause on straight away; otherwise the curriculum would only
            # widen the start states while the arms stayed frozen, and the
            # policy would never practise the actual stage-3 task.
            arms_enabled = target.arms_enabled
            catch = dataclasses.replace(
                catch, require_grip_closed=target.catch.require_grip_closed
            )
        self.cfg = dataclasses.replace(
            base,
            arms_enabled=arms_enabled,
            catch=catch,
            init=blend(base.init, target.init),
        )
        return t

    def _grip_schedule(self) -> float:
        """Grip command, scheduled from approach geometry.

        Closes when the vehicle is near the catch plane and roughly aligned,
        opens otherwise. Deliberately not a policy action: an explicit grip
        channel lets the policy hold the jaws shut for the whole episode and
        satisfy the require_grip_closed clause without ever coordinating,
        which would make the clause meaningless.

        Returns a rate command in [-1, 1]; negative closes.
        """
        rel = relative_geometry(
            self.scene.position, self.scene.velocity, self.arms, self.cfg.catcher
        )
        close_window = (
            rel.height_error < 15.0
            and abs(rel.radial_error) < 3.0
            and abs(rel.azimuth_error) < 20.0 * math.pi / 180.0
        )
        return -1.0 if close_window else 1.0

    def _potential(self) -> dict[str, float]:
        rel = relative_geometry(
            self.scene.position, self.scene.velocity, self.arms, self.cfg.catcher
        )
        return potential(
            rel, self.scene.quaternion, self.arms, self.reward_cfg,
            self.cfg.catcher, omega=self.scene.angular_velocity,
        )

    def _observe(self) -> np.ndarray:
        rc = self.reward_cfg
        return build_observation(
            pos=self.scene.position,
            vel=self.scene.velocity,
            quat=self.scene.quaternion,
            omega=self.scene.angular_velocity,
            gimbal=self.gimbal.deflection,
            arms=self.arms,
            fuel_remaining=self.fuel_remaining,
            time_elapsed=self.step_count * self.cfg.sim.control_dt,
            cfg=self.cfg,
            envelope_decel=rc.envelope_decel,
            envelope_v_max=rc.envelope_v_max,
            envelope_v_touchdown=rc.envelope_v_touchdown,
            heading_obs=self.heading_obs,
        )

    # ----------------------------------------------------------------- #
    # Rendering
    # ----------------------------------------------------------------- #

    def render(self) -> np.ndarray | None:
        """Render a frame. Requires MUJOCO_GL=glfw on this machine."""
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.scene.model, 480, 640)
        self._renderer.update_scene(self.scene.data)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
