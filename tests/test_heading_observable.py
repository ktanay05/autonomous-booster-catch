"""Regression test: the vehicle's heading must be observable.

Run with:

    python -m pytest tests/test_heading_observable.py -q

Background: before 2026-11-30 the observation held attitude only as the
body-frame gravity direction, plus world-frame velocities. Rotating the
vehicle about its long axis (it starts each episode at a random roll) left
the observation unchanged, yet the same gimbal command pushed it in a
different world direction, so the policy could not steer sideways. The fix
adds the target offset and relative velocity in the body frame.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rocketcatch.env import RocketCatchEnv  # noqa: E402
from rocketcatch.geometry import quat_from_tilt, quat_to_matrix  # noqa: E402
from rocketcatch.observation import HEADING_NAMES, observation_layout  # noqa: E402


def _obs_at_roll(roll: float, heading_obs: bool) -> np.ndarray:
    env = RocketCatchEnv("stage1_hover", gamma=0.995,
                         warn_on_bad_weights=False, heading_obs=heading_obs)
    env.reset(seed=3)
    pos = env.scene.position.copy()
    env.scene.set_booster(pos, quat_from_tilt(0.0, 0.0, roll=roll),
                          np.array([0.0, 0.0, -8.0]), np.zeros(3))
    env.scene.forward()
    return env._observe()


def test_roll_changes_observation_with_heading_obs():
    a = _obs_at_roll(0.0, heading_obs=True)
    b = _obs_at_roll(math.pi / 2, heading_obs=True)
    assert np.abs(a - b).max() > 1e-3, (
        "rolling the vehicle 90 deg left the observation unchanged; the "
        "heading is unobservable again"
    )


def test_legacy_layout_is_unchanged_without_heading_obs():
    # Old checkpoints rely on the original 30-dim layout.
    a = _obs_at_roll(0.0, heading_obs=False)
    assert a.shape == (observation_layout(False).total,)
    assert observation_layout(True).total == a.shape[0] + len(HEADING_NAMES)


def test_body_frame_target_matches_rotation():
    env = RocketCatchEnv("stage1_hover", gamma=0.995,
                         warn_on_bad_weights=False, heading_obs=True)
    env.reset(seed=5)
    obs = env._observe()
    layout = observation_layout(True)
    target_body = obs[layout.heading][:3] * 100.0  # SCALE_POSITION
    # Rotating back to world must recover the world-frame offset.
    r = quat_to_matrix(env.scene.quaternion)
    from rocketcatch.geometry import arm_catch_point
    expected = arm_catch_point(env.arms, env.cfg.catcher) - env.scene.position
    assert np.allclose(r @ target_body, expected, atol=1e-3)
