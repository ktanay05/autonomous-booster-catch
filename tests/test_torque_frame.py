"""Regression test: the steering response must not depend on roll.

Run with:

    python -m pytest tests/test_torque_frame.py -q

Background: MuJoCo's xfrc_applied takes torque in the WORLD frame, but
env.py wrote the body-frame torque into it unrotated. The same gimbal
command then turned the vehicle about body -y at 0 deg roll, body -x at
90 deg, and body +y at 180 deg. Physically, a body-frame command must
produce the same body-frame angular response whatever the roll.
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
from rocketcatch.geometry import quat_from_tilt  # noqa: E402


def _body_rate_after_gimbal(roll_deg: float, tilt_deg: float = 0.0) -> np.ndarray:
    env = RocketCatchEnv("stage1_hover", gamma=0.995,
                         warn_on_bad_weights=False)
    env.reset(seed=3)
    env.scene.set_booster(
        env.scene.position.copy(),
        quat_from_tilt(math.radians(tilt_deg), 0.0, roll=math.radians(roll_deg)),
        np.array([0.0, 0.0, -5.0]), np.zeros(3),
    )
    env.scene.forward()
    action = np.zeros(6, dtype=np.float32)
    action[1] = 0.5
    for _ in range(10):
        env.step(action)
    return env.scene.angular_velocity.copy()


@pytest.mark.parametrize("roll_deg", [90.0, 180.0, -45.0])
def test_gimbal_response_is_roll_invariant(roll_deg):
    ref = _body_rate_after_gimbal(0.0)
    got = _body_rate_after_gimbal(roll_deg)
    assert np.linalg.norm(ref) > 1e-3
    assert np.allclose(got, ref, atol=0.05 * np.linalg.norm(ref)), (
        f"body-frame response at roll {roll_deg} deg was {got}, expected "
        f"{ref}; torque is probably being applied in the wrong frame"
    )
