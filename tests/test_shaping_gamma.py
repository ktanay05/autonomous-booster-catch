"""Regression tests for the 2026-11-29 PPO divergence fix.

Run with:

    python -m pytest tests/test_shaping_gamma.py -q

Background: train.py built RocketCatchEnv without passing gamma, so the
potential shaping used 0.99 while PPO discounted at 0.995. Because every
potential is <= 0, the mismatch paid ~0.01*|Phi| per step for being in a bad
state, and a policy that tipped over earned more shaping than one that flew
straight. These tests pin that down.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rocketcatch.env import RocketCatchEnv  # noqa: E402
from rocketcatch.geometry import interpolate_crossing  # noqa: E402

AGENT_GAMMA = 0.995


def _discounted_shaping(stage: str, env_gamma: float, policy: str,
                        episodes: int = 4) -> float:
    env = RocketCatchEnv(stage, gamma=env_gamma, warn_on_bad_weights=False)
    totals = []
    for ep in range(episodes):
        env.reset(seed=ep)
        disc, total = 1.0, 0.0
        while True:
            a = np.zeros(6, dtype=np.float32)
            if policy == "tipover":
                a[0], a[1] = 0.3, 0.6  # throttle up, hard gimbal: tumble
            _, _, term, trunc, info = env.step(a)
            total += disc * info["reward_components"]["shaping_total"]
            disc *= AGENT_GAMMA
            if term or trunc:
                break
        totals.append(total)
    return float(np.mean(totals))


def test_make_env_passes_agent_gamma():
    train = pytest.importorskip("train")
    env = train.make_env("stage1_hover", seed=0, rank=1,
                         gamma=AGENT_GAMMA)()
    assert env.unwrapped.gamma == pytest.approx(AGENT_GAMMA)


@pytest.mark.parametrize("stage", ["stage1_hover", "stage3_full_catch"])
def test_tipping_over_does_not_pay_with_matched_gamma(stage):
    straight = _discounted_shaping(stage, AGENT_GAMMA, "zero")
    tipped = _discounted_shaping(stage, AGENT_GAMMA, "tipover")
    assert tipped < straight, (
        f"tipping over earned more shaping ({tipped:.1f}) than flying "
        f"straight ({straight:.1f}); check that env gamma matches PPO gamma"
    )


def test_crossing_interpolation_handles_quaternion_sign_flip():
    q = np.array([0.9, 0.1, 0.3, 0.3])
    q /= np.linalg.norm(q)
    zero = np.zeros(3)
    state = (zero, zero, q, zero)
    flipped = (zero, zero, -q, zero)
    out = interpolate_crossing(0.5, state, flipped)
    # Same rotation either side, so the blend must be that rotation.
    assert abs(float(np.dot(out.quat, q))) == pytest.approx(1.0, abs=1e-9)
