"""Attitude and angle-handling tests.

Validated against closed form, not against the implementation, so that a
regression in `geometry` cannot be hidden by a matching regression here.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rocketcatch.config import DEG
from rocketcatch.geometry import (
    body_axis,
    gravity_in_body,
    quat_from_tilt,
    quat_multiply,
    quat_to_matrix,
    tilt_angle,
    wrap_to_pi,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


class TestQuaternionBasics:
    def test_identity_is_identity_matrix(self):
        assert np.allclose(quat_to_matrix(IDENTITY), np.eye(3))

    def test_matrix_is_orthonormal(self):
        """Any unit quaternion must map to a rotation: R^T R = I, det = +1."""
        rng = np.random.default_rng(0)
        for _ in range(200):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            r = quat_to_matrix(q)
            assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
            assert np.isclose(np.linalg.det(r), 1.0, atol=1e-12)

    def test_quarter_turn_about_z(self):
        """A +90 deg rotation about z sends x_hat to y_hat."""
        h = 0.5 * (math.pi / 2)
        q = np.array([math.cos(h), 0.0, 0.0, math.sin(h)])
        assert np.allclose(
            quat_to_matrix(q) @ np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            atol=1e-12,
        )

    def test_multiply_matches_matrix_product(self):
        """Hamilton product must agree with composition of rotations."""
        rng = np.random.default_rng(1)
        for _ in range(100):
            a, b = rng.normal(size=4), rng.normal(size=4)
            a /= np.linalg.norm(a)
            b /= np.linalg.norm(b)
            assert np.allclose(
                quat_to_matrix(quat_multiply(a, b)),
                quat_to_matrix(a) @ quat_to_matrix(b),
                atol=1e-12,
            )

    def test_body_axis_is_third_column(self):
        rng = np.random.default_rng(2)
        for _ in range(100):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            assert np.allclose(body_axis(q), quat_to_matrix(q)[:, 2], atol=1e-12)


class TestTilt:
    def test_upright_has_zero_tilt(self):
        assert tilt_angle(IDENTITY) == pytest.approx(0.0, abs=1e-12)

    def test_roll_does_not_register_as_tilt(self):
        """Rotation about the body axis leaves the vehicle upright.

        This is the property that makes tilt the right attitude error for a
        catch: a spinning but vertical booster is upright, and tilt must say
        so. An Euler-angle error metric would not.
        """
        for roll in (0.0, 0.5, 1.0, math.pi, 2.0):
            h = 0.5 * roll
            q = np.array([math.cos(h), 0.0, 0.0, math.sin(h)])
            assert tilt_angle(q) == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize("deg", [1.0, 5.0, 10.0, 45.0, 90.0, 135.0, 179.0])
    def test_recovers_commanded_tilt(self, deg):
        """quat_from_tilt and tilt_angle must be mutual inverses in magnitude."""
        for az in (0.0, 1.0, -2.5, math.pi):
            q = quat_from_tilt(deg * DEG, az)
            assert tilt_angle(q) == pytest.approx(deg * DEG, abs=1e-9)

    def test_tilt_independent_of_roll_component(self):
        """Adding roll to a tilted attitude must not change the tilt."""
        for roll in (0.0, 0.7, -1.3, math.pi):
            q = quat_from_tilt(12.0 * DEG, 0.4, roll=roll)
            assert tilt_angle(q) == pytest.approx(12.0 * DEG, abs=1e-9)

    def test_inverted_vehicle(self):
        """A 180 deg flip must read as pi, not wrap around to zero."""
        q = quat_from_tilt(math.pi, 0.0)
        assert tilt_angle(q) == pytest.approx(math.pi, abs=1e-7)


class TestGravityInBody:
    def test_upright_sees_gravity_down_body_axis(self):
        """Upright, the accelerometer reads -z in its own frame."""
        assert np.allclose(
            gravity_in_body(IDENTITY), np.array([0.0, 0.0, -1.0]), atol=1e-12
        )

    def test_always_unit_length(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            assert np.linalg.norm(gravity_in_body(q)) == pytest.approx(1.0, abs=1e-12)

    def test_z_component_encodes_tilt(self):
        """The body-z component is -cos(tilt).

        This is why the representation is sufficient for the policy: tilt is
        recoverable from it directly, with no trigonometric branch and no
        discontinuity anywhere on SO(3).
        """
        for deg in (0.0, 7.0, 23.0, 61.0, 90.0, 120.0):
            q = quat_from_tilt(deg * DEG, 0.9)
            assert gravity_in_body(q)[2] == pytest.approx(
                -math.cos(deg * DEG), abs=1e-9
            )

    def test_continuous_across_azimuth_wrap(self):
        """No jump as the tilt direction sweeps through +/- pi.

        The motivating property for feeding this to the network instead of
        Euler angles: a vehicle leaning at +179.9 deg and one at -179.9 deg
        are in nearly the same attitude, and the observation must reflect
        that rather than jumping across the full range.
        """
        eps = 1e-4
        a = gravity_in_body(quat_from_tilt(10.0 * DEG, math.pi - eps))
        b = gravity_in_body(quat_from_tilt(10.0 * DEG, -math.pi + eps))
        assert np.linalg.norm(a - b) < 1e-3


class TestWrapToPi:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            (0.0, 0.0),
            (math.pi, -math.pi),  # half-open at +pi: exactly 180 deg -> -pi
            (-math.pi, -math.pi),
            (3.0 * math.pi, -math.pi),
            (2.0 * math.pi, 0.0),
            (-2.0 * math.pi, 0.0),
            (math.pi / 2, math.pi / 2),
            (-math.pi / 2, -math.pi / 2),
        ],
    )
    def test_known_values(self, raw, expected):
        assert wrap_to_pi(raw) == pytest.approx(expected, abs=1e-12)

    def test_always_in_range(self):
        rng = np.random.default_rng(4)
        vals = rng.uniform(-100.0, 100.0, size=2000)
        wrapped = wrap_to_pi(vals)
        assert np.all(wrapped >= -math.pi - 1e-12)
        assert np.all(wrapped < math.pi + 1e-12)

    def test_preserves_angle_modulo_two_pi(self):
        rng = np.random.default_rng(5)
        vals = rng.uniform(-50.0, 50.0, size=500)
        diff = (vals - wrap_to_pi(vals)) / (2.0 * math.pi)
        assert np.allclose(diff, np.round(diff), atol=1e-9)

    def test_near_wrap_difference_is_small(self):
        """The bug this function exists to prevent.

        A vehicle at +179 deg and arms at -179 deg are 2 deg apart, not 358.
        Without wrapping, the azimuth error term would command a full-rate
        slew the wrong way around the circle.
        """
        err = wrap_to_pi(179.0 * DEG - (-179.0 * DEG))
        assert abs(err) == pytest.approx(2.0 * DEG, abs=1e-9)
