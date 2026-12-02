"""Catcher kinematics, catch-plane detection, and terminal-condition tests.

The crossing-detection tests are the most important in the suite. A fault
there corrupts the reward signal in a way that is indistinguishable from a
failure to learn, so it is tested against closed-form answers at the exact
step sizes the simulation uses.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rocketcatch.config import (
    DEG,
    CatchConditions,
    CatcherConfig,
    RocketConfig,
    SimConfig,
)
from rocketcatch.geometry import (
    ArmState,
    arm_catch_point,
    arm_catch_velocity,
    azimuth_slew_time,
    detect_crossing,
    evaluate_catch,
    in_reachable_set,
    interpolate_crossing,
    relative_geometry,
    step_arms,
    stopping_distance,
)

CAT = CatcherConfig()
SIM = SimConfig()
DT = SIM.control_dt  # 0.02 s
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0])


def fresh_arms(**kw) -> ArmState:
    base = dict(yaw=0.0, yaw_rate=0.0, radius=10.0, radius_rate=0.0, grip=CAT.grip_open)
    base.update(kw)
    return ArmState(**base)


# --------------------------------------------------------------------------
# Reachable set
# --------------------------------------------------------------------------


class TestReachableSet:
    def test_catch_point_altitude_is_fixed(self):
        """The arms have no vertical authority: z is invariant.

        The single most consequential constraint in the problem. If this ever
        fails, the task has silently become easier than the one proposed.
        """
        for yaw in np.linspace(-math.pi, math.pi, 17):
            for r in np.linspace(CAT.r_min, CAT.r_max, 9):
                p = arm_catch_point(fresh_arms(yaw=yaw, radius=r), CAT)
                assert p[2] == pytest.approx(CAT.catch_altitude, abs=1e-12)

    def test_catch_point_radius_matches_commanded(self):
        for r in (6.0, 8.5, 10.0, 14.0):
            for yaw in (0.0, 1.2, -2.7):
                p = arm_catch_point(fresh_arms(yaw=yaw, radius=r), CAT)
                assert math.hypot(p[0], p[1]) == pytest.approx(r, abs=1e-12)

    def test_annulus_membership(self):
        assert in_reachable_set(np.array([10.0, 0.0, 50.0]), CAT)
        assert in_reachable_set(np.array([0.0, 6.0, 50.0]), CAT)
        assert in_reachable_set(np.array([14.0, 0.0, 50.0]), CAT)
        # Inside the hole: the arms cannot retract past r_min.
        assert not in_reachable_set(np.array([2.0, 0.0, 50.0]), CAT)
        # Beyond full extension.
        assert not in_reachable_set(np.array([20.0, 0.0, 50.0]), CAT)

    def test_membership_ignores_altitude(self):
        """Membership is a horizontal test; altitude is the rocket's problem."""
        for z in (0.0, 50.0, 300.0):
            assert in_reachable_set(np.array([10.0, 0.0, z]), CAT)


# --------------------------------------------------------------------------
# Arm velocity
# --------------------------------------------------------------------------


class TestArmVelocity:
    def test_static_arms_are_still(self):
        assert np.allclose(arm_catch_velocity(fresh_arms(), CAT), 0.0)

    def test_pure_yaw_is_tangential(self):
        """v = r * omega, directed along the local azimuth."""
        arms = fresh_arms(yaw=0.0, radius=10.0, yaw_rate=0.35)
        v = arm_catch_velocity(arms, CAT)
        assert np.allclose(v, np.array([0.0, 3.5, 0.0]), atol=1e-12)

    def test_pure_extension_is_radial(self):
        arms = fresh_arms(yaw=0.0, radius=10.0, radius_rate=2.0)
        v = arm_catch_velocity(arms, CAT)
        assert np.allclose(v, np.array([2.0, 0.0, 0.0]), atol=1e-12)

    def test_vertical_component_always_zero(self):
        rng = np.random.default_rng(7)
        for _ in range(100):
            arms = fresh_arms(
                yaw=rng.uniform(-math.pi, math.pi),
                radius=rng.uniform(CAT.r_min, CAT.r_max),
                yaw_rate=rng.uniform(-0.35, 0.35),
                radius_rate=rng.uniform(-2.0, 2.0),
            )
            assert arm_catch_velocity(arms, CAT)[2] == 0.0

    def test_full_extension_sweep_exceeds_lateral_tolerance(self):
        """Arms at full rate and extension move faster than the catch allows.

        At r_max = 14 m and 0.35 rad/s the grip moves at ~4.9 m/s, far above
        the 1 m/s lateral tolerance. So the policy cannot merely *position*
        the arms -- it must also slow them before the catch instant. Easy to
        overlook if the arms are thought of as a static target.
        """
        arms = fresh_arms(radius=CAT.r_max, yaw_rate=CAT.yaw_rate_max)
        speed = np.linalg.norm(arm_catch_velocity(arms, CAT))
        assert speed > CatchConditions().max_lateral_speed
        assert speed == pytest.approx(4.9, abs=0.01)

    def test_matches_finite_difference(self):
        """Analytic grip velocity must agree with numerical differentiation."""
        rng = np.random.default_rng(8)
        h = 1e-7
        for _ in range(50):
            yaw = rng.uniform(-math.pi, math.pi)
            r = rng.uniform(CAT.r_min + 1, CAT.r_max - 1)
            yr = rng.uniform(-0.3, 0.3)
            rr = rng.uniform(-1.5, 1.5)
            p0 = arm_catch_point(fresh_arms(yaw=yaw, radius=r), CAT)
            p1 = arm_catch_point(
                fresh_arms(yaw=yaw + yr * h, radius=r + rr * h), CAT
            )
            numeric = (p1 - p0) / h
            analytic = arm_catch_velocity(
                fresh_arms(yaw=yaw, radius=r, yaw_rate=yr, radius_rate=rr), CAT
            )
            assert np.allclose(numeric, analytic, atol=1e-5)


# --------------------------------------------------------------------------
# Arm dynamics
# --------------------------------------------------------------------------


class TestStepArms:
    def test_frozen_arms_do_not_move(self):
        arms = fresh_arms(yaw=0.5, radius=9.0)
        for _ in range(100):
            step_arms(arms, np.array([1.0, 1.0, -1.0]), CAT, DT, frozen=True)
        assert arms.yaw == pytest.approx(0.5)
        assert arms.radius == pytest.approx(9.0)
        assert arms.yaw_rate == 0.0
        assert arms.radius_rate == 0.0

    def test_yaw_rate_never_exceeds_limit(self):
        arms = fresh_arms()
        for _ in range(500):
            step_arms(arms, np.array([1.0, 0.0, 0.0]), CAT, DT)
            assert abs(arms.yaw_rate) <= CAT.yaw_rate_max + 1e-12

    def test_yaw_acceleration_is_limited(self):
        """Rate cannot jump: the assembly is massive."""
        arms = fresh_arms()
        step_arms(arms, np.array([1.0, 0.0, 0.0]), CAT, DT)
        assert arms.yaw_rate == pytest.approx(CAT.yaw_accel_max * DT, rel=1e-9)

    def test_yaw_reaches_max_rate_in_expected_time(self):
        """Spin-up time is v_max / a_max, independent of timestep."""
        arms = fresh_arms()
        n = int(math.ceil(CAT.yaw_rate_max / (CAT.yaw_accel_max * DT)))
        for _ in range(n):
            step_arms(arms, np.array([1.0, 0.0, 0.0]), CAT, DT)
        assert arms.yaw_rate == pytest.approx(CAT.yaw_rate_max, rel=1e-6)

    def test_radius_clamped_to_travel(self):
        arms = fresh_arms(radius=10.0)
        for _ in range(2000):
            step_arms(arms, np.array([0.0, 1.0, 0.0]), CAT, DT)
            assert CAT.r_min - 1e-9 <= arms.radius <= CAT.r_max + 1e-9
        assert arms.radius == pytest.approx(CAT.r_max)

    def test_rate_zeroed_at_travel_stop(self):
        """Pinned arms must report zero rate, not a stale velocity.

        A nonzero radius_rate while physically stopped would leak into both
        the observation and the grip-velocity term used by the terminal
        condition, making a stationary grip look like a moving one.
        """
        arms = fresh_arms(radius=10.0)
        for _ in range(2000):
            step_arms(arms, np.array([0.0, 1.0, 0.0]), CAT, DT)
        assert arms.radius == pytest.approx(CAT.r_max)
        assert arms.radius_rate == 0.0
        for _ in range(2000):
            step_arms(arms, np.array([0.0, -1.0, 0.0]), CAT, DT)
        assert arms.radius == pytest.approx(CAT.r_min)
        assert arms.radius_rate == 0.0

    def test_grip_clamped(self):
        arms = fresh_arms()
        for _ in range(1000):
            step_arms(arms, np.array([0.0, 0.0, -1.0]), CAT, DT)
            assert CAT.grip_closed - 1e-9 <= arms.grip <= CAT.grip_open + 1e-9
        assert arms.grip == pytest.approx(CAT.grip_closed)

    def test_yaw_stays_wrapped(self):
        arms = fresh_arms()
        for _ in range(3000):
            step_arms(arms, np.array([1.0, 0.0, 0.0]), CAT, DT)
            assert -math.pi - 1e-9 <= arms.yaw < math.pi + 1e-9

    def test_slew_time_for_180_degrees(self):
        """The headline timing number: ~9 s to swing through 180 deg.

        This is what forces the policy to commit to a catch azimuth early,
        and it is the mechanism behind the error-allocation behaviour the
        project sets out to study. Includes spin-up, so it is slightly
        longer than the idealised pi / yaw_rate_max.
        """
        arms = fresh_arms(yaw=0.0)
        steps = 0
        while arms.yaw < math.pi - 0.05 and steps < 5000:
            prev = arms.yaw
            step_arms(arms, np.array([1.0, 0.0, 0.0]), CAT, DT)
            if arms.yaw < prev:  # wrapped past +pi
                break
            steps += 1
        elapsed = steps * DT
        assert 9.0 <= elapsed <= 10.5, f"180 deg slew took {elapsed:.2f} s"


# --------------------------------------------------------------------------
# Crossing detection -- the critical path
# --------------------------------------------------------------------------


class TestDetectCrossing:
    def test_no_crossing_when_above(self):
        assert detect_crossing(100.0, 90.0, 50.0) is None

    def test_no_crossing_when_below(self):
        assert detect_crossing(40.0, 30.0, 50.0) is None

    def test_upward_crossing_ignored(self):
        """Climbing back through the plane is not a catch attempt."""
        assert detect_crossing(40.0, 60.0, 50.0) is None

    def test_midpoint_crossing(self):
        assert detect_crossing(51.0, 49.0, 50.0) == pytest.approx(0.5)

    def test_quarter_crossing(self):
        assert detect_crossing(50.5, 48.5, 50.0) == pytest.approx(0.25)

    def test_starting_exactly_on_plane(self):
        assert detect_crossing(50.0, 49.0, 50.0) == pytest.approx(0.0)

    def test_fraction_always_in_unit_interval(self):
        rng = np.random.default_rng(9)
        for _ in range(2000):
            zb = rng.uniform(50.0, 55.0)
            za = rng.uniform(45.0, 50.0 - 1e-9)
            f = detect_crossing(zb, za, 50.0)
            assert f is not None and 0.0 <= f <= 1.0

    @pytest.mark.parametrize("v", [1.0, 2.0, 5.0, 20.0, 50.0, 80.0])
    def test_fast_descent_is_never_missed(self, v):
        """The bug this machinery exists to prevent.

        Stepping a trajectory through the catch plane at any realistic
        descent rate must register exactly one crossing. A pointwise
        |z - z_catch| < tol test would miss these: at 50 m/s the vehicle
        advances 1 m per control step, straddling any tight tolerance.
        """
        z = 80.0
        crossings = 0
        for _ in range(int(60.0 / (v * DT)) + 10):
            z_next = z - v * DT
            if detect_crossing(z, z_next, 50.0) is not None:
                crossings += 1
            z = z_next
        assert crossings == 1

    def test_interpolated_altitude_is_exact_for_constant_velocity(self):
        """Under constant velocity, interpolation is exact, not approximate."""
        for v in (2.0, 17.0, 50.0):
            zb = 50.0 + 0.3 * v * DT
            za = zb - v * DT
            f = detect_crossing(zb, za, 50.0)
            assert zb + f * (za - zb) == pytest.approx(50.0, abs=1e-12)


class TestInterpolateCrossing:
    def _states(self):
        before = (
            np.array([10.0, 0.0, 51.0]),
            np.array([0.0, 0.0, -2.0]),
            UPRIGHT.copy(),
            np.array([0.0, 0.0, 0.0]),
        )
        after = (
            np.array([10.0, 0.0, 49.0]),
            np.array([0.0, 0.0, -2.0]),
            UPRIGHT.copy(),
            np.array([0.0, 0.0, 0.0]),
        )
        return before, after

    def test_midpoint_interpolation(self):
        b, a = self._states()
        c = interpolate_crossing(0.5, b, a)
        assert c.pos[2] == pytest.approx(50.0)
        assert c.vel[2] == pytest.approx(-2.0)

    def test_endpoints_recovered(self):
        b, a = self._states()
        assert np.allclose(interpolate_crossing(0.0, b, a).pos, b[0])
        assert np.allclose(interpolate_crossing(1.0, b, a).pos, a[0])

    def test_quaternion_stays_normalised(self):
        """Linear quaternion blending shortens the vector; renormalise."""
        rng = np.random.default_rng(10)
        for _ in range(200):
            q0, q1 = rng.normal(size=4), rng.normal(size=4)
            q0 /= np.linalg.norm(q0)
            q1 /= np.linalg.norm(q1)
            b = (np.zeros(3), np.zeros(3), q0, np.zeros(3))
            a = (np.ones(3), np.ones(3), q1, np.zeros(3))
            c = interpolate_crossing(rng.uniform(0, 1), b, a)
            assert np.linalg.norm(c.quat) == pytest.approx(1.0, abs=1e-12)

    def test_interpolation_error_under_gravity_is_negligible(self):
        """Linear interpolation is accurate enough over one control step.

        The true trajectory curves under acceleration, so linear
        interpolation carries error ~ a*dt^2/8. At 20 ms and 1 g that is
        ~0.25 mm -- four orders of magnitude inside the 1 m positional
        tolerance, which is what justifies not using a proper root-find.
        """
        g = 9.80665
        v0, z0 = -5.0, 50.0 + 5.0 * DT * 0.5
        z1 = z0 + v0 * DT - 0.5 * g * DT**2
        f = detect_crossing(z0, z1, 50.0)
        assert f is not None
        z_lin = z0 + f * (z1 - z0)
        t = f * DT
        z_true = z0 + v0 * t - 0.5 * g * t**2
        assert abs(z_lin - z_true) < 1e-3
