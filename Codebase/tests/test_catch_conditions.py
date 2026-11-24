"""Terminal-condition evaluation tests.

The catch is adjudicated by a conjunction of seven clauses. These tests pin
down each clause independently, confirm the conjunction is strict, and verify
that velocities are measured relative to the *moving* grip rather than in the
inertial frame.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rocketcatch.config import DEG, CatchConditions, CatcherConfig, RocketConfig
from rocketcatch.geometry import (
    ArmState,
    CrossingState,
    arm_catch_point,
    azimuth_slew_time,
    evaluate_catch,
    quat_from_tilt,
    relative_geometry,
    stopping_distance,
)

CAT = CatcherConfig()
COND = CatchConditions()
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0])


def arms_at(yaw=0.0, radius=10.0, yaw_rate=0.0, radius_rate=0.0, closed=True):
    return ArmState(
        yaw=yaw,
        yaw_rate=yaw_rate,
        radius=radius,
        radius_rate=radius_rate,
        grip=CAT.grip_closed if closed else CAT.grip_open,
    )


def crossing_at(arms, dv=(0.0, 0.0, -1.0), tilt=0.0, omega=(0.0, 0.0, 0.0), offset=None):
    """Build a crossing state placed on the grip, with chosen perturbations."""
    pos = arm_catch_point(arms, CAT).copy()
    if offset is not None:
        pos = pos + np.asarray(offset, dtype=float)
    return CrossingState(
        fraction=0.5,
        pos=pos,
        vel=np.asarray(dv, dtype=float),
        quat=quat_from_tilt(tilt, 0.0) if tilt else UPRIGHT.copy(),
        omega=np.asarray(omega, dtype=float),
    )


class TestNominalCatch:
    def test_perfect_approach_succeeds(self):
        arms = arms_at()
        out = evaluate_catch(crossing_at(arms), arms, CAT, COND)
        assert out.success
        assert out.failed_clauses() == []

    def test_all_clauses_reported(self):
        arms = arms_at()
        out = evaluate_catch(crossing_at(arms), arms, CAT, COND)
        for flag in (
            out.vertical_speed_ok,
            out.lateral_speed_ok,
            out.radial_ok,
            out.azimuth_ok,
            out.tilt_ok,
            out.angular_rate_ok,
            out.grip_ok,
        ):
            assert flag is True

    @pytest.mark.parametrize("yaw", [0.0, 1.0, -2.0, 3.0])
    @pytest.mark.parametrize("radius", [6.0, 10.0, 14.0])
    def test_succeeds_anywhere_on_the_annulus(self, yaw, radius):
        """No preferred azimuth: the problem is rotationally symmetric."""
        arms = arms_at(yaw=yaw, radius=radius)
        assert evaluate_catch(crossing_at(arms), arms, CAT, COND).success


class TestVelocityClauses:
    @pytest.mark.parametrize("vz", [0.0, 1.0, 1.9, 2.0])
    def test_soft_vertical_arrival_accepted(self, vz):
        arms = arms_at()
        out = evaluate_catch(crossing_at(arms, dv=(0, 0, -vz)), arms, CAT, COND)
        assert out.vertical_speed_ok and out.success

    @pytest.mark.parametrize("vz", [2.1, 3.0, 5.0, 20.0])
    def test_hard_vertical_arrival_rejected(self, vz):
        """Above 2 m/s the dynamic load argument for ignoring contact fails."""
        arms = arms_at()
        out = evaluate_catch(crossing_at(arms, dv=(0, 0, -vz)), arms, CAT, COND)
        assert not out.vertical_speed_ok
        assert not out.success
        assert "vertical_speed" in out.failed_clauses()

    def test_lateral_tolerance_is_tighter_than_vertical(self):
        """Lateral motion scrapes the vehicle along arms with no compliance."""
        assert COND.max_lateral_speed < COND.max_vertical_speed
        arms = arms_at()
        out = evaluate_catch(crossing_at(arms, dv=(1.5, 0, -0.5)), arms, CAT, COND)
        assert not out.lateral_speed_ok

    def test_velocity_measured_relative_to_moving_grip(self):
        """An inertially-still vehicle is *not* safe against sweeping arms.

        The arms carry real momentum. A vehicle hovering motionless while the
        grip sweeps past at 3.5 m/s is a 3.5 m/s impact, and the terminal
        condition must say so. Measuring inertial velocity instead would
        silently accept these.
        """
        arms = arms_at(radius=10.0, yaw_rate=CAT.yaw_rate_max)
        out = evaluate_catch(crossing_at(arms, dv=(0, 0, 0)), arms, CAT, COND)
        assert out.lateral_speed == pytest.approx(3.5, abs=0.01)
        assert not out.lateral_speed_ok
        assert not out.success

    def test_matching_the_grip_velocity_succeeds(self):
        """Flying in formation with the sweeping grip is a valid catch."""
        arms = arms_at(radius=10.0, yaw_rate=CAT.yaw_rate_max)
        out = evaluate_catch(
            crossing_at(arms, dv=(0.0, 3.5, -1.0)), arms, CAT, COND
        )
        assert out.lateral_speed == pytest.approx(0.0, abs=1e-9)
        assert out.success

    def test_radial_arm_motion_also_counts(self):
        arms = arms_at(radius=10.0, radius_rate=CAT.ext_rate_max)
        out = evaluate_catch(crossing_at(arms, dv=(0, 0, -1)), arms, CAT, COND)
        assert out.lateral_speed == pytest.approx(2.0, abs=1e-9)
        assert not out.lateral_speed_ok


class TestPositionClauses:
    @pytest.mark.parametrize("dr", [0.0, 0.5, 0.99, 1.0])
    def test_small_radial_error_accepted(self, dr):
        arms = arms_at(yaw=0.0, radius=10.0)
        out = evaluate_catch(
            crossing_at(arms, offset=(dr, 0.0, 0.0)), arms, CAT, COND
        )
        assert out.radial_ok

    @pytest.mark.parametrize("dr", [1.5, 3.0, 8.0])
    def test_large_radial_error_rejected(self, dr):
        arms = arms_at(yaw=0.0, radius=10.0)
        out = evaluate_catch(
            crossing_at(arms, offset=(dr, 0.0, 0.0)), arms, CAT, COND
        )
        assert not out.radial_ok
        assert "radial" in out.failed_clauses()

    def test_azimuth_error_rejected(self):
        """Vehicle on the right radius but the wrong side of the tower."""
        arms = arms_at(yaw=0.0, radius=10.0)
        bad = 20.0 * DEG
        pos = np.array([10.0 * math.cos(bad), 10.0 * math.sin(bad), CAT.catch_altitude])
        cross = CrossingState(0.5, pos, np.array([0.0, 0.0, -1.0]), UPRIGHT.copy(), np.zeros(3))
        out = evaluate_catch(cross, arms, CAT, COND)
        assert not out.azimuth_ok
        assert out.radial_ok  # radius is fine; only azimuth is wrong

    def test_azimuth_error_uses_wrapping(self):
        """Near the +/-pi seam the error must stay small, not blow up to 2pi."""
        arms = arms_at(yaw=math.pi - 0.01, radius=10.0)
        th = -math.pi + 0.01
        pos = np.array([10 * math.cos(th), 10 * math.sin(th), CAT.catch_altitude])
        cross = CrossingState(0.5, pos, np.array([0.0, 0.0, -1.0]), UPRIGHT.copy(), np.zeros(3))
        out = evaluate_catch(cross, arms, CAT, COND)
        assert abs(out.azimuth_error) < 3.0 * DEG
        assert out.azimuth_ok


class TestAttitudeClauses:
    @pytest.mark.parametrize("deg", [0.0, 2.0, 4.9, 5.0])
    def test_small_tilt_accepted(self, deg):
        arms = arms_at()
        out = evaluate_catch(crossing_at(arms, tilt=deg * DEG), arms, CAT, COND)
        assert out.tilt_ok

    @pytest.mark.parametrize("deg", [6.0, 15.0, 45.0])
    def test_large_tilt_rejected(self, deg):
        """A tilted booster hits one arm first, concentrating the load."""
        arms = arms_at()
        out = evaluate_catch(crossing_at(arms, tilt=deg * DEG), arms, CAT, COND)
        assert not out.tilt_ok
        assert "tilt" in out.failed_clauses()

    def test_spin_rejected(self):
        arms = arms_at()
        fast = 20.0 * DEG
        out = evaluate_catch(
            crossing_at(arms, omega=(0.0, 0.0, fast)), arms, CAT, COND
        )
        assert not out.angular_rate_ok

    def test_angular_rate_uses_full_magnitude(self):
        """Rate is a vector norm: three small components can still fail."""
        arms = arms_at()
        c = 4.0 * DEG  # each component under the 5 deg/s limit
        out = evaluate_catch(crossing_at(arms, omega=(c, c, c)), arms, CAT, COND)
        assert out.angular_rate == pytest.approx(math.sqrt(3) * c, rel=1e-9)
        assert not out.angular_rate_ok


class TestGripClause:
    def test_open_grip_rejected_when_required(self):
        """Prevents flying a perfect approach through arms never closed."""
        arms = arms_at(closed=False)
        out = evaluate_catch(crossing_at(arms), arms, CAT, COND)
        assert not out.grip_ok
        assert not out.success

    def test_open_grip_tolerated_when_not_required(self):
        """Early curriculum stages do not require the grip."""
        arms = arms_at(closed=False)
        loose = CatchConditions(require_grip_closed=False)
        out = evaluate_catch(crossing_at(arms), arms, CAT, loose)
        assert out.grip_ok and out.success


class TestConjunction:
    def test_success_requires_every_clause(self):
        """One violation is enough to fail, however good the rest is."""
        arms = arms_at()
        perturbations = [
            dict(dv=(0, 0, -5.0)),
            dict(dv=(2.0, 0, -1.0)),
            dict(offset=(3.0, 0, 0)),
            dict(tilt=20.0 * DEG),
            dict(omega=(0, 0, 30.0 * DEG)),
        ]
        for kw in perturbations:
            out = evaluate_catch(crossing_at(arms, **kw), arms, CAT, COND)
            assert not out.success
            assert len(out.failed_clauses()) >= 1

    def test_multiple_failures_all_reported(self):
        """Diagnostics must not stop at the first violated clause."""
        arms = arms_at()
        out = evaluate_catch(
            crossing_at(arms, dv=(3.0, 0.0, -8.0), tilt=30.0 * DEG,
                        omega=(0, 0, 40.0 * DEG), offset=(5.0, 0, 0)),
            arms, CAT, COND,
        )
        failed = set(out.failed_clauses())
        assert {"vertical_speed", "lateral_speed", "radial", "tilt",
                "angular_rate"} <= failed


class TestRelativeGeometry:
    def test_on_target_has_zero_errors(self):
        arms = arms_at(yaw=0.7, radius=11.0)
        p = arm_catch_point(arms, CAT)
        rel = relative_geometry(p, np.zeros(3), arms, CAT)
        assert rel.radial_error == pytest.approx(0.0, abs=1e-9)
        assert rel.azimuth_error == pytest.approx(0.0, abs=1e-9)
        assert rel.height_error == pytest.approx(0.0, abs=1e-9)
        assert rel.distance_to_grip == pytest.approx(0.0, abs=1e-9)

    def test_height_error_sign(self):
        """Positive above the plane, so the policy can read 'how far to fall'."""
        arms = arms_at()
        above = relative_geometry(np.array([10.0, 0.0, 120.0]), np.zeros(3), arms, CAT)
        assert above.height_error == pytest.approx(70.0)

    def test_tower_axis_singularity_is_finite(self):
        """Directly over the tower the azimuth is undefined; stay finite."""
        arms = arms_at()
        rel = relative_geometry(
            np.array([0.0, 0.0, 100.0]), np.array([1.0, 1.0, -5.0]), arms, CAT
        )
        assert np.isfinite(rel.azimuth_error)
        assert np.isfinite(rel.radial_velocity)
        assert np.isfinite(rel.tangential_velocity)
        assert rel.radius == pytest.approx(0.0)

    def test_descent_gives_negative_vertical_velocity(self):
        arms = arms_at()
        rel = relative_geometry(
            np.array([10.0, 0.0, 100.0]), np.array([0.0, 0.0, -40.0]), arms, CAT
        )
        assert rel.vertical_velocity == pytest.approx(-40.0)


class TestFeasibilityDiagnostics:
    def test_stopping_distance_closed_form(self):
        assert stopping_distance(50.0, 18.4) == pytest.approx(50**2 / (2 * 18.4))

    def test_zero_speed_needs_no_distance(self):
        assert stopping_distance(0.0, 18.4) == 0.0

    def test_no_deceleration_is_infinite(self):
        assert stopping_distance(10.0, 0.0) == math.inf

    def test_nominal_descent_fits_available_altitude(self):
        """The task must be feasible at the chosen initial conditions.

        Arresting 50 m/s needs ~68 m against a 50 m catch plane and a
        200-300 m start, so there is margin -- but it is deliberately tight,
        which is what forces an early burn. If this ever fails, episodes are
        unwinnable and zero success rate would be the environment's fault
        rather than the policy's.
        """
        r = RocketConfig()
        need = stopping_distance(60.0, r.max_decel)
        available = 200.0 - CAT.catch_altitude
        assert need < available, f"need {need:.0f} m, have {available:.0f} m"

    def test_slew_time_closed_form(self):
        assert azimuth_slew_time(math.pi, 0.35) == pytest.approx(math.pi / 0.35)

    def test_slew_time_uses_shorter_direction(self):
        """350 deg of error is really 10 deg the other way."""
        assert azimuth_slew_time(350.0 * DEG, 0.35) == pytest.approx(
            10.0 * DEG / 0.35, rel=1e-6
        )
