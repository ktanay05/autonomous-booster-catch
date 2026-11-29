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
        from rocketcatch.config import InitialConditions

        r, init = RocketConfig(), InitialConditions()
        # Read the worst case from config rather than hard-coding it, so the
        # test cannot silently pass after the vehicle or the initial
        # conditions are retuned.
        v_max = init.descent_speed_range[1]
        available = init.altitude_range[0] - CAT.catch_altitude
        need = stopping_distance(v_max, r.max_decel)
        assert need < available, (
            f"arresting {v_max:.0f} m/s needs {need:.0f} m but only "
            f"{available:.0f} m is available above the catch plane"
        )

    def test_slew_time_closed_form(self):
        assert azimuth_slew_time(math.pi, 0.35) == pytest.approx(math.pi / 0.35)

    def test_slew_time_uses_shorter_direction(self):
        """350 deg of error is really 10 deg the other way."""
        assert azimuth_slew_time(350.0 * DEG, 0.35) == pytest.approx(
            10.0 * DEG / 0.35, rel=1e-6
        )


class TestConfigurationFeasibility:
    """The configuration itself must describe an achievable task.

    These are the checks that would have caught a real failure: a 30 t
    vehicle with a 845 kN engine and a 40% throttle floor had minimum thrust
    exceeding weight, so it could never descend under power. Training ran to
    completion and reported 0/1000 catches at a 45.7 m/s median arrival. The
    policy was fine; the task was impossible.
    """

    def test_vehicle_can_descend_under_power(self):
        """Minimum thrust must be less than weight.

        Otherwise the vehicle accelerates upward whenever the engine is lit
        and can only descend by spending initial momentum.
        """
        r = RocketConfig()
        assert r.min_decel < 0.0, (
            f"minimum thrust gives {r.min_decel:+.2f} m/s^2; the vehicle "
            f"cannot descend (hover needs {r.hover_throttle:.1%} throttle "
            f"but the floor is {r.min_throttle:.1%})"
        )

    def test_vehicle_can_brake(self):
        r = RocketConfig()
        assert r.max_decel > 0.0 and r.max_twr > 1.0

    def test_authority_on_both_sides_of_hover(self):
        """Hover throttle must lie strictly inside the throttle range.

        This is what makes burn timing a decision rather than a forced
        outcome: the policy can choose to descend, hold, or brake.
        """
        r = RocketConfig()
        assert r.min_throttle < r.hover_throttle < 1.0

    def test_assert_controllable_passes(self):
        RocketConfig().assert_controllable()

    def test_assert_controllable_catches_underweight_vehicle(self):
        from dataclasses import replace

        bad = replace(RocketConfig(), mass=20_000.0)
        with pytest.raises(ValueError, match="cannot descend"):
            bad.assert_controllable()

    def test_assert_controllable_catches_underpowered_vehicle(self):
        from dataclasses import replace

        bad = replace(RocketConfig(), max_thrust=100_000.0)
        with pytest.raises(ValueError, match="cannot brake|cannot descend"):
            bad.assert_controllable()

    @pytest.mark.parametrize(
        "stage",
        ["stage1_hover", "stage2_fixed_azimuth", "stage3_full_catch", "stage4_noisy"],
    )
    def test_every_curriculum_stage_is_feasible(self, stage):
        from rocketcatch.config import get_stage

        problems = get_stage(stage).validate_feasibility()
        assert problems == [], f"{stage}: " + "; ".join(problems)

    def test_envelope_decel_within_vehicle_authority(self):
        """The shaping envelope must not command more braking than exists."""
        from rocketcatch.rewards import RewardConfig

        r, w = RocketConfig(), RewardConfig()
        assert w.envelope_decel < 0.75 * r.max_decel, (
            f"envelope commands {w.envelope_decel} m/s^2 against "
            f"{r.max_decel:.1f} available; no margin for disturbances"
        )


class TestThrottleMappingCentredOnHover:
    """Action 0 must hold altitude, not climb.

    PPO initialises its policy mean at zero, so whatever action 0 means is
    what a fresh policy does for its first thousands of episodes. Under a
    naive affine map onto [min_throttle, 1], action 0 was 70% throttle =
    +3.34 m/s^2: the initial policy climbed, tumbled tail-first (which is
    aerodynamically unstable), and left the envelope -- so it never sampled a
    descent and could not discover that descending earns reward.

    The asymmetry was unmistakable once measured: a scripted controller got
    27/40 catches on stage 0 while a 2M-step PPO policy got 0, commanding
    +0.85 throttle where hover is -0.59.
    """

    def test_zero_action_hovers(self):
        r = RocketConfig()
        accel = r.throttle_from_action(0.0) * r.max_thrust / r.mass - 9.80665
        assert accel == pytest.approx(0.0, abs=1e-9), (
            f"action 0 gives {accel:+.2f} m/s^2; a freshly initialised policy "
            f"will {'climb' if accel > 0 else 'fall'} rather than hold"
        )

    def test_endpoints_span_the_full_range(self):
        r = RocketConfig()
        assert r.throttle_from_action(-1.0) == pytest.approx(r.min_throttle)
        assert r.throttle_from_action(1.0) == pytest.approx(1.0)

    def test_monotonic(self):
        r = RocketConfig()
        vals = [r.throttle_from_action(u) for u in np.linspace(-1, 1, 41)]
        assert all(b >= a for a, b in zip(vals, vals[1:]))

    def test_negative_descends_positive_climbs(self):
        r = RocketConfig()
        g = 9.80665
        assert r.throttle_from_action(-0.5) * r.max_thrust / r.mass - g < 0
        assert r.throttle_from_action(+0.5) * r.max_thrust / r.mass - g > 0

    def test_clipped_outside_range(self):
        r = RocketConfig()
        assert r.throttle_from_action(-5.0) == pytest.approx(r.min_throttle)
        assert r.throttle_from_action(5.0) == pytest.approx(1.0)

    def test_decode_action_uses_the_centred_mapping(self):
        """The force model must use it too, not re-derive its own."""
        from rocketcatch.forces import GimbalState, decode_action

        r = RocketConfig()
        d = decode_action(
            np.zeros(6), GimbalState(), r, 0.02, arms_enabled=False
        )
        assert d.throttle_frac == pytest.approx(r.hover_throttle, abs=1e-9)
