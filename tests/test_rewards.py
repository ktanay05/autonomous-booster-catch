"""Reward function tests.

The central test is `TestPolicyInvariance`: potential-based shaping must
telescope so that total shaping over a trajectory depends only on its
endpoints, never on the path or its duration. That property is the entire
justification for shaping rather than penalising, and it is what makes
loitering unprofitable, so it is verified numerically rather than assumed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rocketcatch.config import DEG, CatcherConfig, RocketConfig, SimConfig
from rocketcatch.geometry import (
    ArmState,
    CatchOutcome,
    relative_geometry,
    quat_from_tilt,
)
from rocketcatch.rewards import (
    RewardConfig,
    RewardBreakdown,
    compute_reward,
    potential,
    rate_costs,
    shaping_increment,
    terminal_reward,
)

CAT = CatcherConfig()
ROCKET = RocketConfig()
SIM = SimConfig()
CFG = RewardConfig()
DT = SIM.control_dt
GAMMA = 0.99
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0])


def arms_at(yaw=0.0, radius=10.0, **kw):
    return ArmState(yaw=yaw, radius=radius, grip=CAT.grip_open, **kw)


def phi_at(pos, vel, quat=UPRIGHT, arms=None):
    arms = arms or arms_at()
    rel = relative_geometry(np.asarray(pos, float), np.asarray(vel, float), arms, CAT)
    return potential(rel, quat, arms, CFG, CAT)


class TestWeightValidation:
    def test_default_weights_pass(self):
        assert RewardConfig().validate() == []

    def test_small_bonus_flagged(self):
        """A catch bonus below the accumulable cost is the classic failure."""
        w = RewardConfig(catch_bonus=20.0).validate()
        assert any("below the worst-case" in m for m in w)

    def test_thin_margin_flagged(self):
        """Flag a bonus that only barely clears the accumulable cost."""
        worst = (
            RewardConfig().c_fuel * ROCKET.propellant_budget
            + RewardConfig().c_time * SIM.max_episode_steps
        )
        w = RewardConfig(catch_bonus=1.2 * worst).validate()
        assert any("margin is thin" in m for m in w)

    def test_soft_bounds_penalty_flagged(self):
        """Softer bounds than crash teaches deliberate flyaway."""
        w = RewardConfig(bounds_penalty=-10.0, crash_penalty=-100.0).validate()
        assert any("fly out of bounds" in m for m in w)

    def test_large_arm_cost_flagged(self):
        """Over-penalised arms park, collapsing the project's contribution."""
        w = RewardConfig(c_arms=0.5).validate()
        assert any("parked" in m for m in w)

    def test_zero_time_cost_flagged(self):
        """Without a time cost, path-independent shaping makes hovering free."""
        w = RewardConfig(c_time=0.0).validate()
        assert any("no explicit cost" in m for m in w)


class TestPotentialShape:
    def test_bounded(self):
        """Each term must stay bounded regardless of how extreme the state.

        An unbounded potential would make the shaping increment scale with
        the initial standoff, so the effective learning rate would depend on
        the initial condition.
        """
        rng = np.random.default_rng(11)
        for _ in range(500):
            pos = rng.uniform(-400, 400, 3)
            pos[2] = rng.uniform(0, 600)
            vel = rng.uniform(-100, 100, 3)
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            for key, val in phi_at(pos, vel, q).items():
                assert -2.0 * max(
                    CFG.w_position, CFG.w_velocity, CFG.w_attitude, CFG.w_alignment
                ) <= val <= 1e-9, f"{key} unbounded: {val}"

    def test_potential_improves_toward_target(self):
        """Closing on the grip must raise the position potential."""
        arms = arms_at()
        far = phi_at([80.0, 0.0, 200.0], [0, 0, -40], arms=arms)["position"]
        near = phi_at([10.0, 0.0, 55.0], [0, 0, -3], arms=arms)["position"]
        assert near > far

    def test_upright_is_best_attitude(self):
        p_up = phi_at([10, 0, 60], [0, 0, -2], UPRIGHT)["attitude"]
        for deg in (10.0, 45.0, 90.0, 170.0):
            p_tilt = phi_at([10, 0, 60], [0, 0, -2], quat_from_tilt(deg * DEG, 0))[
                "attitude"
            ]
            assert p_up > p_tilt

    def test_attitude_potential_is_zero_when_upright(self):
        assert phi_at([10, 0, 60], [0, 0, -2], UPRIGHT)["attitude"] == pytest.approx(
            0.0, abs=1e-12
        )

    def test_alignment_improves_as_azimuth_matches(self):
        arms = arms_at(yaw=0.0, radius=10.0)
        aligned = phi_at([10.0, 0.0, 60.0], [0, 0, -2], arms=arms)["alignment"]
        th = 90.0 * DEG
        off = phi_at(
            [10 * math.cos(th), 10 * math.sin(th), 60.0], [0, 0, -2], arms=arms
        )["alignment"]
        assert aligned > off

    def test_velocity_term_is_proximity_gated(self):
        """High speed far out must be nearly free.

        The vehicle has to descend fast initially to arrive inside the time
        limit. A speed penalty that bites at altitude would teach it to crawl
        down and time out.
        """
        arms = arms_at()
        far_fast = phi_at([60.0, 0.0, 280.0], [0, 0, -60], arms=arms)["velocity"]
        near_fast = phi_at([10.0, 0.0, 55.0], [0, 0, -60], arms=arms)["velocity"]
        assert near_fast < far_fast
        assert abs(far_fast) < 0.4 * abs(near_fast)

    def test_slow_near_target_is_best(self):
        arms = arms_at()
        slow = phi_at([10.0, 0.0, 52.0], [0, 0, -1.0], arms=arms)["velocity"]
        fast = phi_at([10.0, 0.0, 52.0], [0, 0, -30.0], arms=arms)["velocity"]
        assert slow > fast


class TestPolicyInvariance:
    """Potential shaping must telescope: path and duration cannot matter.

    This is the property that prevents a loitering optimum, and the reason
    the dense terms are shaped rather than penalised.
    """

    def _total_shaping(self, trajectory):
        total = 0.0
        for a, b in zip(trajectory[:-1], trajectory[1:]):
            inc = shaping_increment(phi_at(*a), phi_at(*b), GAMMA)
            total += sum(inc.values())
        return total

    def test_telescopes_to_endpoints(self):
        """Sum of increments equals gamma^T Phi(end) - Phi(start).

        Verified with gamma = 1 so the identity is exact; with gamma < 1 the
        discounting is a per-step factor that the closed form below would
        have to replicate term by term.
        """
        traj = [
            ([60.0, 10.0, 250.0], [0, 0, -50]),
            ([45.0, 8.0, 200.0], [0, 0, -45]),
            ([30.0, 5.0, 150.0], [0, 0, -35]),
            ([18.0, 2.0, 100.0], [0, 0, -20]),
            ([10.0, 0.0, 60.0], [0, 0, -5]),
            ([10.0, 0.0, 50.0], [0, 0, -1.5]),
        ]
        total = 0.0
        for a, b in zip(traj[:-1], traj[1:]):
            total += sum(shaping_increment(phi_at(*a), phi_at(*b), 1.0).values())
        closed = sum(phi_at(*traj[-1]).values()) - sum(phi_at(*traj[0]).values())
        assert total == pytest.approx(closed, abs=1e-9)

    def test_detour_earns_no_extra_shaping(self):
        """A wandering path to the same endpoint earns the same shaping.

        The direct contradiction of a per-step position penalty, under which
        the detour would be strictly worse. Here they are identical, so the
        policy is free to choose the path on its real merits (propellant,
        attitude margin) rather than to minimise accumulated penalty.
        """
        start, end = ([50.0, 0.0, 200.0], [0, 0, -40]), ([10.0, 0.0, 55.0], [0, 0, -3])
        direct = [start, ([30.0, 0.0, 120.0], [0, 0, -20]), end]
        detour = [
            start,
            ([70.0, 40.0, 180.0], [0, 0, -20]),
            ([60.0, -30.0, 150.0], [0, 0, -25]),
            ([25.0, 15.0, 100.0], [0, 0, -15]),
            end,
        ]
        a = sum(
            sum(shaping_increment(phi_at(*p), phi_at(*q), 1.0).values())
            for p, q in zip(direct[:-1], direct[1:])
        )
        b = sum(
            sum(shaping_increment(phi_at(*p), phi_at(*q), 1.0).values())
            for p, q in zip(detour[:-1], detour[1:])
        )
        assert a == pytest.approx(b, abs=1e-9)

    def test_loitering_earns_no_shaping(self):
        """Hovering in place accumulates zero shaping, at any duration.

        With gamma = 1 a stationary state gives Phi(s) - Phi(s) = 0 exactly,
        so the only thing that accrues while loitering is the time cost. That
        is what makes hovering strictly unprofitable rather than a safe way
        to avoid risk.
        """
        state = ([12.0, 0.0, 70.0], [0.0, 0.0, 0.0])
        for n in (1, 10, 100, 1000):
            total = sum(
                sum(shaping_increment(phi_at(*state), phi_at(*state), 1.0).values())
                for _ in range(n)
            )
            assert total == pytest.approx(0.0, abs=1e-9)

    def test_discounted_loitering_is_negative(self):
        """With gamma < 1 hovering actively loses value.

        gamma*Phi - Phi = (gamma-1)*Phi, and Phi < 0, so the increment is
        positive... which would reward hovering. Confirm the magnitude is
        small relative to the time cost, so c_time still dominates.
        """
        state = ([12.0, 0.0, 70.0], [0.0, 0.0, 0.0])
        inc = sum(shaping_increment(phi_at(*state), phi_at(*state), GAMMA).values())
        # Compared against the full per-step cost of loitering, which is
        # dominated by propellant: the engine cannot throttle below 40%, so
        # station-keeping burns ~122 kg/s whether the policy wants to or not.
        idle_cost = CFG.c_time + CFG.c_fuel * ROCKET.min_throttle * ROCKET.mdot_max * DT
        assert abs(inc) < idle_cost, (
            f"idle shaping drift {inc:.4f} exceeds the {idle_cost:.4f} "
            "per-step cost of loitering; hovering would be profitable"
        )


class TestRateCosts:
    def test_fuel_cost_tracks_throttle(self):
        lo = rate_costs(0.4, np.zeros(2), np.zeros(3), CFG, ROCKET, DT, True)["fuel"]
        hi = rate_costs(1.0, np.zeros(2), np.zeros(3), CFG, ROCKET, DT, True)["fuel"]
        assert hi > lo > 0

    def test_full_budget_cost_matches_design(self):
        """Burning the whole tank must cost the ~80 that validate() assumes."""
        burn_time = ROCKET.propellant_budget / ROCKET.mdot_max
        steps = int(burn_time / DT)
        total = sum(
            rate_costs(1.0, np.zeros(2), np.zeros(3), CFG, ROCKET, DT, True)["fuel"]
            for _ in range(steps)
        )
        assert total == pytest.approx(CFG.c_fuel * ROCKET.propellant_budget, rel=0.01)

    def test_time_cost_is_constant(self):
        for frac in (0.4, 0.7, 1.0):
            c = rate_costs(frac, np.zeros(2), np.zeros(3), CFG, ROCKET, DT, True)
            assert c["time"] == CFG.c_time

    def test_time_cost_stays_below_catch_bonus(self):
        """The clock must never outweigh succeeding.

        With no episode time limit the cap is long (90 s), so a per-step cost
        that was fine for a 30 s episode can now accumulate past the catch
        bonus and make a quick failure beat a patient success.
        """
        total = CFG.c_time * SIM.max_episode_steps
        assert total < 0.5 * CFG.catch_bonus, (
            f"max accrued time cost {total:.0f} is more than half the "
            f"{CFG.catch_bonus:.0f} catch bonus"
        )

    def test_arm_cost_zero_when_arms_frozen(self):
        """Frozen-arm stages must not be charged for arm effort."""
        c = rate_costs(
            0.5, np.zeros(2), np.array([1.0, 1.0, 1.0]), CFG, ROCKET, DT, False
        )
        assert c["arms"] == 0.0

    def test_arm_cost_positive_when_commanded(self):
        c = rate_costs(
            0.5, np.zeros(2), np.array([1.0, -1.0, 0.0]), CFG, ROCKET, DT, True
        )
        assert c["arms"] > 0

    def test_gimbal_cost_uses_cone_magnitude(self):
        """Cost on the deflection norm, not per-axis, matching the cone limit."""
        c = rate_costs(
            0.5, np.array([0.6, 0.8]), np.zeros(3), CFG, ROCKET, DT, True
        )
        assert c["gimbal"] == pytest.approx(CFG.c_gimbal * 1.0 * DT, rel=1e-9)


class TestTerminalReward:
    def _outcome(self, success):
        return CatchOutcome(
            success=success,
            vertical_speed_ok=success, lateral_speed_ok=success,
            radial_ok=success, azimuth_ok=success, tilt_ok=success,
            angular_rate_ok=success, grip_ok=success,
            vertical_speed=1.0, lateral_speed=0.5, radial_error=0.1,
            azimuth_error=0.01, tilt=0.01, angular_rate=0.01,
        )

    def test_no_terminal_on_normal_step(self):
        assert terminal_reward("", None, CFG) == (0.0, "")

    def test_catch_pays_bonus(self):
        r, label = terminal_reward("catch_attempt", self._outcome(True), CFG)
        assert r == CFG.catch_bonus and label == "catch"

    def test_miss_pays_penalty(self):
        r, label = terminal_reward("catch_attempt", self._outcome(False), CFG)
        assert r == CFG.miss_penalty and label == "miss"

    def test_near_miss_beats_crash(self):
        """A miss at the right altitude is better than hitting the ground.

        The gradient between them is usable information: it tells the policy
        that getting to the catch plane at all is progress.
        """
        miss, _ = terminal_reward("catch_attempt", self._outcome(False), CFG)
        crash, _ = terminal_reward("crash", None, CFG)
        assert miss > crash

    def test_flyaway_no_better_than_crash(self):
        bounds, _ = terminal_reward("out_of_bounds", None, CFG)
        crash, _ = terminal_reward("crash", None, CFG)
        assert bounds <= crash

    def test_catch_attempt_requires_outcome(self):
        with pytest.raises(ValueError):
            terminal_reward("catch_attempt", None, CFG)

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError):
            terminal_reward("exploded", None, CFG)


class TestComputeReward:
    def _call(self, terminal_kind="", outcome=None, **kw):
        defaults = dict(
            phi_before=phi_at([30.0, 0.0, 150.0], [0, 0, -30]),
            phi_after=phi_at([28.0, 0.0, 145.0], [0, 0, -28]),
            throttle_frac=0.6,
            gimbal=np.array([0.1, 0.0]),
            arm_action=np.array([0.2, 0.0, 0.0]),
            terminal_kind=terminal_kind,
            outcome=outcome,
            cfg=CFG, rocket=ROCKET, dt=DT, gamma=GAMMA, arms_enabled=True,
        )
        defaults.update(kw)
        return compute_reward(**defaults)

    def test_components_sum_to_total(self):
        b = self._call()
        assert b.total == pytest.approx(
            b.shaping_total - b.cost_total + b.terminal, abs=1e-12
        )

    def test_breakdown_is_fully_itemised(self):
        """Every component must be individually logged.

        Logging only the scalar sum makes loitering, controlled destruction
        and parked arms undiagnosable -- they are distinguishable only by
        their signature across components.
        """
        d = self._call().as_dict()
        for key in (
            "shaping_position", "shaping_velocity", "shaping_attitude",
            "shaping_alignment", "cost_fuel", "cost_arms", "cost_gimbal",
            "cost_time", "terminal", "total",
        ):
            assert key in d

    def test_catch_bonus_survives_clipping(self):
        """Clipping is applied to dense terms only.

        Clipping the total would truncate the 400 bonus to the 100 clip and
        erase the distinction between success and failure.
        """
        out = CatchOutcome(
            success=True, vertical_speed_ok=True, lateral_speed_ok=True,
            radial_ok=True, azimuth_ok=True, tilt_ok=True,
            angular_rate_ok=True, grip_ok=True,
            vertical_speed=1.0, lateral_speed=0.2, radial_error=0.1,
            azimuth_error=0.01, tilt=0.01, angular_rate=0.01,
        )
        b = self._call(terminal_kind="catch_attempt", outcome=out)
        assert b.terminal == CFG.catch_bonus
        assert b.total > CFG.catch_bonus * 0.9

    def test_dense_terms_are_clipped(self):
        """A pathological jump must not produce a gradient spike."""
        b = self._call(
            phi_before={"position": -1e6, "velocity": 0.0, "envelope": 0.0,
                        "attitude": 0.0, "rate": 0.0, "alignment": 0.0},
            phi_after={"position": 1e6, "velocity": 0.0, "envelope": 0.0,
                       "attitude": 0.0, "rate": 0.0, "alignment": 0.0},
        )
        assert abs(b.shaping_position) <= CFG.clip

    def test_progress_is_rewarded(self):
        """Closing on the grip must yield positive shaping."""
        b = self._call(
            phi_before=phi_at([40.0, 0.0, 180.0], [0, 0, -40]),
            phi_after=phi_at([35.0, 0.0, 165.0], [0, 0, -35]),
        )
        assert b.shaping_total > 0

    def test_regress_is_penalised(self):
        b = self._call(
            phi_before=phi_at([20.0, 0.0, 100.0], [0, 0, -20]),
            phi_after=phi_at([30.0, 0.0, 140.0], [0, 0, 10]),
        )
        assert b.shaping_total < 0


class TestDescentEnvelope:
    """The envelope carries the burn-timing signal.

    v_target(h) = min(v_max, sqrt(2*a_eff*h) + v_touchdown) is the hoverslam
    profile: the fastest descent from which the vehicle can still stop. It is
    a speed *limit*, not a setpoint, and these tests pin that down -- treating
    it as a setpoint would push the policy to dive at the ceiling.
    """

    def _env(self, height, vz):
        arms = arms_at()
        pos = [10.0, 0.0, CAT.catch_altitude + height]
        return phi_at(pos, [0.0, 0.0, vz], arms=arms)["envelope"]

    def test_no_penalty_below_the_envelope(self):
        """A cautious descent is free, at every altitude.

        The bug this guards: penalising |v - v_target| makes descending
        slower than necessary just as costly as descending too fast.
        """
        for h in (10.0, 50.0, 100.0, 200.0):
            v_limit = min(
                CFG.envelope_v_max,
                math.sqrt(CFG.envelope_v_touchdown**2 + 2 * CFG.envelope_decel * h),
            )
            for frac in (0.0, 0.3, 0.7, 0.99):
                assert self._env(h, -frac * v_limit) == pytest.approx(0.0, abs=1e-12)

    def test_penalty_grows_with_excess_speed(self):
        h = 100.0
        prev = 0.0
        for v in (50.0, 60.0, 80.0, 120.0):
            cur = self._env(h, -v)
            assert cur < prev or cur == pytest.approx(prev)
            prev = cur

    def test_envelope_tightens_as_it_descends(self):
        """The same speed becomes progressively less acceptable lower down."""
        v = 30.0
        penalties = [self._env(h, -v) for h in (200.0, 100.0, 40.0, 10.0)]
        assert penalties == sorted(penalties, reverse=True)
        assert penalties[-1] < penalties[0]

    def test_envelope_profile_is_physically_arrestable(self):
        """Flying the envelope must leave enough altitude to stop.

        If the envelope exceeded what peak thrust can arrest, the shaping
        would be guiding the vehicle onto an unflyable trajectory.
        """
        from rocketcatch.geometry import stopping_distance

        for h in (20.0, 50.0, 100.0, 150.0, 200.0):
            v = min(
                CFG.envelope_v_max,
                math.sqrt(CFG.envelope_v_touchdown**2 + 2 * CFG.envelope_decel * h),
            )
            assert stopping_distance(v, ROCKET.max_decel) <= h + 1e-6, (
                f"envelope at h={h} commands {v:.1f} m/s, needing "
                f"{stopping_distance(v, ROCKET.max_decel):.1f} m to arrest"
            )

    def test_envelope_floor_satisfies_terminal_tolerance(self):
        """Flying the envelope exactly must yield a valid catch.

        The floor has to sit below the 2 m/s terminal bound, or the guidance
        signal and the success criterion disagree and the policy is being
        shaped toward a state the environment then rejects.
        """
        from rocketcatch.config import CatchConditions

        assert CFG.envelope_v_touchdown < CatchConditions().max_vertical_speed

    def test_envelope_reserves_control_authority(self):
        """a_eff must be well under peak, or the profile is critical."""
        assert CFG.envelope_decel < 0.75 * ROCKET.max_decel


class TestEnvelopeTerminalCompliance:
    """The envelope must guide to an arrival the terminal condition accepts.

    This is the regression test for a real design fault. The envelope was
    originally sqrt(2*a*h) + v_td, which looks like the same curve but only
    drops below the 2 m/s terminal tolerance at h = 1.4 cm -- while a vehicle
    descending at 4 m/s covers 8 cm per control step. So the shaping guided
    toward a state the terminal condition then rejected, and a hand-written
    PD cascade tracking the envelope bottomed out at 3.65 m/s and could never
    catch, across every seed.

    The correct form, sqrt(v_td^2 + 2*a*h), is the exact constant-deceleration
    arrest profile terminating at v_td, so it reaches the tolerance at h = 0
    by construction.
    """

    def _v_limit(self, h):
        return min(
            CFG.envelope_v_max,
            math.sqrt(CFG.envelope_v_touchdown**2 + 2 * CFG.envelope_decel * h),
        )

    def test_envelope_reaches_tolerance_at_the_plane(self):
        from rocketcatch.config import CatchConditions

        assert self._v_limit(0.0) <= CatchConditions().max_vertical_speed

    def test_final_control_step_is_compliant(self):
        """The discrete step must not carry the vehicle in over tolerance.

        The vehicle advances v*dt in the last step, so the envelope speed at
        that altitude -- not at h = 0 -- is what it actually arrives with.
        """
        from rocketcatch.config import CatchConditions, SimConfig

        tol = CatchConditions().max_vertical_speed
        dt = SimConfig().control_dt
        h_last = self._v_limit(0.0) * dt
        assert self._v_limit(h_last) <= tol, (
            f"envelope permits {self._v_limit(h_last):.2f} m/s one step out "
            f"(h={h_last:.3f} m), above the {tol} m/s tolerance"
        )

    def test_tolerance_reachable_from_every_altitude(self):
        """From anywhere on the envelope, the vehicle can still make tolerance."""
        from rocketcatch.config import CatchConditions

        tol = CatchConditions().max_vertical_speed
        for h in (0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 200.0):
            v = self._v_limit(h)
            need = max(0.0, (v * v - tol * tol) / (2 * ROCKET.max_decel))
            assert need <= h + 1e-9, (
                f"at h={h} the envelope commands {v:.2f} m/s, needing "
                f"{need:.3f} m to reach tolerance"
            )


class TestAttitudePotentialGradient:
    """The attitude potential must have real gradient near upright.

    Regression test for a diagnosed training failure. The original form
    (cos(tilt) - 1)/2 is flat near zero: at 10 deg it returns -0.015, so with
    w_attitude = 4 a 10 deg lean cost 0.06 reward units against a position
    term worth up to 12. Tilt was effectively free, and a policy trained for
    2M steps drifted to 43 deg and flew sideways from r = 12 m to r = 87 m --
    reaching the catch plane on every episode while failing every clause.
    """

    def _att(self, deg):
        arms = arms_at()
        rel = relative_geometry(
            np.array([10.0, 0.0, 150.0]), np.array([0.0, 0.0, -6.0]), arms, CAT
        )
        return potential(
            rel, quat_from_tilt(deg * DEG, 0.0), arms, CFG, CAT, np.zeros(3)
        )["attitude"]

    def test_upright_is_zero(self):
        assert self._att(0.0) == pytest.approx(0.0, abs=1e-12)

    def test_small_tilt_is_already_costly(self):
        """A 2 deg lean must cost real reward, not a rounding error.

        This is the specific property whose absence caused the failure.
        """
        from rocketcatch.config import CatchConditions

        cost = abs(self._att(2.0))
        assert cost > 1.0, (
            f"2 deg of tilt costs only {cost:.4f} reward units; the policy "
            "will not learn to stay upright"
        )

    def test_half_the_penalty_spent_by_the_tolerance(self):
        """The scale should sit at the terminal tolerance."""
        from rocketcatch.config import CatchConditions

        tol_deg = CatchConditions().max_tilt / DEG
        at_tol = abs(self._att(tol_deg))
        at_large = abs(self._att(90.0))
        assert 0.4 < at_tol / at_large < 0.75

    def test_monotonic_in_tilt(self):
        vals = [self._att(d) for d in (0, 2, 5, 10, 20, 45, 90)]
        assert vals == sorted(vals, reverse=True)

    def test_comparable_in_weight_to_position(self):
        """Attitude and position are equally binding, so weights should match.

        Lateral control is only available through tilted thrust, so a vehicle
        that cannot hold attitude cannot hold position either.
        """
        assert CFG.w_attitude >= 0.5 * CFG.w_position


class TestAngularRatePotential:
    """Rate needs its own term: upright-but-tumbling must not score well."""

    def _rate(self, deg_s):
        arms = arms_at()
        rel = relative_geometry(
            np.array([10.0, 0.0, 150.0]), np.array([0.0, 0.0, -6.0]), arms, CAT
        )
        return potential(
            rel, UPRIGHT.copy(), arms, CFG, CAT,
            np.array([0.0, deg_s * DEG, 0.0]),
        )["rate"]

    def test_still_is_zero(self):
        assert self._rate(0.0) == pytest.approx(0.0, abs=1e-12)

    def test_tumbling_is_penalised(self):
        assert self._rate(100.0) < self._rate(10.0) < self._rate(1.0) < 0.0

    def test_terminal_tolerance_is_already_costly(self):
        """A vehicle at the rate limit should feel it."""
        assert abs(self._rate(5.0)) > 1.0

    def test_upright_tumbling_scores_worse_than_upright_still(self):
        """The whole point: tilt alone cannot capture 'about to fall over'."""
        assert self._rate(60.0) < self._rate(0.0)


class TestExplorationWidthIsLearnable:
    """A randomly initialised policy must be able to sample a success.

    This is the regression test for the single most expensive bug of the
    project. SB3's default log_std = 0 means std = 1.0 over a [-1, 1] action
    space, so 32% of sampled actions saturate at a limit and the policy
    flails. Measured on stage0_descend:

        std = 1.00  ->  0/40 catches
        std = 0.50  ->  0/40
        std = 0.30  ->  0/40
        std = 0.20  ->  3/40
        std = 0.10  -> 12/40
        zero action -> 18/40

    With the default, a policy never observes one success, so the terminal
    reward has nothing to reinforce and the success curve stays flat at 0%.
    That survived 5M steps, a 10x shaping reduction, and every
    terminal-penalty setting tried -- all of which were the wrong lever,
    because the fault was exploration, not reward. Setting log_std_init to
    -2.0 (std = 0.14) produced 52% catches in 2M steps.
    """

    def test_clipped_unit_gaussian_saturates(self):
        """Document why std = 1.0 is wrong for a [-1, 1] action space."""
        rng = np.random.default_rng(0)
        s = np.clip(rng.normal(0.0, 1.0, 200_000), -1.0, 1.0)
        saturated = float(np.mean(np.abs(s) >= 0.999))
        assert saturated > 0.25, (
            "expected a unit Gaussian to saturate a unit action space; if "
            "this fails the premise of the default-log_std diagnosis changed"
        )

    def test_narrow_gaussian_does_not_saturate(self):
        rng = np.random.default_rng(0)
        s = np.clip(rng.normal(0.0, 0.14, 200_000), -1.0, 1.0)
        assert float(np.mean(np.abs(s) >= 0.999)) < 0.001

    def test_train_script_overrides_the_default_log_std(self):
        """The training script must not silently inherit SB3's default."""
        import pathlib

        src = (
            pathlib.Path(__file__).resolve().parent.parent
            / "scripts" / "train.py"
        ).read_text()
        assert "log_std_init" in src, (
            "train.py no longer sets log_std_init; PPO will default to "
            "std = 1.0 and no success will ever be sampled"
        )
