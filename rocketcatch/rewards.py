"""Reward function for the rocket-catch task.

The original reward design was

    R_t = R_catch - a*e_pos - b*d_vel - c*d_ori - d*f_used - e*c_arms

This module implements that structure, with one substantive change: the dense
error terms are delivered as **potential-based shaping** rather than as direct
per-step penalties. The reason is a specific, documented failure mode.

---- Why potential-based shaping ----

A per-step penalty proportional to position error integrates over time, so the
return of a trajectory depends on how *long* the vehicle spends away from the
target. That sounds desirable but it creates a perverse optimum: when a catch
attempt is risky, a policy can score better by hovering near the tower
accumulating small penalties than by committing to an approach that might fail
and collect a large crash penalty: a dense position-error penalty
integrated over time can favour loitering over committing to a terminal
approach.

Ng, Harada and Russell's result is the structural fix. A shaping term of the
form

    F(s, s') = gamma * Phi(s') - Phi(s)

leaves the optimal policy unchanged for *any* potential function Phi. Over a
trajectory the shaping telescopes to gamma^T Phi(s_T) - Phi(s_0): it depends
only on where the vehicle starts and ends, never on the path or its duration.
So shaping can densify the learning signal without creating any new optimum,
and in particular cannot make loitering attractive.

Dense terms that are genuinely *rates* -- propellant flow, arm actuation
effort -- remain ordinary per-step costs, because for those the time integral
is exactly the physical quantity of interest.

---- Reward component map ----

Terminal (sparse, one-off):
  R_catch      large positive bonus for satisfying every terminal clause
  R_miss       penalty for crossing the catch plane outside tolerance
  R_crash      penalty for reaching the ground
  R_bounds     penalty for leaving the flight envelope
  R_fuel_out   penalty for propellant exhaustion
  R_timeout    penalty for exceeding the episode limit

Shaped (dense, potential-based -- policy-invariant):
  Phi_pos      approach to the grip
  Phi_vel      relative velocity reduction near the grip
  Phi_att      upright attitude
  Phi_align    arm/vehicle azimuth alignment

Rate costs (dense, genuine per-step costs):
  C_fuel       propellant mass flow
  C_arms       arm actuation effort
  C_gimbal     gimbal activity, to discourage chattering
  C_time       constant per-step cost

Every component is returned separately in `RewardBreakdown`. Logging the
scalar sum alone makes the degenerate solutions this module guards against
undiagnosable, which is the practical lesson of the reward-misspecification
literature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np

from .config import DEG, CatcherConfig, CatchConditions, RocketConfig, SimConfig
from .geometry import (
    ArmState,
    CatchOutcome,
    RelativeGeometry,
    tilt_angle,
)


# --------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights.

    These are a safety surface, not merely tuning knobs: several of them have
    degenerate optima on the wrong side of a threshold, noted per field.
    """

    # ---- Terminal ----
    catch_bonus: float = 400.0
    """Reward for a successful catch.

    Must dominate every accumulable cost, or the policy will prefer a cheap
    failure to an expensive success. The binding comparison is against the
    worst reachable accumulated cost: 80 of propellant (the full 4000 kg
    budget at c_fuel = 0.02) plus 75 of time (1500 steps at c_time = 0.05),
    so ~155. At 400 the margin is ~2.6x, which leaves a successful catch
    clearly preferable even after a long, fuel-hungry approach.

    The guard rail is `validate()`, which recomputes this bound from the
    other weights and warns if the margin erodes.
    """

    miss_penalty: float = -50.0
    """Penalty for crossing the catch plane outside tolerance.

    Deliberately *less* negative than a crash: a near-miss at the right
    altitude is a better outcome than hitting the ground, and the gradient
    between them is information the policy can use.
    """

    crash_penalty: float = -300.0
    """Penalty for reaching the ground."""

    bounds_penalty: float = -400.0
    """Penalty for leaving the flight envelope.

    Deliberately the harshest terminal outcome, and larger than the sum of
    all shaping weights. Reason: shaping is net-positive per step for a
    policy that is improving *any* component, so a longer episode accrues
    more of it. Flying away is the cheapest way to extend an episode, which
    makes it an attractor unless leaving the envelope costs more than the
    shaping the detour can buy.

    A trained policy demonstrated exactly this. With bounds at -100 it
    throttled up, climbed from 150 m to 456 m holding attitude near-perfectly
    (tilt 1.9 deg, rate 1.2 deg/s -- both inside tolerance), and exited
    sideways at r = 357 m on 96% of episodes. Arithmetic: flying away scored
    about +13 against roughly +10 for attempting a catch and missing.
    """

    fuel_penalty: float = -50.0
    """Penalty for propellant exhaustion."""

    timeout_penalty: float = -100.0
    """Penalty for exceeding the episode time limit.

    Mild: a timeout usually means the vehicle is still flying under control,
    which is not as bad as a crash. But nonzero, because loitering until the
    clock runs out must not be free.
    """

    # ---- Shaping scales (potential-based) ----
    w_position: float = 12.0
    """Weight on approach-to-grip potential."""

    w_velocity: float = 8.0
    """Weight on relative-velocity-reduction potential."""

    w_attitude: float = 14.0
    """Weight on upright-attitude potential.

    Comparable to w_position, because attitude and position are equally
    binding: the terminal condition requires both, and a vehicle that cannot
    hold attitude cannot control its lateral motion either, since the only
    lateral force available is tilted thrust.
    """

    attitude_scale: float = 5.0 * (math.pi / 180.0)
    """Tilt scale for the attitude potential [rad], set at the terminal
    tolerance so half the penalty is spent by the time the limit is reached."""

    w_rate: float = 8.0
    """Weight on the angular-rate potential.

    Separate from attitude because a vehicle tumbling through upright scores
    perfectly on tilt while being unable to stop.
    """

    rate_scale: float = 10.0 * (math.pi / 180.0)
    """Angular-rate scale [rad/s], twice the 5 deg/s terminal tolerance."""

    w_alignment: float = 6.0
    """Weight on arm/vehicle azimuth alignment potential.

    This is what rewards the coordination behaviour the project studies. Too
    small and the arms never learn to lead the vehicle; too large and the
    policy may fly the rocket to the arms rather than the reverse, which is
    the propellant-expensive way to solve the task.
    """

    position_scale: float = 60.0
    """Length scale for the position potential [m].

    Sets the range at which approach progress starts to register. Roughly
    the initial standoff distance, so the gradient is informative from the
    first step rather than only in the last few metres.
    """

    velocity_scale: float = 20.0

    w_horizontal: float = 0.0
    """Weight on horizontal miss distance to the catch point (off by default).

    The position potential uses 3-D distance on a 60 m scale, so at the
    catch plane an 8 m sideways miss costs only ~1.4 -- too weak for PPO to
    learn the metre-level aim the radial clause needs. This term looks only
    at the in-plane miss (radial and along-arc) on a short scale, so its
    gradient is steepest exactly where the radial tolerance is decided.
    Enable with train.py --w-horizontal (e.g. 10).
    """

    horizontal_scale: float = 5.0
    """Length scale for the horizontal-aim potential [m]."""
    """Velocity scale for the velocity potential [m/s]."""

    # ---- Descent envelope ----
    w_envelope: float = 10.0
    """Weight on descent-envelope adherence.

    Large, because this term carries the burn-timing signal. Without it the
    policy knows it should be slow at the catch plane but has nothing telling
    it when to start decelerating, which is the hardest part of the task.
    """

    envelope_decel: float = 4.0
    """Effective deceleration defining the descent envelope [m/s^2].

    Roughly 45% of the 9.0 m/s^2 peak available at 45 t, so the profile is
    flyable with authority in reserve for disturbance rejection. At the full
    peak the envelope would be exactly critical and any upset unrecoverable.

    Must be checked against the vehicle rather than set by habit: an earlier
    6.0 was fine against an 18.4 m/s^2 peak but would be two-thirds of
    authority at 45 t.
    """

    envelope_v_max: float = 60.0
    """Envelope ceiling [m/s]: no penalty for high speed at high altitude."""

    envelope_v_touchdown: float = 1.0
    """Envelope speed at the catch plane [m/s].

    Nonzero so the vehicle keeps closing the final metre instead of
    asymptotically hovering just above the plane. Set at half the 2 m/s
    terminal tolerance, which leaves margin for the discrete control step:
    the vehicle advances v*dt per step, so it can overshoot the plane
    slightly faster than the profile nominally permits.
    """

    envelope_scale: float = 10.0
    """Error scale for the envelope potential [m/s]."""

    # ---- Rate costs ----
    c_fuel: float = 0.02
    """Cost per kg of propellant consumed.

    At ~306 kg/s full flow and 0.02 s steps this is ~0.12 per step at full
    thrust, so a 15 s full-throttle descent costs ~90 -- comparable to but
    below the catch bonus. Raising this much above ~0.05 makes controlled
    destruction cheaper than an expensive catch.
    """

    c_arms: float = 0.01
    """Cost per unit of arm actuation effort.

    Deliberately small. Set too high the policy leaves the arms parked, which
    collapses the task back to fixed-target landing and eliminates the
    project's contribution. `validate()` warns if it approaches that regime.
    """

    c_gimbal: float = 0.005
    """Cost on gimbal deflection, to discourage actuator chatter."""

    c_time: float = 0.02
    """Constant per-step cost [per step].

    Potential shaping is path-independent by construction, so some explicit
    cost must make loitering unprofitable. With the episode time limit
    removed, the propellant cost is the primary such pressure -- the engine
    cannot hover below its 40% throttle floor, so station-keeping burns fuel
    at >=122 kg/s. This term supplements that, discouraging a slow descent
    that is fuel-cheap but wastes the clock.

    Reduced from 0.05 now that episodes can run longer: at 0.05 a 49 s
    maximum-length episode would accrue 123 of cost, approaching the catch
    bonus and making a quick failure competitive with a patient success.
    """

    # ---- Numerical ----
    clip: float = 100.0
    """Per-step reward clip (absolute value), applied to the dense terms only.

    Guards against a single pathological step producing a gradient spike.
    Terminal bonuses are applied after clipping so they are never truncated.
    """

    def validate(self) -> list[str]:
        """Check the weights against known degenerate optima.

        Returns a list of human-readable warnings; empty means the weights
        pass. Called at environment construction so a misconfigured reward
        surfaces before a training run rather than after it.
        """
        warnings: list[str] = []
        sim = SimConfig()
        rocket = RocketConfig()

        # Worst-case accumulated rate cost over a full episode.
        #
        # Propellant consumption is bounded by the *budget*, not by the
        # episode length: the tank holds 13.1 s of full thrust against a 30 s
        # limit, so costing the full episode at max flow would overstate the
        # reachable cost by more than double and force a needlessly large
        # catch bonus.
        max_fuel_cost = self.c_fuel * min(
            rocket.propellant_budget, rocket.mdot_max * sim.max_episode_time
        )
        max_time_cost = self.c_time * sim.max_episode_steps
        worst = max_fuel_cost + max_time_cost

        if self.catch_bonus < worst:
            warnings.append(
                f"catch_bonus ({self.catch_bonus:.0f}) is below the worst-case "
                f"accumulated cost ({worst:.0f}); a cheap failure may beat an "
                f"expensive success"
            )
        elif self.catch_bonus < 1.5 * worst:
            warnings.append(
                f"catch_bonus ({self.catch_bonus:.0f}) is within 1.5x the "
                f"worst-case accumulated cost ({worst:.0f}); margin is thin, "
                f"so a long expensive approach may not pay for itself"
            )
        if self.catch_bonus < abs(self.crash_penalty):
            warnings.append(
                "catch_bonus is smaller than the crash penalty; risk aversion "
                "may dominate task completion"
            )
        if self.bounds_penalty > self.crash_penalty:
            warnings.append(
                "bounds_penalty is softer than crash_penalty; the policy may "
                "learn to fly out of bounds to escape a bad approach"
            )
        if self.c_arms > 0.1:
            warnings.append(
                f"c_arms ({self.c_arms}) is large; the arms may stay parked, "
                "collapsing the task to fixed-target landing"
            )
        # Shaping is net-positive per step while any component improves, so
        # a longer episode accrues more. Leaving the envelope must therefore
        # cost more than the shaping an evasive detour can buy, or flying
        # away becomes the optimal policy.
        shaping_budget = (
            self.w_position + self.w_velocity + self.w_envelope
            + self.w_attitude + self.w_rate + self.w_alignment
            + self.w_horizontal
        )
        if abs(self.bounds_penalty) < 2.0 * shaping_budget:
            warnings.append(
                f"bounds_penalty ({self.bounds_penalty:.0f}) is less than "
                f"2x the total shaping budget ({shaping_budget:.0f}); a "
                f"policy may fly out of bounds to extend episodes and accrue "
                f"shaping"
            )

        if self.c_time <= 0.0:
            warnings.append(
                "c_time is zero; potential shaping is path-independent, so "
                "loitering would carry no explicit cost"
            )

        # Fuel is now the task's only resource constraint, so the budget must
        # comfortably exceed a nominal descent or fuel exhaustion becomes the
        # dominant early-training failure and starves the catch signal.
        nominal_fuel = 2600.0  # ~300 m envelope-tracking descent at 45 t
        if rocket.propellant_budget < 2.0 * nominal_fuel:
            warnings.append(
                f"propellant_budget ({rocket.propellant_budget:.0f} kg) is "
                f"under 2x a nominal descent (~{nominal_fuel:.0f} kg); fuel "
                f"exhaustion may dominate early training"
            )
        return warnings


# --------------------------------------------------------------------------
# Breakdown
# --------------------------------------------------------------------------


@dataclass
class RewardBreakdown:
    """Per-component reward accounting for one step.

    Every field is logged separately to TensorBoard. The degenerate solutions
    this module guards against (loitering, controlled destruction, parked
    arms) are each visible as a characteristic signature across these
    components, and invisible in their sum.
    """

    shaping_position: float = 0.0
    shaping_velocity: float = 0.0
    shaping_envelope: float = 0.0
    shaping_attitude: float = 0.0
    shaping_rate: float = 0.0
    shaping_alignment: float = 0.0
    shaping_horizontal: float = 0.0

    cost_fuel: float = 0.0
    cost_arms: float = 0.0
    cost_gimbal: float = 0.0
    cost_time: float = 0.0

    terminal: float = 0.0
    terminal_kind: str = ""

    @property
    def shaping_total(self) -> float:
        return (
            self.shaping_position
            + self.shaping_velocity
            + self.shaping_envelope
            + self.shaping_attitude
            + self.shaping_rate
            + self.shaping_alignment
            + self.shaping_horizontal
        )

    @property
    def cost_total(self) -> float:
        return self.cost_fuel + self.cost_arms + self.cost_gimbal + self.cost_time

    @property
    def total(self) -> float:
        return self.shaping_total - self.cost_total + self.terminal

    def as_dict(self) -> dict[str, float]:
        d = {k: v for k, v in asdict(self).items() if isinstance(v, (int, float))}
        d["shaping_total"] = self.shaping_total
        d["cost_total"] = self.cost_total
        d["total"] = self.total
        return d


# --------------------------------------------------------------------------
# Potential function
# --------------------------------------------------------------------------


def potential(
    rel: RelativeGeometry,
    quat: np.ndarray,
    arms: ArmState,
    cfg: RewardConfig,
    cat_cfg: CatcherConfig,
    omega: np.ndarray | None = None,
) -> dict[str, float]:
    """Shaping potential Phi(s), decomposed by component.

    Each term is bounded in [-1, 0] and rises toward 0 as the state improves,
    so the shaping increment gamma*Phi(s') - Phi(s) is positive for progress.
    Bounded potentials matter: an unbounded Phi (say, -distance) makes the
    shaping increment scale with how far out the episode starts, so the
    effective learning rate would depend on the initial condition.

    The chosen form is -x / (x + scale), which is 0 at x = 0, approaches -1
    as x grows, and has its steepest gradient near x = 0 where precision
    actually matters.

    Note the direction carefully: Phi must be *maximal* (zero) at the goal.
    The mirror form -1/(1 + x/scale) is the same curve reflected, and would
    reward flying away from the tower -- a sign error that produces a
    confidently divergent policy rather than an obviously broken one.
    """
    # --- Position: approach to the grip ---
    # Uses full 3-D distance so that descending toward the catch plane counts
    # as progress even before the vehicle is radially aligned.
    d = rel.distance_to_grip
    phi_pos = -d / (d + cfg.position_scale)

    # --- Velocity: relative speed reduction, weighted by proximity ---
    # Gated by proximity because high speed far out is *correct* -- the
    # vehicle must descend fast initially to arrive within the time limit.
    # Penalising speed uniformly would teach it to crawl down and time out.
    proximity = cfg.position_scale / (d + cfg.position_scale)
    speed = rel.relative_speed
    phi_vel = -proximity * speed / (speed + cfg.velocity_scale)

    # --- Envelope: adherence to a feasible descent speed profile ---
    # Proximity gating alone says "slow down near the target" but not *how*
    # slow, so it gives no guidance on when to start the burn. The envelope
    # does: it names the descent speed the vehicle should hold at the current
    # altitude, derived from the altitude needed to arrest that speed.
    #
    #     v_limit(h) = min(v_max, sqrt(v_td^2 + 2 * a_eff * h))
    #
    # This is the exact constant-deceleration arrest profile terminating at
    # v_td. The form matters: an earlier version used
    # sqrt(2*a*h) + v_td, which looks equivalent but is not -- it only drops
    # below the 2 m/s terminal tolerance at h = 1.4 cm, while a vehicle doing
    # 4 m/s covers 8 cm per control step. The shaping therefore guided toward
    # an arrival the terminal condition would reject, and a hand-written
    # controller tracking it bottomed out at 3.65 m/s and could never catch.
    # The sqrt(v_td^2 + 2ah) form reaches exactly v_td at h = 0, so it is
    # terminal-compliant by construction at every altitude including the
    # final control step.
    #
    # a_eff is a *fraction* of peak deceleration, so the profile is flyable
    # with authority in reserve; at full a_max the envelope would be exactly
    # critical and any disturbance unrecoverable.
    #
    # Borrowed in structure from jiupinjia/rocket-recycling, whose 2-D lander
    # uses the same descending-envelope idea.
    h = max(0.0, rel.height_error)
    v_target = min(
        cfg.envelope_v_max,
        math.sqrt(
            cfg.envelope_v_touchdown**2 + 2.0 * cfg.envelope_decel * h
        ),
    )
    # One-sided: the envelope is a speed *limit*, not a setpoint. Only
    # descending faster than it is penalised. Using abs() here would punish a
    # cautious descent equally and push the policy to dive at the ceiling,
    # which is the opposite of the intended behaviour -- and since the term
    # is proximity-ungated it would dominate the early descent.
    v_excess = max(0.0, (-rel.vertical_velocity) - v_target)
    phi_env = -v_excess / (v_excess + cfg.envelope_scale)

    # --- Attitude: upright ---
    # The scale is deliberately tight. An earlier form, (cos(tilt) - 1)/2, is
    # flat near upright: at 10 deg it returns -0.015, so with w_attitude = 4
    # a 10 deg lean cost 0.06 reward units against a position term worth up
    # to 12. Tilt was effectively free, and a trained policy duly drifted to
    # 43 deg and flew sideways from r = 12 m to r = 87 m, failing every
    # terminal clause while reaching the catch plane on every episode.
    #
    # -t/(t + scale) with scale at the terminal tolerance puts the steepest
    # gradient exactly in the range that decides a catch: half the available
    # penalty is spent by the time the vehicle reaches the 5 deg limit.
    tilt = tilt_angle(quat)
    phi_att = -tilt / (tilt + cfg.attitude_scale)

    # --- Angular rate: settle the rotation ---
    # Attitude alone is not enough. A vehicle passing through upright at high
    # rate scores perfectly on tilt while being unable to stop, and the
    # terminal condition rejects it on angular_rate. Penalising the rate
    # directly gives the policy a reason to damp rotation rather than merely
    # pass through the right attitude.
    rate = float(np.linalg.norm(omega)) if omega is not None else 0.0
    phi_rate = -rate / (rate + cfg.rate_scale)

    # --- Alignment: arm azimuth matched to the vehicle ---
    # The coordination term. Also gated by proximity, since alignment far out
    # is premature: the vehicle may still be manoeuvring laterally, and
    # locking the arms to its current azimuth too early wastes slew authority.
    align_err = abs(rel.azimuth_error) / math.pi
    phi_align = -proximity * align_err

    # --- Horizontal aim: in-plane miss distance to the catch point ---
    # Radial error plus the along-arc error at the grip radius. Same bounded
    # -x/(x+scale) form as the other terms, so it stays potential-based.
    horiz = math.hypot(rel.radial_error, rel.radius * math.sin(rel.azimuth_error))
    phi_horiz = -horiz / (horiz + cfg.horizontal_scale)

    return {
        "position": cfg.w_position * phi_pos,
        "velocity": cfg.w_velocity * phi_vel,
        "envelope": cfg.w_envelope * phi_env,
        "attitude": cfg.w_attitude * phi_att,
        "rate": cfg.w_rate * phi_rate,
        "alignment": cfg.w_alignment * phi_align,
        "horizontal": cfg.w_horizontal * phi_horiz,
    }


# --------------------------------------------------------------------------
# Step reward
# --------------------------------------------------------------------------


def shaping_increment(
    phi_before: dict[str, float],
    phi_after: dict[str, float],
    gamma: float,
) -> dict[str, float]:
    """Potential-based shaping increment, per component.

    F(s, s') = gamma * Phi(s') - Phi(s)

    Policy-invariant for any Phi (Ng et al.). Over a trajectory this
    telescopes to gamma^T Phi(s_T) - Phi(s_0), so it is independent of the
    path taken and of its duration -- which is exactly the property that
    stops dense shaping from creating a loitering optimum.
    """
    return {
        key: gamma * phi_after[key] - phi_before[key] for key in phi_before
    }


def rate_costs(
    throttle_frac: float,
    gimbal: np.ndarray,
    arm_action: np.ndarray,
    cfg: RewardConfig,
    rocket: RocketConfig,
    dt: float,
    arms_enabled: bool,
) -> dict[str, float]:
    """Per-step costs for quantities whose time integral is meaningful.

    Unlike the shaping terms these are genuine accumulating costs: the
    integral of propellant flow *is* propellant used, and the integral of a
    constant *is* elapsed time. Potential shaping would be the wrong tool
    here precisely because it is path-independent.
    """
    fuel_kg = throttle_frac * rocket.mdot_max * dt
    arm_effort = float(np.sum(np.abs(arm_action))) * dt if arms_enabled else 0.0
    gimbal_effort = float(np.linalg.norm(gimbal)) * dt

    return {
        "fuel": cfg.c_fuel * fuel_kg,
        "arms": cfg.c_arms * arm_effort,
        "gimbal": cfg.c_gimbal * gimbal_effort,
        "time": cfg.c_time,
    }


def terminal_reward(
    kind: str,
    outcome: CatchOutcome | None,
    cfg: RewardConfig,
) -> tuple[float, str]:
    """Sparse terminal reward for an episode-ending event.

    Args:
        kind: one of "catch_attempt", "crash", "out_of_bounds",
            "fuel_exhausted", "timeout", or "" for a non-terminal step.
        outcome: the clause verdict, required when kind is "catch_attempt".
        cfg: reward weights.

    Returns:
        (reward, label) where label records the realised outcome for logging.
    """
    if kind == "":
        return 0.0, ""

    if kind == "catch_attempt":
        if outcome is None:
            raise ValueError("catch_attempt requires a CatchOutcome")
        if outcome.success:
            return cfg.catch_bonus, "catch"
        return cfg.miss_penalty, "miss"

    table = {
        "crash": (cfg.crash_penalty, "crash"),
        "out_of_bounds": (cfg.bounds_penalty, "out_of_bounds"),
        "fuel_exhausted": (cfg.fuel_penalty, "fuel_exhausted"),
        "timeout": (cfg.timeout_penalty, "timeout"),
    }
    if kind not in table:
        raise ValueError(f"unknown terminal kind {kind!r}")
    return table[kind]


def compute_reward(
    phi_before: dict[str, float],
    phi_after: dict[str, float],
    throttle_frac: float,
    gimbal: np.ndarray,
    arm_action: np.ndarray,
    terminal_kind: str,
    outcome: CatchOutcome | None,
    cfg: RewardConfig,
    rocket: RocketConfig,
    dt: float,
    gamma: float,
    arms_enabled: bool,
) -> RewardBreakdown:
    """Assemble the full per-step reward.

    Order matters: dense terms are clipped, then the terminal bonus is added.
    Clipping after would truncate the catch bonus and silently flatten the
    distinction between success and failure.
    """
    shaped = shaping_increment(phi_before, phi_after, gamma)
    costs = rate_costs(
        throttle_frac, gimbal, arm_action, cfg, rocket, dt, arms_enabled
    )
    term, label = terminal_reward(terminal_kind, outcome, cfg)

    def clip(x: float) -> float:
        return float(np.clip(x, -cfg.clip, cfg.clip))

    return RewardBreakdown(
        shaping_position=clip(shaped["position"]),
        shaping_velocity=clip(shaped["velocity"]),
        shaping_envelope=clip(shaped["envelope"]),
        shaping_attitude=clip(shaped["attitude"]),
        shaping_rate=clip(shaped["rate"]),
        shaping_alignment=clip(shaped["alignment"]),
        shaping_horizontal=clip(shaped.get("horizontal", 0.0)),
        cost_fuel=costs["fuel"],
        cost_arms=costs["arms"],
        cost_gimbal=costs["gimbal"],
        cost_time=costs["time"],
        terminal=term,
        terminal_kind=label,
    )
