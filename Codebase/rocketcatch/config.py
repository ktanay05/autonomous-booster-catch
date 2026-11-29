"""Physical and task configuration for the rocket-catch environment.

Every constant the simulation depends on lives here, as frozen dataclasses, so
that a curriculum stage is a *data* change rather than a code change and so
that any number appearing in the report can be traced to one place.

Units are SI throughout: metres, seconds, kilograms, radians, newtons.
Angles are stored in radians; where a value is more natural in degrees the
degree figure appears in the comment.

Vehicle parameters correspond to a Falcon 9 first stage on terminal approach.
The booster is modelled at its *landing* mass -- dry mass plus landing
propellant reserve -- which is the regime this project simulates. Mass is held
constant (see `RocketConfig.mass`).

References for the vehicle figures: SpaceX Falcon 9 users' guide and public
Merlin 1D performance data. The inertia values are a uniform-cylinder
approximation, documented at `RocketConfig.inertia`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from typing import Literal

# --------------------------------------------------------------------------
# Universal constants
# --------------------------------------------------------------------------

GRAVITY = 9.80665  # m/s^2, standard gravity
DEG = math.pi / 180.0  # multiply degrees by this to get radians


# --------------------------------------------------------------------------
# Rocket
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RocketConfig:
    """Falcon-9-first-stage booster on terminal approach.

    The thrust model is a single gimbaled Merlin 1D with a hard lower throttle
    bound. That lower bound is not a detail: it makes the feasible control set
    non-convex, which is the structural property that motivates a learned
    policy over convex-optimisation guidance (see the literature review's
    discussion of lossless convexification).
    """

    # ---- Geometry and mass ----
    mass: float = 45_000.0
    """Constant booster mass [kg]: ~22 t dry + ~23 t landing propellant reserve.

    Sized so the vehicle can actually descend under power. With the 845 kN
    Merlin and a 40% throttle floor, the minimum thrust is 338 kN; the
    vehicle must weigh more than that to descend at all. At 45 t it hovers
    at 52% throttle -- close to where a real booster sits on a landing burn,
    and leaving authority on both sides of hover.

    An earlier 30 t value made the task physically unachievable: minimum
    thrust exceeded weight, so the vehicle always decelerated upward and
    needed 856 m to arrest 50 m/s against a 250 m start. A trained policy
    arrived at 45.7 m/s not because it had failed to learn, but because
    nothing better was reachable.

    Mass is held *constant* rather than depleted. The proposal states this
    explicitly, and it is a deliberate simplification: propellant is still a
    scarce resource (tracked as a separate budget, see `propellant_budget`),
    but the mass-depletion coupling is removed. This avoids a class of bugs
    where a long burn silently changes the vehicle's dynamics mid-episode, at
    the cost of not modelling the (modest, <30%) mass change over a terminal
    burn.
    """

    length: float = 41.2
    """Overall booster length [m]. Falcon 9 first stage."""

    radius: float = 1.83
    """Booster outer radius [m]. Falcon 9 diameter is 3.66 m."""

    # ---- Inertia ----
    @property
    def inertia(self) -> tuple[float, float, float]:
        """Principal moments of inertia (Ixx, Iyy, Izz) [kg m^2].

        Uniform solid cylinder about its centre of mass:

            I_transverse = m (3 r^2 + L^2) / 12
            I_axial      = m r^2 / 2

        A real booster is a thin-walled shell with concentrated engine mass at
        the base, so the true transverse inertia is somewhat larger and the
        centre of mass sits lower. The uniform approximation keeps the ratio
        I_transverse / I_axial ~ 85 realistic, which is what governs the
        relative difficulty of attitude versus roll control, and the
        discrepancy is absorbed by the stage-2 inertia randomisation.
        """
        i_transverse = self.mass * (3.0 * self.radius**2 + self.length**2) / 12.0
        i_axial = 0.5 * self.mass * self.radius**2
        return (i_transverse, i_transverse, i_axial)

    @property
    def com_to_engine(self) -> float:
        """Distance from centre of mass to the engine gimbal point [m].

        Uniform-density assumption places the CoM at the geometric centre, so
        the thrust application point is half a body length below it. This
        moment arm is what converts gimbal deflection into pitch/yaw torque,
        so it directly sets the vehicle's attitude authority.
        """
        return 0.5 * self.length

    # ---- Propulsion ----
    max_thrust: float = 845_000.0
    """Maximum thrust [N]: one Merlin 1D at sea level."""

    min_throttle: float = 0.40
    """Minimum throttle fraction when the engine is lit [-].

    A liquid engine cannot be throttled continuously to zero. Merlin 1D is
    quoted at roughly 40% minimum. The admissible thrust set is therefore
    {0} union [0.4 T_max, T_max], which is non-convex -- the central
    difficulty that lossless convexification exists to resolve.
    """

    engine_can_shut_off: bool = False
    """Whether the policy may command zero thrust.

    Default False: the engine stays lit throughout the terminal phase, so
    throttle maps onto the connected interval [min_throttle, 1]. Allowing
    shutoff introduces a genuinely disconnected action set, which is harder
    to explore and is not needed for a terminal-phase study.
    """

    gimbal_max: float = 8.0 * DEG
    """Maximum thrust-vector deflection from the body axis [rad] (8 deg).

    The gimbal is constrained to a *cone*: ||delta|| <= gimbal_max, not a box.
    Clipping each gimbal axis independently would allow sqrt(2) times the
    deflection on the diagonal, overstating control authority by 41%.
    """

    gimbal_rate: float = 30.0 * DEG
    """Maximum gimbal slew rate [rad/s] (30 deg/s).

    The gimbal is an actuator with finite bandwidth, not an instantaneous
    command. Rate-limiting it means the commanded deflection is a target that
    the actual deflection chases, which prevents the policy from exploiting
    physically impossible instantaneous attitude changes.
    """

    max_roll_torque: float = 5_000.0
    """Maximum roll-axis control torque [N m].

    A gimbaled engine mounted on the roll axis produces *no* roll torque, so
    roll authority must come from a separate effector (cold-gas RCS or grid
    fins). Modelled here as a direct torque about the body z axis. The value
    is deliberately modest: roll authority on a real booster is weak compared
    with pitch/yaw, which is why axial inertia being ~85x smaller than
    transverse matters.
    """

    propellant_budget: float = 6_000.0
    """Propellant available for the terminal phase [kg].

    Consumption is integrated as mdot = T / (Isp * g0), and exhausting the
    budget terminates the episode. Decoupled from vehicle mass (see `mass`).

    This is the task's *only* resource constraint: there is no separate
    episode time limit (see SimConfig.max_episode_time). Fuel subsumes time
    here because the engine cannot shut off and its 40% throttle floor
    exceeds the 34.8% needed to hover, so the vehicle cannot loiter without
    burning propellant.

    Sized deliberately loose. A nominal envelope-tracking descent from 200 m
    costs ~1370 kg (8.0 s at 56% throttle), so 6000 kg is ~4.4x margin, or
    49 s of flight at minimum throttle. A tight budget would make fuel
    exhaustion the dominant failure mode during early training and starve the
    policy of the catch-reward signal it needs to learn anything at all.
    Tighten it later for a fuel-efficiency study, once catches are reliable.
    """

    isp: float = 282.0
    """Specific impulse [s]. Merlin 1D, sea level."""

    # ---- Derived performance figures ----
    @property
    def max_twr(self) -> float:
        """Maximum thrust-to-weight ratio [-]. ~2.9, so ample authority."""
        return self.max_thrust / (self.mass * GRAVITY)

    @property
    def max_decel(self) -> float:
        """Peak achievable deceleration when thrusting straight up [m/s^2]."""
        return self.max_thrust / self.mass - GRAVITY

    @property
    def min_decel(self) -> float:
        """Vertical acceleration at minimum throttle [m/s^2].

        Must be NEGATIVE, i.e. the vehicle still accelerates downward at the
        throttle floor. A positive value means minimum thrust exceeds weight,
        so the vehicle can never descend under power and the landing task is
        unachievable regardless of policy. `assert_controllable()` checks it.

        At 45 t with a 40% floor this is about -2.3 m/s^2, so the vehicle
        descends gently at minimum throttle and brakes hard at full throttle:
        authority on both sides of hover, which is what makes burn timing a
        real decision rather than a forced one.
        """
        return self.min_throttle * self.max_thrust / self.mass - GRAVITY

    @property
    def hover_throttle(self) -> float:
        """Throttle fraction at which thrust exactly balances weight [-]."""
        return self.mass * GRAVITY / self.max_thrust

    def assert_controllable(self) -> None:
        """Fail loudly if the vehicle cannot physically fly the task.

        Three independent ways a mass/thrust pairing can make the task
        impossible, each of which would otherwise present as a policy that
        stubbornly refuses to learn:

          * minimum thrust exceeds weight, so it can never descend;
          * maximum thrust cannot exceed weight, so it can never brake;
          * braking authority is too weak to arrest the initial descent
            within the available altitude.
        """
        if self.min_decel >= 0.0:
            raise ValueError(
                f"vehicle cannot descend under power: minimum thrust "
                f"{self.min_throttle * self.max_thrust / 1e3:.0f} kN exceeds "
                f"weight {self.mass * GRAVITY / 1e3:.0f} kN "
                f"(hover needs {self.hover_throttle:.1%} throttle but the "
                f"floor is {self.min_throttle:.1%}). Raise mass, lower "
                f"max_thrust, or lower min_throttle."
            )
        if self.max_decel <= 0.0:
            raise ValueError(
                f"vehicle cannot brake: max thrust-to-weight is "
                f"{self.max_twr:.2f}, must exceed 1.0"
            )

    @property
    def pitch_authority(self) -> float:
        """Peak pitch/yaw angular acceleration at full gimbal [rad/s^2].

        tau = T * sin(delta_max) * com_to_engine, then alpha = tau / I.
        """
        torque = self.max_thrust * math.sin(self.gimbal_max) * self.com_to_engine
        return torque / self.inertia[0]

    @property
    def mdot_max(self) -> float:
        """Propellant mass flow at full thrust [kg/s]."""
        return self.max_thrust / (self.isp * GRAVITY)

    def throttle_from_action(self, u: float) -> float:
        """Map a normalised action in [-1, 1] to a throttle fraction.

        The mapping is piecewise-linear and **centred on hover**: action 0
        holds altitude, negative descends, positive climbs. The throttle
        floor is still enforced by construction at action -1.

        Centring matters more than it looks. PPO initialises its policy mean
        at zero, so whatever action 0 means is what a fresh policy does for
        its first several thousand episodes. Under a naive affine map onto
        [min_throttle, 1], action 0 was 70% throttle = +3.34 m/s^2, i.e.
        climbing: the initial policy flew upward, tumbled (tail-first flight
        is aerodynamically unstable), and left the envelope. It therefore
        never sampled a descent and could not discover that descending earns
        reward. A scripted controller got 68% catches on the same stage while
        PPO got 0%, which is how the asymmetry was found.

        With hover at action 0, random exploration is symmetric about the one
        operating point the task is organised around.
        """
        u = float(np.clip(u, -1.0, 1.0))
        hover = self.hover_throttle
        if u >= 0.0:
            return hover + u * (1.0 - hover)
        return hover + u * (hover - self.min_throttle)

    def thrust_from_throttle(self, u: float) -> float:
        """Map a normalised action in [-1, 1] to thrust [N]."""
        return self.throttle_from_action(u) * self.max_thrust


# --------------------------------------------------------------------------
# Catcher
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CatcherConfig:
    """Mechazilla-inspired catcher tower.

    The tower is fixed in position and cannot translate. The arm assembly has
    exactly three controllable degrees of freedom:

      * yaw      -- rotation of the whole assembly about the vertical z axis
      * extend   -- radial extension/retraction of the arms
      * grip     -- the gap between the two arms (closing is the catch)

    The arms are *fixed in altitude*. This is the single most consequential
    constraint in the problem: the reachable set of catch points is an annulus
    at one altitude,

        C = {(r cos th, r sin th, z_catch) : r in [r_min, r_max]}

    so the catcher provides no vertical authority whatsoever, and altitude is
    the rocket's problem alone.
    """

    catch_altitude: float = 50.0
    """Altitude of the arm centreline [m].

    Kept as a configurable field rather than a constant so that a future
    vertically-actuated variant is a config change, not a refactor.
    """

    tower_offset: tuple[float, float] = (0.0, 0.0)
    """Tower (x, y) position [m]. Origin by default; the problem is
    rotationally symmetric about this axis, which `geometry` exploits."""

    # ---- Yaw ----
    yaw_rate_max: float = 0.35
    """Maximum arm yaw rate [rad/s] (~20 deg/s).

    Deliberately slow relative to the descent. A 180 deg azimuth error takes
    pi / 0.35 ~ 9 s to null, against a terminal descent of order 10-20 s. The
    policy therefore cannot defer the azimuth decision; it must commit early
    and hold the rocket to that azimuth. This single number is what creates
    the error-allocation behaviour the project sets out to study, so it should
    be changed only deliberately.
    """

    yaw_accel_max: float = 0.5
    """Maximum arm yaw angular acceleration [rad/s^2].

    The arm assembly is massive, so its rate cannot change instantaneously.
    Commands are treated as rate targets reached under this acceleration
    limit.
    """

    # ---- Radial extension ----
    r_min: float = 6.0
    """Minimum arm radius (fully retracted) [m]."""

    r_max: float = 14.0
    """Maximum arm radius (fully extended) [m]."""

    ext_rate_max: float = 2.0
    """Maximum radial extension/retraction speed [m/s]."""

    ext_accel_max: float = 4.0
    """Maximum radial acceleration [m/s^2]."""

    # ---- Grip ----
    grip_open: float = 6.0
    """Arm gap when fully open [m]. Must clear the booster diameter (3.66 m)
    with margin for approach error."""

    grip_closed: float = 3.5
    """Arm gap when closed on the vehicle [m]. Slightly under the booster
    diameter, representing arms bearing on the hardpoints."""

    grip_rate_max: float = 1.5
    """Maximum grip open/close rate [m/s]."""

    @property
    def annulus_width(self) -> float:
        """Radial extent of the reachable set [m]."""
        return self.r_max - self.r_min

    @property
    def yaw_time_180(self) -> float:
        """Time to swing the arms through 180 deg at max rate [s].

        The headline number for why azimuth must be committed early.
        """
        return math.pi / self.yaw_rate_max


# --------------------------------------------------------------------------
# Terminal conditions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CatchConditions:
    """The terminal constraint set defining a successful catch.

    Evaluated on the *interpolated* state at the instant the vehicle crosses
    the catch plane (see `geometry.interpolate_crossing`). A pointwise test at
    discrete timesteps would straddle the plane and discard valid catches.

    The clauses partition into three physical groups, and each is logged
    separately during training, because 'missed the annulus' and 'arrived too
    fast' are different control failures with different remedies.

    ---- Why v_z <= 2 m/s ----

    Contact dynamics are out of scope: once the arms touch the vehicle, the
    problem becomes a load-path and energy-absorption question rather than a
    guidance one. Treating the catch kinematically is only legitimate if the
    touch is soft enough that the structure is not the binding constraint.

    If the arms arrest the booster over a compliance stroke d, the mean
    dynamic load is

        F = m v^2 / (2 d)

    which for m = 30 t and d = 0.5 m gives

        v = 1 m/s ->   30 kN  = 0.10 x static weight
        v = 2 m/s ->  120 kN  = 0.41 x static weight     <-- chosen bound
        v = 3 m/s ->  270 kN  = 0.92 x static weight
        v = 5 m/s ->  750 kN  = 2.55 x static weight

    against the mg ~ 294 kN the arms must already carry statically. At 2 m/s
    the dynamic overshoot stays well below the static design load, so
    neglecting contact is defensible. Above ~3 m/s it is not.

    Note this makes the velocity clause the *binding* constraint: arresting
    ~50 m/s to 2 m/s needs roughly 70 m of altitude at the available
    deceleration, against a 50 m catch plane. That margin is intentionally
    tight and forces an early burn.
    """

    max_vertical_speed: float = 2.0
    """Maximum |v_z| at the catch plane [m/s]. See the load argument above."""

    max_lateral_speed: float = 1.0
    """Maximum horizontal speed at catch [m/s].

    Tighter than the vertical bound: lateral motion scrapes the vehicle along
    the arms rather than loading them axially, and the arms have no compliance
    in that direction.
    """

    max_radial_error: float = 1.0
    """Maximum |r_rocket - r_arm| [m]. Set by how far the grip can accommodate
    a misplaced vehicle."""

    max_azimuth_error: float = 5.0 * DEG
    """Maximum |theta_rocket - theta_arm| [rad] (5 deg).

    At r ~ 10 m, 5 deg is ~0.87 m of arc, comparable to the radial tolerance.
    """

    max_tilt: float = 5.0 * DEG
    """Maximum angle between the body axis and vertical [rad] (5 deg).

    A tilted booster contacts one arm before the other, concentrating load.
    """

    max_angular_rate: float = 5.0 * DEG
    """Maximum body angular rate magnitude at catch [rad/s] (5 deg/s)."""

    require_grip_closed: bool = True
    """Whether the arms must be commanded closed at the catch instant.

    Prevents the degenerate solution of flying a perfect approach through
    arms that were never actually closed.
    """


# --------------------------------------------------------------------------
# Initial conditions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class InitialConditions:
    """Distribution over episode start states.

    Only the *terminal* phase is simulated: the vehicle begins a few hundred
    metres up, already descending, as in the landing-DRL literature. This
    keeps episodes short enough to train in the available time while
    preserving the hard part of the problem.
    """

    altitude_range: tuple[float, float] = (250.0, 350.0)
    """Initial altitude above ground [m].

    Raised, and descent speeds lowered, to match the vehicle's real braking
    authority. At 45 t the peak deceleration is 9.0 m/s^2, so arresting
    50 m/s takes 139 m -- which does not fit above a 50 m catch plane from a
    200 m start. The pairing is checked by `validate_feasibility()`.
    """

    radial_range: tuple[float, float] = (20.0, 60.0)
    """Initial horizontal distance from the tower axis [m]."""

    azimuth_range: tuple[float, float] = (-math.pi, math.pi)
    """Initial azimuth about the tower [rad]. Full circle by default; the
    rotational symmetry makes this free, and it forces the arms to actually
    slew rather than starting conveniently aligned."""

    descent_speed_range: tuple[float, float] = (25.0, 45.0)
    """Initial downward speed [m/s].

    Lowered from 40-60 to fit the 9.0 m/s^2 braking authority: 45 m/s needs
    113 m to arrest, leaving real margin below a 250-350 m start.
    """

    lateral_speed_range: tuple[float, float] = (0.0, 10.0)
    """Initial horizontal speed magnitude [m/s]."""

    tilt_range: tuple[float, float] = (0.0, 10.0 * DEG)
    """Initial tilt from vertical [rad], up to 10 deg."""

    angular_rate_range: tuple[float, float] = (0.0, 5.0 * DEG)
    """Initial body angular rate magnitude [rad/s], up to 5 deg/s."""

    arm_yaw_range: tuple[float, float] = (-math.pi, math.pi)
    """Initial arm yaw [rad]. Randomised so the policy cannot rely on the
    arms starting aligned with the vehicle."""

    arm_radius_init: float | None = None
    """Initial arm radius [m]; None means mid-travel."""


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SimConfig:
    """Integration and episode settings."""

    physics_dt: float = 0.002
    """MuJoCo integration timestep [s] (500 Hz)."""

    frame_skip: int = 10
    """Physics steps per control step, giving a 50 Hz control rate."""

    max_episode_time: float = 90.0
    """Hard episode cap [s].

    NOT the task's time constraint -- that role belongs to the propellant
    budget (see RocketConfig.propellant_budget). This is a safety bound to
    stop a pathological trajectory looping forever, set far above any
    reachable episode: 6000 kg of propellant lasts 49 s even at minimum
    throttle, so a well-behaved episode can never reach 90 s and the cap is
    effectively invisible to the policy.

    It cannot simply be removed. Without it a vehicle that climbs out of the
    altitude bound's reach, or settles into a trajectory that never crosses
    the catch plane, would run until the rollout buffer fills.
    """

    world_radius: float = 400.0
    """Horizontal boundary [m]; leaving it terminates the episode."""

    max_altitude: float = 600.0
    """Upper altitude boundary [m]. Prevents the degenerate strategy of
    climbing away from the task to avoid a crash penalty."""

    enable_contact: bool = False
    """Whether arm/booster contact is simulated.

    Default False. The catch is adjudicated geometrically on the simulator's
    own state, with softness enforced as a terminal constraint. Contact
    dynamics are a structures problem, out of scope here, and tuning the
    solver to catch a 30 t cylinder without instability is a multi-day task.
    Set True only for small validation sets or demo video.
    """

    integrator: Literal["RK4", "implicitfast", "Euler"] = "RK4"
    """MuJoCo integrator. RK4 for accuracy on smooth, contact-free dynamics."""

    @property
    def control_dt(self) -> float:
        """Interval between policy decisions [s]."""
        return self.physics_dt * self.frame_skip

    @property
    def control_hz(self) -> float:
        """Policy decision rate [Hz]."""
        return 1.0 / self.control_dt

    @property
    def max_episode_steps(self) -> int:
        """Episode step limit in control steps."""
        return int(round(self.max_episode_time / self.control_dt))


# --------------------------------------------------------------------------
# Aerodynamics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AeroConfig:
    """Simple aerodynamic model.

    Terrestrial return differs from planetary landing chiefly in that the
    atmosphere is dense enough for drag and wind to be first-order effects
    rather than negligible. A full aero model is out of scope, so drag is
    modelled as an axial/transverse quadratic pair, which captures the
    dominant behaviour: a booster is far more draggy broadside than
    end-on, so tilting costs speed.
    """

    enabled: bool = True
    air_density: float = 1.225
    """Sea-level air density [kg/m^3]. Constant: over a 300 m descent the
    true variation is well under 5%."""

    cd_axial: float = 0.8
    """Drag coefficient along the body axis [-]."""

    cd_transverse: float = 1.2
    """Drag coefficient broadside [-]."""

    pitch_damping_scale: float = 1.0
    """Multiplier on the aerodynamic pitch-damping moment [-].

    Aerodynamic damping is physically real and essential: a rotating slender
    body sees a spanwise velocity gradient, and the resulting differential
    drag opposes the rotation. Without it the vehicle is a stiff but
    *undamped* rotational oscillator that accumulates angular rate without
    bound under gimbal excitation.

    The omission of this term produced terminal angular rates of 2035 deg/s
    in a trained policy, against a 284 deg/s ceiling from full gimbal
    authority -- physically impossible, which is how it was diagnosed.

    1.0 uses the slender-body estimate. Lower values model a less damped
    vehicle; zero reproduces the undamped bug and should only be used to
    demonstrate it.
    """

    cp_offset_fraction: float = 0.08
    """Centre-of-pressure offset above the centre of mass, as a fraction of
    body length [-].

    A real booster's centre of mass sits *below* its centre of pressure,
    because the engines are heavy and at the base. That makes the vehicle
    aerodynamically unstable in this flight regime: a small tilt generates a
    moment that increases the tilt, and the controller must actively counter
    it rather than relying on the airframe to weathercock upright.

    Set to zero to recover a neutrally stable vehicle. Non-zero by default
    because omitting it would make the task easier than reality in a way
    that flatters the result. At 8% of a 41.2 m body this is a 3.3 m arm.
    """

    @property
    def area_axial(self) -> float:
        """Reference area for axial flow [m^2] (base cross-section)."""
        return math.pi * 1.83**2

    @property
    def area_transverse(self) -> float:
        """Reference area broadside [m^2] (side projection)."""
        return 2.0 * 1.83 * 41.2


# --------------------------------------------------------------------------
# Top-level task configuration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskConfig:
    """Complete specification of one curriculum stage.

    Assembled from the component configs plus a handful of stage switches.
    Curriculum stages are produced by `replace()`-ing fields on a base
    instance, so a stage is data and can be serialised to YAML.
    """

    rocket: RocketConfig = field(default_factory=RocketConfig)
    catcher: CatcherConfig = field(default_factory=CatcherConfig)
    catch: CatchConditions = field(default_factory=CatchConditions)
    init: InitialConditions = field(default_factory=InitialConditions)
    sim: SimConfig = field(default_factory=SimConfig)
    aero: AeroConfig = field(default_factory=AeroConfig)

    # ---- Curriculum switches ----
    arms_enabled: bool = True
    """Whether the policy commands the arms.

    False freezes the arms and zeroes their action channels, reducing the
    task to fixed-target landing -- the stage-2 curriculum step, and the
    control condition for the decoupled-policy ablation.
    """

    fuel_limited: bool = True
    """Whether exhausting the propellant budget terminates the episode."""

    name: str = "base"
    """Stage identifier, used for run directories and logging."""

    def validate_feasibility(self) -> list[str]:
        """Check that the task is physically achievable before training.

        Zero success rate has two very different causes -- a policy that has
        not learned, and a task that cannot be done -- and they are
        indistinguishable from a training curve. This method rules out the
        second.

        It exists because of a real failure: a 30 t vehicle paired with a
        845 kN engine at a 40% throttle floor had minimum thrust exceeding
        weight, so it could never descend under power and needed 856 m to
        arrest 50 m/s from a 250 m start. Training ran to completion and
        reported 0/1000 catches with a 45.7 m/s median arrival speed. The
        policy was behaving correctly; the configuration was impossible.
        """
        problems: list[str] = []
        r, c, i = self.rocket, self.catcher, self.init

        try:
            r.assert_controllable()
        except ValueError as exc:
            problems.append(str(exc))
            return problems  # everything downstream is meaningless

        # Worst case: lowest start, fastest descent.
        usable = i.altitude_range[0] - c.catch_altitude
        v_max = i.descent_speed_range[1]
        needed = v_max * v_max / (2.0 * r.max_decel)
        if needed > usable:
            problems.append(
                f"cannot arrest the initial descent: {v_max:.0f} m/s needs "
                f"{needed:.0f} m at {r.max_decel:.1f} m/s^2, but only "
                f"{usable:.0f} m is available above the catch plane. Lower "
                f"descent_speed_range, raise altitude_range, or raise "
                f"max_decel (more thrust or less mass)."
            )
        elif needed > 0.75 * usable:
            problems.append(
                f"arresting the initial descent uses {needed / usable:.0%} of "
                f"the available altitude; little margin for manoeuvring"
            )

        # The arms must be able to reach a worst-case azimuth in time.
        descent_time = usable / max(v_max, 1e-9)
        slew_time = math.pi / max(c.yaw_rate_max, 1e-9)
        if self.arms_enabled and slew_time > 4.0 * descent_time:
            problems.append(
                f"arms cannot plausibly reach a 180 deg azimuth error: "
                f"{slew_time:.1f} s to slew versus {descent_time:.1f} s of "
                f"descent. The rocket must fly most of the way around, which "
                f"may be infeasible."
            )

        # The vehicle must start inside or near the reachable annulus.
        if i.radial_range[1] > 8.0 * c.r_max:
            problems.append(
                f"initial radius up to {i.radial_range[1]:.0f} m against an "
                f"annulus ending at {c.r_max:.0f} m; the lateral correction "
                f"may dominate the task"
            )

        return problems

    def summary(self) -> str:
        """Human-readable derived-quantity report.

        Printed at the start of training: these derived numbers are where
        a misconfigured vehicle shows up, and they are cheap to eyeball.
        """
        r, c, s = self.rocket, self.catcher, self.sim
        lines = [
            f"Task stage: {self.name}",
            f"  Vehicle      {r.mass / 1e3:.1f} t, {r.length:.1f} x {2 * r.radius:.2f} m",
            f"  Max T/W      {r.max_twr:.2f}  (peak decel {r.max_decel:.1f} m/s^2)",
            f"  Min throttle {r.min_throttle:.0%}  (net accel {r.min_decel:+.2f} m/s^2)",
            f"  Pitch auth.  {r.pitch_authority:.3f} rad/s^2 at {r.gimbal_max / DEG:.0f} deg gimbal",
            f"  Inertia      Ixx={r.inertia[0]:.3e}  Izz={r.inertia[2]:.3e} kg m^2",
            f"  Catch plane  z = {c.catch_altitude:.0f} m",
            f"  Annulus      r in [{c.r_min:.0f}, {c.r_max:.0f}] m",
            f"  Arm slew     {c.yaw_rate_max:.2f} rad/s  ({c.yaw_time_180:.1f} s for 180 deg)",
            f"  Control      {s.control_hz:.0f} Hz, physics {1 / s.physics_dt:.0f} Hz",
            f"  Episode      {s.max_episode_time:.0f} s ({s.max_episode_steps} steps)",
            f"  Arms         {'enabled' if self.arms_enabled else 'FROZEN'}",
            f"  Contact      {'ON' if s.enable_contact else 'off (kinematic catch)'}",
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Curriculum
# --------------------------------------------------------------------------


def stage_hover() -> TaskConfig:
    """Stage 1: attitude stabilisation and controlled vertical descent.

    The vehicle starts almost directly above the frozen arms, so the only
    thing it has to learn is to hold attitude and arrest its descent onto
    the catch plane. Terminal tolerances are loose.

    The initial radius must bracket the frozen arm radius. An earlier
    version started the vehicle at r = 0-5 m while the arms sat frozen at
    mid-travel r = 10 m, so it had to fly 5-10 m outward while descending --
    a lateral translation task wearing a hover task's name, and the policy
    could not satisfy the radial clause at all.
    """
    arm_r = 0.5 * (CatcherConfig().r_min + CatcherConfig().r_max)
    return TaskConfig(
        name="stage1_hover",
        arms_enabled=False,
        # Fuel-limited even here: with no episode time limit, fuel is the
        # only thing bounding an episode that never reaches the catch plane.
        fuel_limited=True,
        init=InitialConditions(
            altitude_range=(130.0, 170.0),
            # Centred on the frozen arm radius, so this is genuinely a
            # vertical-descent task.
            radial_range=(arm_r - 3.0, arm_r + 3.0),
            descent_speed_range=(5.0, 15.0),
            lateral_speed_range=(0.0, 2.0),
            tilt_range=(0.0, 3.0 * DEG),
            angular_rate_range=(0.0, 1.0 * DEG),
            # Arms frozen at zero yaw, and the vehicle starts at a matching
            # azimuth, so the azimuth clause is satisfiable from the start.
            azimuth_range=(-10.0 * DEG, 10.0 * DEG),
            arm_yaw_range=(0.0, 0.0),
            arm_radius_init=arm_r,
        ),
        catch=CatchConditions(
            max_vertical_speed=4.0,
            max_lateral_speed=3.0,
            max_radial_error=4.0,
            max_azimuth_error=30.0 * DEG,
            max_tilt=15.0 * DEG,
            max_angular_rate=15.0 * DEG,
            require_grip_closed=False,
        ),
    )


def stage_fixed_azimuth() -> TaskConfig:
    """Stage 2: precision approach to a *stationary* catcher.

    The arms are frozen but the vehicle now starts off-axis at realistic
    descent speeds, so it must fly to a specific point on the annulus. This
    isolates the rocket-control problem from the coordination problem, and is
    the control condition for the decoupled-policy ablation.
    """
    return TaskConfig(
        name="stage2_fixed_azimuth",
        arms_enabled=False,
        fuel_limited=True,
        init=InitialConditions(
            altitude_range=(220.0, 300.0),
            # Spans the annulus so the vehicle must choose a radius, but
            # starts within reach of the frozen arms at mid-travel.
            radial_range=(5.0, 20.0),
            descent_speed_range=(20.0, 35.0),
            lateral_speed_range=(0.0, 5.0),
            tilt_range=(0.0, 5.0 * DEG),
            angular_rate_range=(0.0, 2.0 * DEG),
            azimuth_range=(-30.0 * DEG, 30.0 * DEG),
            arm_yaw_range=(0.0, 0.0),
            arm_radius_init=0.5 * (CatcherConfig().r_min + CatcherConfig().r_max),
        ),
        catch=CatchConditions(
            max_vertical_speed=3.0,
            max_lateral_speed=2.0,
            max_radial_error=2.0,
            max_azimuth_error=15.0 * DEG,
            max_tilt=10.0 * DEG,
            max_angular_rate=10.0 * DEG,
            require_grip_closed=False,
        ),
    )


def stage_full_catch() -> TaskConfig:
    """Stage 3: the full task. Arms live, full initial dispersion, fuel limited.

    This is where the coordination problem appears: arm yaw is slow enough
    that the policy must commit to a catch azimuth early and then hold the
    vehicle to it, trading rocket manoeuvring (which costs propellant and
    risks attitude excursions) against arm motion (cheap but rate-limited).
    """
    return TaskConfig(
        name="stage3_full_catch",
        arms_enabled=True,
        fuel_limited=True,
    )


def stage_noisy() -> TaskConfig:
    """Stage 4: the full task under noise and uncertainty.

    Identical dynamics to stage 3; the noise channels live in
    `randomize.NoiseConfig` and are attached by the environment. Separated
    so that the stage-3 policy can be evaluated here *without retraining*,
    which is the project's headline robustness comparison.
    """
    return replace(stage_full_catch(), name="stage4_noisy")


def stage_descend() -> TaskConfig:
    """Stage 0: get the vehicle onto the catch plane at all.

    The purpose of this stage is to make the first successful catches happen
    by accident, which is the only way to bootstrap a conjunctive terminal
    reward. Six simultaneous conditions must hold for a catch, so until one
    occurs the policy sees every plane crossing as a guaranteed penalty and
    learns to avoid the plane -- the sparse-conjunctive exploration trap.

    Observed directly: with stage-1 tolerances a policy descended cleanly for
    200 steps (radius holding at 8-9 m, tilt under 1 deg, speed bleeding off
    as intended), then deliberately gimballed over to 160 deg of tilt. Tipping
    over kept it airborne and deferred a -50 it could not avoid.

    So the tolerances here are wide enough that a merely competent descent
    succeeds, and `miss_penalty` is small relative to shaping (set via the
    stage's own reward config) so arriving imperfectly is not worse than not
    arriving.
    """
    arm_r = 0.5 * (CatcherConfig().r_min + CatcherConfig().r_max)
    return TaskConfig(
        name="stage0_descend",
        arms_enabled=False,
        fuel_limited=True,
        init=InitialConditions(
            altitude_range=(100.0, 130.0),
            radial_range=(arm_r - 2.0, arm_r + 2.0),
            descent_speed_range=(5.0, 10.0),
            lateral_speed_range=(0.0, 1.0),
            tilt_range=(0.0, 2.0 * DEG),
            angular_rate_range=(0.0, 0.5 * DEG),
            azimuth_range=(-5.0 * DEG, 5.0 * DEG),
            arm_yaw_range=(0.0, 0.0),
            arm_radius_init=arm_r,
        ),
        catch=CatchConditions(
            # Deliberately permissive: a controlled arrival anywhere near the
            # arms counts. These tighten over the curriculum.
            max_vertical_speed=10.0,
            max_lateral_speed=8.0,
            max_radial_error=8.0,
            max_azimuth_error=60.0 * DEG,
            max_tilt=30.0 * DEG,
            max_angular_rate=40.0 * DEG,
            require_grip_closed=False,
        ),
    )


CURRICULUM = {
    "stage0_descend": stage_descend,
    "stage1_hover": stage_hover,
    "stage2_fixed_azimuth": stage_fixed_azimuth,
    "stage3_full_catch": stage_full_catch,
    "stage4_noisy": stage_noisy,
}


def get_stage(name: str) -> TaskConfig:
    """Look up a curriculum stage by name."""
    if name not in CURRICULUM:
        raise KeyError(f"unknown stage {name!r}; available: {sorted(CURRICULUM)}")
    return CURRICULUM[name]()
