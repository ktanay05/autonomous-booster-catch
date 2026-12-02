"""Catcher kinematics, catch-plane detection, and terminal-condition evaluation.

This module is deliberately free of MuJoCo and of RL machinery: it operates on
plain arrays so that every geometric claim can be unit-tested against closed
form. The environment calls into it; it never calls back.

Three things live here:

  1. Attitude conversions (quaternion -> rotation matrix, tilt, body-frame
     gravity) used to build observations without ever exposing Euler angles.
  2. The catcher's reachable set and the relative geometry between vehicle and
     arms, expressed in a tower-centred cylindrical frame.
  3. Catch detection, which interpolates the catch-plane crossing and then
     evaluates the terminal constraint set clause by clause.

---- On the crossing interpolation ----

The catch is an *event*: the instant the vehicle's centre of mass crosses the
plane z = z_catch. It is not a state that can be tested pointwise.

At 50 Hz control and a 50 m/s descent the vehicle advances 1 m per control
step, and even on a well-flown 2 m/s terminal approach it advances 4 cm per
step. A naive test of the form `abs(z - z_catch) < tol` therefore has two
failure modes, both silent:

  * if tol is small, the vehicle steps straight over the plane and a perfectly
    good catch is recorded as a miss;
  * if tol is large, the test fires early or late, so the velocity and
    attitude it reads are not those at the crossing.

Either way the reward signal acquires noise that is indistinguishable from a
learning failure, and days get spent tuning hyperparameters against a geometry
bug. The remedy is to detect the *sign change* of (z - z_catch) across a step
and linearly interpolate the state to the crossing instant. Over one 20 ms
control step with bounded acceleration the trajectory is very nearly straight,
so linear interpolation is accurate to well under the terminal tolerances.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import CatcherConfig, CatchConditions

# --------------------------------------------------------------------------
# Attitude
# --------------------------------------------------------------------------
#
# MuJoCo stores quaternions scalar-first, (w, x, y, z), and that convention is
# used throughout this module. SciPy uses scalar-last, so never pass these
# arrays to SciPy rotations without reordering.


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Rotation matrix (body -> world) from a scalar-first unit quaternion.

    Args:
        quat: shape (4,), ordered (w, x, y, z).

    Returns:
        shape (3, 3) rotation matrix R such that ``v_world = R @ v_body``.
    """
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def body_axis(quat: np.ndarray) -> np.ndarray:
    """World-frame direction of the vehicle's long (body +z) axis.

    This is the third column of the rotation matrix, computed directly to
    avoid building the full matrix.
    """
    w, x, y, z = quat
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def tilt_angle(quat: np.ndarray) -> float:
    """Angle between the body axis and world vertical [rad].

    Zero means perfectly upright. This is the attitude error that matters for
    a catch, and unlike an Euler triple it is a single well-conditioned
    scalar with no wrap or gimbal-lock pathology.
    """
    # clip guards against |cos| marginally exceeding 1 from round-off
    return float(math.acos(np.clip(body_axis(quat)[2], -1.0, 1.0)))


def gravity_in_body(quat: np.ndarray) -> np.ndarray:
    """Unit world-down vector expressed in the body frame.

    This is the attitude representation handed to the policy. It is the third
    *row* of R (equivalently the third column of R^T), negated.

    Preferred over Euler angles for two reasons: it is continuous everywhere
    on SO(3), so there is no wrap discontinuity for the network to waste
    capacity on, and it is exactly what an onboard accelerometer measures,
    which keeps the observation physically honest.

    Note it discards rotation *about* the gravity vector -- i.e. roll -- so
    the observation must carry body rates alongside it.
    """
    w, x, y, z = quat
    # third row of R, i.e. R^T applied to world +z
    up_body = np.array(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    )
    return -up_body


def quat_from_tilt(tilt: float, tilt_azimuth: float, roll: float = 0.0) -> np.ndarray:
    """Build a quaternion from a tilt magnitude and the direction of tilt.

    Used to sample initial attitudes: `tilt` sets how far from vertical the
    vehicle leans and `tilt_azimuth` sets which way, which is a far more
    natural parameterisation for initial conditions than Euler angles.

    Args:
        tilt: angle from vertical [rad].
        tilt_azimuth: direction of lean, measured in the world xy plane [rad].
        roll: rotation about the body axis [rad].

    Returns:
        shape (4,) unit quaternion, scalar-first.
    """
    # Rotate about the horizontal axis perpendicular to the lean direction.
    axis = np.array([-math.sin(tilt_azimuth), math.cos(tilt_azimuth), 0.0])
    half = 0.5 * tilt
    q_tilt = np.array(
        [math.cos(half), *(math.sin(half) * axis)]
    )
    if roll == 0.0:
        return q_tilt
    half_r = 0.5 * roll
    q_roll = np.array([math.cos(half_r), 0.0, 0.0, math.sin(half_r)])
    return quat_multiply(q_tilt, q_roll)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two scalar-first quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


# --------------------------------------------------------------------------
# Angles
# --------------------------------------------------------------------------


def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle (or array) into the half-open interval [-pi, pi).

    Used for every azimuth difference in this module. Taking a raw difference
    of two azimuths produces errors up to 2*pi, which would make a vehicle at
    +179 deg and arms at -179 deg appear 358 deg apart rather than 2 deg --
    and would command a full-rate slew the long way around the circle.

    The interval is half-open at +pi: an error of exactly 180 deg returns
    -pi, not +pi. Which side it lands on is arbitrary (turning either way is
    equally far) but the convention must be fixed, because a sign flip here
    would otherwise appear as a discontinuity in the observation.
    """
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, low: float, high: float) -> float:
    """Scalar clamp. Explicit because np.clip on scalars returns an array."""
    return float(min(max(value, low), high))


# --------------------------------------------------------------------------
# Catcher state and kinematics
# --------------------------------------------------------------------------


@dataclass
class ArmState:
    """Instantaneous configuration of the catcher arm assembly.

    Mutable, and advanced in place by `step_arms`, since there is exactly one
    arm assembly per environment and copying it per step is pointless.
    """

    yaw: float = 0.0
    """Arm azimuth about the tower axis [rad]."""

    yaw_rate: float = 0.0
    """Arm yaw rate [rad/s]."""

    radius: float = 10.0
    """Current arm radius from the tower axis [m]."""

    radius_rate: float = 0.0
    """Radial extension rate [m/s]."""

    grip: float = 6.0
    """Current gap between the arms [m]."""

    def copy(self) -> ArmState:
        return ArmState(
            self.yaw, self.yaw_rate, self.radius, self.radius_rate, self.grip
        )


def arm_catch_point(arms: ArmState, cfg: CatcherConfig) -> np.ndarray:
    """World position of the centre of the arm grip [m].

    This is the point the vehicle must arrive at. Note the z component is
    fixed: the arms have no vertical authority, so this point only ever moves
    on a horizontal annulus.
    """
    cx, cy = cfg.tower_offset
    return np.array(
        [
            cx + arms.radius * math.cos(arms.yaw),
            cy + arms.radius * math.sin(arms.yaw),
            cfg.catch_altitude,
        ]
    )


def arm_catch_velocity(arms: ArmState, cfg: CatcherConfig) -> np.ndarray:
    """World velocity of the grip centre [m/s].

    Differentiating the catch point with respect to time gives the sum of a
    tangential term from yaw rate and a radial term from extension:

        v = r' * r_hat + r * yaw' * theta_hat

    The terminal condition is on *relative* velocity, so this matters: arms
    sweeping at 0.35 rad/s at 14 m radius move at ~4.9 m/s, which is well
    above the 1 m/s lateral tolerance. The policy must therefore slow the
    arms before the catch, not merely position them -- a constraint that is
    easy to miss if the arms are treated as a static target.
    """
    cos_y, sin_y = math.cos(arms.yaw), math.sin(arms.yaw)
    return np.array(
        [
            arms.radius_rate * cos_y - arms.radius * arms.yaw_rate * sin_y,
            arms.radius_rate * sin_y + arms.radius * arms.yaw_rate * cos_y,
            0.0,
        ]
    )


def step_arms(
    arms: ArmState,
    action: np.ndarray,
    cfg: CatcherConfig,
    dt: float,
    frozen: bool = False,
) -> ArmState:
    """Advance the arm state by one control step under rate and travel limits.

    The three action channels are *rate targets* in [-1, 1], not positions.
    Rate targets are chased under an acceleration limit, which prevents the
    policy from commanding physically impossible instantaneous reversals of a
    massive arm assembly.

    Args:
        arms: current arm state, modified in place and returned.
        action: shape (3,) in [-1, 1] -- (yaw rate, extension rate, grip rate).
            Grip is signed: negative closes, positive opens.
        cfg: catcher configuration supplying the limits.
        dt: control timestep [s].
        frozen: if True the arms are held still, ignoring `action`. Used by
            the early curriculum stages and by the decoupled-policy ablation.

    Returns:
        The same `ArmState` instance, advanced.
    """
    if frozen:
        arms.yaw_rate = 0.0
        arms.radius_rate = 0.0
        return arms

    a_yaw, a_ext, a_grip = (float(v) for v in action[:3])

    # --- Yaw: rate target reached under an acceleration limit ---
    yaw_target = clamp(a_yaw, -1.0, 1.0) * cfg.yaw_rate_max
    dv = clamp(
        yaw_target - arms.yaw_rate,
        -cfg.yaw_accel_max * dt,
        cfg.yaw_accel_max * dt,
    )
    arms.yaw_rate += dv
    arms.yaw = float(wrap_to_pi(arms.yaw + arms.yaw_rate * dt))

    # --- Radius: same scheme, but with hard travel stops ---
    ext_target = clamp(a_ext, -1.0, 1.0) * cfg.ext_rate_max
    dr = clamp(
        ext_target - arms.radius_rate,
        -cfg.ext_accel_max * dt,
        cfg.ext_accel_max * dt,
    )
    arms.radius_rate += dr
    new_radius = arms.radius + arms.radius_rate * dt
    if new_radius <= cfg.r_min:
        # Stop dead at the travel limit. The rate must be zeroed, not merely
        # clipped: carrying inward velocity while pinned at r_min would let
        # the arms "spring" back out the instant the command reversed, and
        # would leave a nonzero radius_rate in the observation and in the
        # grip-velocity term while the arms are physically stationary.
        arms.radius = cfg.r_min
        arms.radius_rate = 0.0
    elif new_radius >= cfg.r_max:
        arms.radius = cfg.r_max
        arms.radius_rate = 0.0
    else:
        arms.radius = new_radius

    # --- Grip: directly rate-limited, no acceleration limit (light, fast) ---
    grip_rate = clamp(a_grip, -1.0, 1.0) * cfg.grip_rate_max
    arms.grip = clamp(
        arms.grip + grip_rate * dt, cfg.grip_closed, cfg.grip_open
    )

    return arms


def in_reachable_set(point: np.ndarray, cfg: CatcherConfig) -> bool:
    """Whether a world point lies on the catcher's reachable annulus.

    Membership ignores altitude: the test is whether the *horizontal* radius
    lies within arm travel, since the arms can reach any azimuth given time.
    """
    cx, cy = cfg.tower_offset
    r = math.hypot(point[0] - cx, point[1] - cy)
    return cfg.r_min <= r <= cfg.r_max


# --------------------------------------------------------------------------
# Relative geometry
# --------------------------------------------------------------------------


@dataclass
class RelativeGeometry:
    """Vehicle position and velocity relative to the arms, in cylindrical form.

    Expressed in a tower-centred cylindrical frame, and crucially using the
    *relative* azimuth rather than two absolute azimuths. The problem is
    invariant to rotation about the tower axis, so absolute azimuth is a
    nuisance dimension; removing it shrinks what the policy must learn at no
    cost in information.
    """

    radius: float
    """Vehicle horizontal distance from the tower axis [m]."""

    azimuth_error: float
    """Vehicle azimuth minus arm azimuth, wrapped to (-pi, pi] [rad]."""

    radial_error: float
    """Vehicle radius minus arm radius [m]."""

    height_error: float
    """Vehicle altitude minus the catch plane [m]. Positive means above."""

    radial_velocity: float
    """Rate of change of vehicle radius [m/s]."""

    tangential_velocity: float
    """Vehicle velocity component along the local azimuth direction [m/s]."""

    vertical_velocity: float
    """Vehicle vertical velocity [m/s]. Negative means descending."""

    relative_speed: float
    """Magnitude of vehicle velocity relative to the moving grip [m/s]."""

    lateral_relative_speed: float
    """Horizontal component of the relative velocity [m/s]."""

    distance_to_grip: float
    """Straight-line distance from vehicle to grip centre [m]."""


def relative_geometry(
    pos: np.ndarray, vel: np.ndarray, arms: ArmState, cfg: CatcherConfig
) -> RelativeGeometry:
    """Compute the vehicle's position and velocity relative to the arms."""
    cx, cy = cfg.tower_offset
    dx, dy = pos[0] - cx, pos[1] - cy
    radius = math.hypot(dx, dy)

    # Local cylindrical basis at the vehicle's azimuth. At the tower axis the
    # azimuth is undefined; fall back to the x axis so the frame stays finite.
    if radius > 1e-9:
        r_hat = np.array([dx / radius, dy / radius, 0.0])
        azimuth = math.atan2(dy, dx)
    else:
        r_hat = np.array([1.0, 0.0, 0.0])
        azimuth = 0.0
    t_hat = np.array([-r_hat[1], r_hat[0], 0.0])

    grip_vel = arm_catch_velocity(arms, cfg)
    rel_vel = vel - grip_vel

    return RelativeGeometry(
        radius=radius,
        azimuth_error=float(wrap_to_pi(azimuth - arms.yaw)),
        radial_error=radius - arms.radius,
        height_error=float(pos[2] - cfg.catch_altitude),
        radial_velocity=float(np.dot(vel, r_hat)),
        tangential_velocity=float(np.dot(vel, t_hat)),
        vertical_velocity=float(vel[2]),
        relative_speed=float(np.linalg.norm(rel_vel)),
        lateral_relative_speed=float(np.linalg.norm(rel_vel[:2])),
        distance_to_grip=float(
            np.linalg.norm(pos - arm_catch_point(arms, cfg))
        ),
    )


# --------------------------------------------------------------------------
# Catch-plane crossing
# --------------------------------------------------------------------------


@dataclass
class CrossingState:
    """Interpolated vehicle state at the instant of catch-plane crossing."""

    fraction: float
    """Where in the step the crossing occurred, in [0, 1]. 0 means at the
    start, 1 at the end. Reported so tests can confirm the interpolation is
    actually being exercised rather than always firing at an endpoint."""

    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    omega: np.ndarray


def detect_crossing(
    z_before: float,
    z_after: float,
    catch_altitude: float,
) -> float | None:
    """Fraction of the step at which the vehicle crossed the catch plane.

    Detects a *downward* crossing only: the vehicle must be at or above the
    plane before the step and below it after. An upward crossing is a vehicle
    climbing back through the plane, which is not a catch attempt.

    Args:
        z_before: altitude at the start of the control step [m].
        z_after: altitude at the end [m].
        catch_altitude: the catch plane [m].

    Returns:
        The crossing fraction in [0, 1], or None if no downward crossing
        occurred during the step.
    """
    h_before = z_before - catch_altitude
    h_after = z_after - catch_altitude

    if h_before < 0.0 or h_after >= 0.0:
        # Either already below the plane, or still above it.
        return None

    denom = h_before - h_after
    if denom <= 1e-12:
        # Degenerate: started exactly on the plane with no vertical motion.
        return 0.0
    return float(clamp(h_before / denom, 0.0, 1.0))


def interpolate_crossing(
    fraction: float,
    state_before: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    state_after: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> CrossingState:
    """Linearly interpolate the vehicle state to the crossing instant.

    Over one control step (20 ms) with bounded acceleration the trajectory is
    very nearly straight, so linear interpolation of position and velocity is
    accurate to far better than the terminal tolerances. Quaternions are
    interpolated linearly and renormalised; over the small angle swept in one
    step this is indistinguishable from a proper slerp.

    Args:
        fraction: crossing fraction from `detect_crossing`.
        state_before: (pos, vel, quat, omega) at the start of the step.
        state_after: the same at the end.

    Returns:
        The interpolated `CrossingState`.
    """
    p0, v0, q0, w0 = state_before
    p1, v1, q1, w1 = state_after
    f = fraction

    # q and -q are the same rotation. Blend within one hemisphere, or a
    # sign flip between steps would average to a near-zero quaternion.
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    quat = (1.0 - f) * q0 + f * q1
    norm = np.linalg.norm(quat)
    quat = quat / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])

    return CrossingState(
        fraction=f,
        pos=(1.0 - f) * p0 + f * p1,
        vel=(1.0 - f) * v0 + f * v1,
        quat=quat,
        omega=(1.0 - f) * w0 + f * w1,
    )


# --------------------------------------------------------------------------
# Terminal condition evaluation
# --------------------------------------------------------------------------


@dataclass
class CatchOutcome:
    """Clause-by-clause verdict on a catch attempt.

    Every clause is retained rather than collapsed to a boolean, because
    *which* condition failed is the diagnostic that matters: arriving fast and
    missing the annulus are different control failures with different
    remedies, and the distribution of failure modes across clauses is most of
    the project's results section.
    """

    success: bool

    # Individual clauses, True when satisfied
    vertical_speed_ok: bool
    lateral_speed_ok: bool
    radial_ok: bool
    azimuth_ok: bool
    tilt_ok: bool
    angular_rate_ok: bool
    grip_ok: bool

    # The measured values, for logging terminal-error distributions
    vertical_speed: float
    lateral_speed: float
    radial_error: float
    azimuth_error: float
    tilt: float
    angular_rate: float

    def failed_clauses(self) -> list[str]:
        """Names of the clauses that were violated."""
        checks = {
            "vertical_speed": self.vertical_speed_ok,
            "lateral_speed": self.lateral_speed_ok,
            "radial": self.radial_ok,
            "azimuth": self.azimuth_ok,
            "tilt": self.tilt_ok,
            "angular_rate": self.angular_rate_ok,
            "grip": self.grip_ok,
        }
        return [name for name, ok in checks.items() if not ok]


def evaluate_catch(
    crossing: CrossingState,
    arms: ArmState,
    cat_cfg: CatcherConfig,
    conditions: CatchConditions,
) -> CatchOutcome:
    """Evaluate the terminal constraint set at a catch-plane crossing.

    Velocities are measured *relative to the moving grip*, not in the inertial
    frame. This matters because the arms can be sweeping at several m/s at
    full extension, so an inertially slow vehicle may still be moving fast
    with respect to the arms that must absorb its momentum.
    """
    rel = relative_geometry(crossing.pos, crossing.vel, arms, cat_cfg)

    grip_vel = arm_catch_velocity(arms, cat_cfg)
    rel_vel = crossing.vel - grip_vel

    vertical_speed = abs(float(rel_vel[2]))
    lateral_speed = float(np.linalg.norm(rel_vel[:2]))
    radial_error = abs(rel.radial_error)
    azimuth_error = abs(rel.azimuth_error)
    tilt = tilt_angle(crossing.quat)
    angular_rate = float(np.linalg.norm(crossing.omega))

    grip_closed = arms.grip <= cat_cfg.grip_closed + 1e-6

    clauses = {
        "vertical_speed_ok": vertical_speed <= conditions.max_vertical_speed,
        "lateral_speed_ok": lateral_speed <= conditions.max_lateral_speed,
        "radial_ok": radial_error <= conditions.max_radial_error,
        "azimuth_ok": azimuth_error <= conditions.max_azimuth_error,
        "tilt_ok": tilt <= conditions.max_tilt,
        "angular_rate_ok": angular_rate <= conditions.max_angular_rate,
        "grip_ok": grip_closed or not conditions.require_grip_closed,
    }

    return CatchOutcome(
        success=all(clauses.values()),
        **clauses,
        vertical_speed=vertical_speed,
        lateral_speed=lateral_speed,
        radial_error=rel.radial_error,
        azimuth_error=rel.azimuth_error,
        tilt=tilt,
        angular_rate=angular_rate,
    )


# --------------------------------------------------------------------------
# Feasibility diagnostics
# --------------------------------------------------------------------------


def stopping_distance(speed: float, decel: float) -> float:
    """Altitude needed to arrest `speed` at constant `decel` [m].

    Used to sanity-check that an initial condition is survivable at all. If
    the required distance exceeds the available altitude, no policy can
    succeed and the episode is unwinnable -- which, if it happens often, looks
    exactly like a failure to learn.
    """
    if decel <= 0.0:
        return math.inf
    return speed * speed / (2.0 * decel)


def azimuth_slew_time(azimuth_error: float, yaw_rate_max: float) -> float:
    """Time for the arms to null an azimuth error at maximum rate [s].

    The other half of the feasibility question: the arms may be physically
    unable to reach the vehicle's azimuth before it arrives, in which case
    the *vehicle* must fly around to meet them. Comparing this against time
    to the catch plane is precisely the trade the policy has to learn.
    """
    if yaw_rate_max <= 0.0:
        return math.inf
    return abs(wrap_to_pi(azimuth_error)) / yaw_rate_max
