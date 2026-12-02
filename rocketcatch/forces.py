"""Action-to-wrench mapping: thrust, gimbal, roll authority, aerodynamics.

Kept in Python rather than expressed as MJCF actuators so that every mapping
from a normalised action to a physical force is unit-testable in isolation.
MJCF `gear` strings are compact but opaque, and a sign error in one is
invisible until a policy diverges.

---- The gimbal model ----

A booster steers by swivelling its engine. Deflecting the thrust vector by an
angle delta from the body axis produces a side force and, because the engine
sits a distance L below the centre of mass, a torque L*T*sin(delta) that
rotates the vehicle. Two consequences follow, and both matter:

  * Translation and attitude are *coupled*. The vehicle cannot produce a side
    force without also producing a torque, so lateral translation requires
    deliberately tilting and then recovering. This is the central difficulty
    of the task, and it is absent from any model that commands body torques
    directly.

  * The gimbal produces *no roll torque*. The thrust line passes through the
    roll axis, so sin(delta) about it is zero by construction. Roll authority
    must come from a separate effector -- cold-gas thrusters or grid fins --
    modelled here as a direct torque.

The deflection is constrained to a cone, ||delta|| <= delta_max, not a box.
Clipping each axis independently would permit sqrt(2) * delta_max on the
diagonal, overstating control authority by 41%.
"""

from __future__ import annotations

import math

import numpy as np

from .config import AeroConfig, RocketConfig
from .geometry import quat_to_matrix


# --------------------------------------------------------------------------
# Gimbal state
# --------------------------------------------------------------------------


class GimbalState:
    """Actual gimbal deflection, which lags the commanded deflection.

    The gimbal is a hydraulic actuator with finite slew rate, not an
    instantaneous command. Modelling it as instantaneous would let the policy
    exploit attitude changes no real vehicle could execute, and such a policy
    would fail immediately on hardware -- the classic form of a learned
    controller that is really exploiting a simulator artefact.
    """

    def __init__(self) -> None:
        self.deflection = np.zeros(2)  # (pitch, yaw) components, radians

    def reset(self) -> None:
        self.deflection[:] = 0.0

    def update(self, command: np.ndarray, cfg: RocketConfig, dt: float) -> np.ndarray:
        """Slew the actual deflection toward the command, then clip to the cone.

        Args:
            command: shape (2,) normalised in [-1, 1], scaled to gimbal_max.
            cfg: rocket configuration supplying the cone and rate limits.
            dt: control timestep [s].

        Returns:
            The actual deflection (2,) in radians, as a view into this state.
        """
        target = np.clip(command[:2], -1.0, 1.0) * cfg.gimbal_max

        # Rate-limit the approach to the target.
        delta = target - self.deflection
        max_step = cfg.gimbal_rate * dt
        norm = np.linalg.norm(delta)
        if norm > max_step and norm > 1e-12:
            delta *= max_step / norm
        self.deflection += delta

        # Clip into the cone. Scaling the vector preserves the commanded
        # *direction*, whereas clipping components independently would both
        # exceed the cone and rotate the thrust direction.
        norm = np.linalg.norm(self.deflection)
        if norm > cfg.gimbal_max and norm > 1e-12:
            self.deflection *= cfg.gimbal_max / norm

        return self.deflection


# --------------------------------------------------------------------------
# Thrust
# --------------------------------------------------------------------------


def thrust_body_vector(
    throttle_frac: float, deflection: np.ndarray, cfg: RocketConfig
) -> np.ndarray:
    """Thrust vector in the body frame [N].

    With zero deflection the thrust points along +z_body (out of the engine,
    pushing the vehicle forward along its own axis). A deflection of
    (delta_x, delta_y) tilts that vector, producing components along body x
    and y.

    Small-angle forms are avoided: at the 8 degree cone limit, sin(delta)
    differs from delta by 0.3%, which is small, but the exact form costs
    nothing and keeps the model honest at larger deflections if the cone is
    ever widened.
    """
    thrust = throttle_frac * cfg.max_thrust
    dx, dy = float(deflection[0]), float(deflection[1])

    # Treat the deflection as a rotation of the thrust axis: the magnitude is
    # the cone angle and the direction sets the azimuth within the cone.
    angle = math.hypot(dx, dy)
    if angle < 1e-12:
        return np.array([0.0, 0.0, thrust])

    # Unit vector in the plane normal to the body axis, giving the direction
    # the thrust tilts toward.
    ux, uy = dx / angle, dy / angle
    sin_a, cos_a = math.sin(angle), math.cos(angle)
    return thrust * np.array([ux * sin_a, uy * sin_a, cos_a])


def thrust_torque(
    thrust_vec_body: np.ndarray, roll_torque: float, cfg: RocketConfig
) -> np.ndarray:
    """Body-frame torque from a gimbaled thrust, plus roll authority [N m].

    The torque is r x F, where r is the vector from the centre of mass to the
    engine mount: r = (0, 0, -L) with L = com_to_engine. Expanding the cross
    product:

        tau_x = -L * F_y   (wait: r x F with r = (0,0,-L))
        tau   = (0,0,-L) x (Fx,Fy,Fz) = (0*Fz - (-L)*Fy, (-L)*Fx - 0*Fz, 0)
              = (L*Fy, -L*Fx, 0)

    Note the z component is identically zero: a gimbaled engine on the roll
    axis cannot produce roll torque, which is why `roll_torque` is a separate
    argument supplied by a different effector.
    """
    lever = cfg.com_to_engine
    fx, fy = float(thrust_vec_body[0]), float(thrust_vec_body[1])
    return np.array([lever * fy, -lever * fx, roll_torque])


# --------------------------------------------------------------------------
# Aerodynamics
# --------------------------------------------------------------------------


def aero_wrench(
    velocity_world: np.ndarray,
    quat: np.ndarray,
    cfg: AeroConfig,
    rocket: RocketConfig,
    omega_body: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aerodynamic force and torque, both in the body frame.

    A slender booster is far draggier broadside than end-on, so drag is
    resolved into axial and transverse components with separate coefficients
    and reference areas. The practical effect is that tilting to translate
    costs speed, which is a real part of why terrestrial return is harder
    than planetary landing.

    Three moment contributions, and all three are needed:

      * A *static* moment from the centre-of-pressure offset above the
        centre of mass. A real booster's engines are heavy and at the base,
        so the centre of mass sits below the centre of pressure.

      * *Pitch damping*, which opposes angular velocity. This is not
        optional. A rotating slender body sees a spanwise velocity gradient:
        the nose and tail move through the air in opposite directions, and
        the resulting differential drag opposes the rotation. Omitting it
        leaves a stiff but *undamped* rotational oscillator, which
        accumulates angular rate without bound under gimbal excitation.
        The symptom is terminal angular rates many times larger than full
        actuator authority could produce -- 2035 deg/s observed against a
        284 deg/s ceiling, which is how this omission was found.

      * No moment about the roll axis: a body of revolution has no
        aerodynamic roll stiffness, and roll damping from skin friction is
        negligible at these speeds.

    Args:
        omega_body: body-frame angular velocity [rad/s]. Required for the
            damping term; omitting it silently disables damping, which is
            the bug this signature now makes visible.

    Returns:
        (force_body, torque_body), both shape (3,) in N and N m.
    """
    if not cfg.enabled:
        return np.zeros(3), np.zeros(3)

    speed = float(np.linalg.norm(velocity_world))
    if speed < 1e-6:
        return np.zeros(3), np.zeros(3)

    # Airspeed in the body frame. R maps body -> world, so R^T maps the other
    # way; a wind term would be subtracted from velocity_world before this.
    rot = quat_to_matrix(quat)
    v_body = rot.T @ velocity_world

    q_dyn = 0.5 * cfg.air_density * speed * speed

    # Axial component acts on the base cross-section; transverse on the side
    # projection, which for a 41 m x 3.7 m booster is ~14x larger.
    v_axial = v_body[2]
    v_trans = v_body[:2]
    trans_mag = float(np.linalg.norm(v_trans))

    # Drag opposes motion, hence the negative signs. Each component is scaled
    # by its share of the total speed so the force is continuous as the
    # vehicle rotates between end-on and broadside flow.
    f_axial = -np.sign(v_axial) * (
        cfg.cd_axial * cfg.area_axial * q_dyn * (v_axial / speed) ** 2
    )
    if trans_mag > 1e-9:
        f_trans = -(v_trans / trans_mag) * (
            cfg.cd_transverse * cfg.area_transverse * q_dyn * (trans_mag / speed) ** 2
        )
    else:
        f_trans = np.zeros(2)

    force_body = np.array([f_trans[0], f_trans[1], f_axial])

    # ---- Static moment from the centre-of-pressure offset ----
    cp_arm = cfg.cp_offset_fraction * rocket.length
    torque_body = np.array(
        [-cp_arm * force_body[1], cp_arm * force_body[0], 0.0]
    )

    # ---- Pitch damping ----
    # Integrating the differential drag of a rotating slender body along its
    # length gives a moment proportional to omega, with a lever that scales
    # as length^3. The standard form is
    #
    #     M = -(1/2) rho V Cd_t d (L^3 / 12) omega
    #
    # for a uniform body of length L and diameter d rotating about its
    # centre. The L^3 factor is why this term dominates for a slender
    # vehicle and why neglecting it is not a small error.
    if omega_body is not None:
        lever = rocket.length**3 / 12.0
        damp = (
            0.5
            * cfg.air_density
            * speed
            * cfg.cd_transverse
            * (2.0 * rocket.radius)
            * lever
            * cfg.pitch_damping_scale
        )
        torque_body[0] -= damp * omega_body[0]
        torque_body[1] -= damp * omega_body[1]

    return force_body, torque_body


# --------------------------------------------------------------------------
# Action decoding
# --------------------------------------------------------------------------


class DecodedAction:
    """A normalised action resolved into physical commands.

    Holds the intermediate quantities as well as the final wrench, because
    several of them (throttle fraction, gimbal magnitude) are needed by the
    reward's rate costs and by logging.
    """

    __slots__ = (
        "throttle_frac",
        "gimbal_cmd",
        "gimbal_actual",
        "roll_torque",
        "thrust_body",
        "torque_body",
        "arm_action",
    )

    def __init__(
        self,
        throttle_frac: float,
        gimbal_cmd: np.ndarray,
        gimbal_actual: np.ndarray,
        roll_torque: float,
        thrust_body: np.ndarray,
        torque_body: np.ndarray,
        arm_action: np.ndarray,
    ) -> None:
        self.throttle_frac = throttle_frac
        self.gimbal_cmd = gimbal_cmd
        self.gimbal_actual = gimbal_actual
        self.roll_torque = roll_torque
        self.thrust_body = thrust_body
        self.torque_body = torque_body
        self.arm_action = arm_action


def decode_action(
    action: np.ndarray,
    gimbal: GimbalState,
    cfg: RocketConfig,
    dt: float,
    arms_enabled: bool,
) -> DecodedAction:
    """Resolve a 6-D normalised action into physical commands.

    Action layout:
        0    throttle      -> [min_throttle, 1] * max_thrust
        1-2  gimbal        -> cone-clipped, rate-limited deflection
        3    roll torque   -> +/- max_roll_torque
        4    arm yaw rate  -> rate target
        5    arm extension -> rate target

    Note there are only two arm channels in the action but `arm_action`
    returns three: the grip is scheduled automatically from the approach
    geometry rather than commanded, because a policy with an explicit grip
    channel can trivially satisfy the require_grip_closed clause by holding
    it closed for the whole episode, which makes the clause meaningless.
    """
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

    # Hover-centred: action 0 holds altitude. See
    # RocketConfig.throttle_from_action for why centring is load-bearing.
    throttle_frac = cfg.throttle_from_action(a[0])
    gimbal_cmd = a[1:3].copy()
    gimbal_actual = gimbal.update(gimbal_cmd, cfg, dt).copy()
    roll_torque = float(a[3]) * cfg.max_roll_torque

    thrust_body = thrust_body_vector(throttle_frac, gimbal_actual, cfg)
    torque_body = thrust_torque(thrust_body, roll_torque, cfg)

    arm_action = a[4:6].copy() if arms_enabled else np.zeros(2)

    return DecodedAction(
        throttle_frac=throttle_frac,
        gimbal_cmd=gimbal_cmd,
        gimbal_actual=gimbal_actual,
        roll_torque=roll_torque,
        thrust_body=thrust_body,
        torque_body=torque_body,
        arm_action=arm_action,
    )


def world_wrench(
    decoded: DecodedAction,
    quat: np.ndarray,
    velocity_world: np.ndarray,
    aero: AeroConfig,
    rocket: RocketConfig,
    omega_body: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Total force and torque to hand to MuJoCo.

    MuJoCo's `xfrc_applied` expects force AND torque in the *world* frame.
    This function returns the torque in the body frame, so the caller must
    rotate it (R @ torque_body) before writing it to `xfrc_applied`; env.py
    does. (Corrected 2026-11-30: this note previously said torque was
    body-frame, and env.py wrote it unrotated.) Getting this backwards produces a
    vehicle that steers correctly at zero attitude and incorrectly everywhere
    else -- a bug that looks like a control-tuning problem.

    Returns:
        (force_world, torque_body), both shape (3,).
    """
    rot = quat_to_matrix(quat)
    f_aero_body, tau_aero_body = aero_wrench(
        velocity_world, quat, aero, rocket, omega_body
    )

    force_world = rot @ (decoded.thrust_body + f_aero_body)
    torque_body = decoded.torque_body + tau_aero_body

    return force_world, torque_body
