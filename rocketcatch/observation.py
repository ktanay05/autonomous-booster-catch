"""Observation assembly.

The observation is built from *named slices* so that the decoupled two-policy
ablation is a configuration flag rather
than a rewrite: a rocket-only policy reads the `rocket` and `relative`
slices, a catcher-only policy reads `catcher` and `relative`.

Three design decisions, each guarding against a specific failure:

  1. **No Euler angles.** Attitude enters as the body-frame gravity direction
     (what an accelerometer measures) plus body rates. Euler angles have a
     wrap discontinuity and gimbal lock; a network fed them spends capacity
     learning that -179 deg and +179 deg are adjacent.

  2. **Angles as (sin, cos) pairs.** Same reason, for the arm azimuth.

  3. **Relative azimuth, not two absolute azimuths.** The problem is
     invariant to rotation about the tower axis, so absolute azimuth is a
     nuisance dimension. Removing it shrinks what the policy must learn at
     no cost in information.

---- On normalisation ----

Observations are scaled to roughly unit magnitude by dividing by physical
reference values. This is not cosmetic: altitudes are O(100), velocities
O(10), and angular rates O(0.1), so an unnormalised observation would have
components differing by three orders of magnitude, and the first layer's
weights would need a matching spread before learning could begin.

Scaling by fixed physical constants is preferred over a running normaliser
for the terms that have a natural scale, because it is deterministic and
reproducible across runs. SB3's VecNormalize is still applied on top to
handle the residual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import TaskConfig
from .geometry import (
    ArmState,
    RelativeGeometry,
    arm_catch_point,
    arm_catch_velocity,
    gravity_in_body,
    quat_to_matrix,
    relative_geometry,
)

# --------------------------------------------------------------------------
# Reference scales
# --------------------------------------------------------------------------
#
# Chosen as round numbers near the top of each quantity's expected range, so
# a typical observation component lands in [-1, 1] without clipping.

SCALE_POSITION = 100.0  # m
SCALE_VELOCITY = 50.0  # m/s
SCALE_ANGULAR_RATE = 1.0  # rad/s
SCALE_ARM_RATE = 0.5  # rad/s
SCALE_ARM_EXT_RATE = 2.0  # m/s
SCALE_TIME = 30.0  # s


@dataclass(frozen=True)
class ObsSlices:
    """Index ranges of each named block within the flat observation vector.

    Exposed so that an ablation can select a subset, and so that diagnostic
    tooling can label observation components without hard-coding offsets.
    """

    rocket: slice
    catcher: slice
    relative: slice
    total: int
    heading: slice | None = None

    def names(self) -> list[str]:
        """Human-readable name for every observation component, in order.

        Used by logging and by tests that assert the layout has not shifted.
        """
        names = ROCKET_NAMES + CATCHER_NAMES + RELATIVE_NAMES
        if self.heading is not None:
            names = names + HEADING_NAMES
        return names


ROCKET_NAMES = [
    # No absolute altitude: it duplicates rel_height_error in the relative
    # block, and a duplicated input wastes a dimension and gives the first
    # layer two paths to the same signal.
    "vel_x", "vel_y", "vel_z",
    "grav_body_x", "grav_body_y", "grav_body_z",   # attitude, no Euler angles
    "omega_x", "omega_y", "omega_z",
    "gimbal_x", "gimbal_y",   # actual deflection, so the policy sees actuator lag
    "fuel_fraction",
    "time_fraction",
]

CATCHER_NAMES = [
    "arm_sin_yaw", "arm_cos_yaw",
    "arm_yaw_rate",
    "arm_radius_norm",      # position within travel, in [0, 1]
    "arm_radius_rate",
    "arm_grip_norm",        # 0 closed, 1 open
]

RELATIVE_NAMES = [
    "rel_radial_error",
    "rel_sin_azimuth", "rel_cos_azimuth",
    "rel_height_error",
    "rel_radial_vel",
    "rel_tangential_vel",
    "rel_vertical_vel",
    "rel_lateral_speed",
    "rel_distance",
    "envelope_excess",      # how far above the feasible descent speed limit
    "slew_time_ratio",      # arm slew time vs. time remaining to the plane
]

# Heading block (added 2026-11-30). Everything above is either body-frame
# attitude (gravity direction, rates) or world/cylindrical-frame motion, and
# nothing links the two about the vertical axis. The vehicle's heading -- its
# rotation about its own long axis, randomised at every reset -- was
# therefore unobservable: rolled 0 deg and 90 deg gave identical
# observations, while the same gimbal command pushed the vehicle in
# different world directions. The policy could hold attitude and throttle
# but could not steer sideways on purpose. Expressing the target offset and
# relative velocity in the BODY frame (the frame the gimbal acts in) closes
# that gap and keeps the observation rotation-invariant. A real flight
# computer has exactly this from its inertial navigation.
HEADING_NAMES = [
    "target_body_x", "target_body_y", "target_body_z",  # vehicle -> grip, body frame
    "relvel_body_x", "relvel_body_y", "relvel_body_z",  # velocity rel. to grip, body frame
]


def observation_layout(heading_obs: bool = False) -> ObsSlices:
    """Fixed observation layout.

    Computed from the name lists so the slices cannot drift out of step with
    the vector actually assembled.
    """
    n_r, n_c, n_rel = len(ROCKET_NAMES), len(CATCHER_NAMES), len(RELATIVE_NAMES)
    base = n_r + n_c + n_rel
    n_h = len(HEADING_NAMES) if heading_obs else 0
    return ObsSlices(
        rocket=slice(0, n_r),
        catcher=slice(n_r, n_r + n_c),
        relative=slice(n_r + n_c, base),
        total=base + n_h,
        heading=slice(base, base + n_h) if heading_obs else None,
    )


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def build_observation(
    pos: np.ndarray,
    vel: np.ndarray,
    quat: np.ndarray,
    omega: np.ndarray,
    gimbal: np.ndarray,
    arms: ArmState,
    fuel_remaining: float,
    time_elapsed: float,
    cfg: TaskConfig,
    envelope_decel: float,
    envelope_v_max: float,
    envelope_v_touchdown: float,
    heading_obs: bool = False,
) -> np.ndarray:
    """Assemble the flat observation vector.

    Args:
        pos, vel: world-frame position [m] and velocity [m/s].
        quat: attitude, scalar-first.
        omega: body-frame angular velocity [rad/s].
        gimbal: actual gimbal deflection [rad], shape (2,).
        arms: catcher arm state.
        fuel_remaining: propellant left [kg].
        time_elapsed: seconds since episode start.
        cfg: task configuration.
        envelope_*: descent-envelope parameters, passed in rather than
            imported so the observation does not depend on the reward module.

    Returns:
        shape (total,) float32 observation.
    """
    cat, rocket, sim = cfg.catcher, cfg.rocket, cfg.sim
    rel = relative_geometry(pos, vel, arms, cat)

    grav_body = gravity_in_body(quat)

    # ---- Rocket block ----
    rocket_obs = np.array(
        [
            vel[0] / SCALE_VELOCITY,
            vel[1] / SCALE_VELOCITY,
            vel[2] / SCALE_VELOCITY,
            grav_body[0],
            grav_body[1],
            grav_body[2],
            omega[0] / SCALE_ANGULAR_RATE,
            omega[1] / SCALE_ANGULAR_RATE,
            omega[2] / SCALE_ANGULAR_RATE,
            gimbal[0] / rocket.gimbal_max,
            gimbal[1] / rocket.gimbal_max,
            fuel_remaining / rocket.propellant_budget,
            time_elapsed / SCALE_TIME,
        ]
    )

    # ---- Catcher block ----
    # Azimuth as (sin, cos) so there is no discontinuity at the +/-pi seam.
    arm_span = max(cat.r_max - cat.r_min, 1e-9)
    grip_span = max(cat.grip_open - cat.grip_closed, 1e-9)
    catcher_obs = np.array(
        [
            math.sin(arms.yaw),
            math.cos(arms.yaw),
            arms.yaw_rate / SCALE_ARM_RATE,
            (arms.radius - cat.r_min) / arm_span,
            arms.radius_rate / SCALE_ARM_EXT_RATE,
            (arms.grip - cat.grip_closed) / grip_span,
        ]
    )

    # ---- Relative block ----
    # The descent envelope and the slew-time ratio are included as explicit
    # features rather than left for the network to infer. Both are cheap
    # closed-form functions of the state that encode the task's two hard
    # constraints -- "can I still stop?" and "can the arms get there in
    # time?" -- and handing them over directly removes the need to learn
    # a square root and a division from reward signal alone.
    h = max(0.0, rel.height_error)
    # Must match rewards.potential() exactly: the exact arrest profile
    # terminating at v_td, so the feature the policy reads and the signal it
    # is trained on describe the same envelope.
    v_limit = min(
        envelope_v_max,
        math.sqrt(envelope_v_touchdown**2 + 2.0 * envelope_decel * h),
    )
    envelope_excess = ((-rel.vertical_velocity) - v_limit) / SCALE_VELOCITY

    # Time for the arms to null the azimuth error, against time until the
    # vehicle reaches the catch plane at its current descent rate. A ratio
    # above 1 means the arms cannot make it and the rocket must fly around.
    descent_rate = max(-rel.vertical_velocity, 0.1)
    time_to_plane = max(h / descent_rate, 1e-3)
    slew_time = abs(rel.azimuth_error) / max(cat.yaw_rate_max, 1e-9)
    slew_ratio = np.clip(slew_time / time_to_plane, 0.0, 10.0) / 10.0

    relative_obs = np.array(
        [
            rel.radial_error / SCALE_POSITION,
            math.sin(rel.azimuth_error),
            math.cos(rel.azimuth_error),
            rel.height_error / SCALE_POSITION,
            rel.radial_velocity / SCALE_VELOCITY,
            rel.tangential_velocity / SCALE_VELOCITY,
            rel.vertical_velocity / SCALE_VELOCITY,
            rel.lateral_relative_speed / SCALE_VELOCITY,
            rel.distance_to_grip / SCALE_POSITION,
            envelope_excess,
            slew_ratio,
        ]
    )

    blocks = [rocket_obs, catcher_obs, relative_obs]
    if heading_obs:
        # R maps body -> world, so R^T maps world vectors into the body frame.
        r_t = quat_to_matrix(quat).T
        to_target = arm_catch_point(arms, cat) - np.asarray(pos, dtype=float)
        rel_vel = np.asarray(vel, dtype=float) - arm_catch_velocity(arms, cat)
        blocks.append(np.concatenate([
            (r_t @ to_target) / SCALE_POSITION,
            (r_t @ rel_vel) / SCALE_VELOCITY,
        ]))
    obs = np.concatenate(blocks)

    # Guard against NaN reaching the policy. A NaN observation silently
    # poisons the network weights on the next gradient step and the run dies
    # with no indication of where it started, so it is worth trapping here
    # even though the geometry code is written to stay finite.
    if not np.all(np.isfinite(obs)):
        bad = [
            name
            for name, val in zip(observation_layout(heading_obs).names(), obs)
            if not np.isfinite(val)
        ]
        raise FloatingPointError(f"non-finite observation components: {bad}")

    return obs.astype(np.float32)
