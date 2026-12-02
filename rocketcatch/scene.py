"""MuJoCo scene construction for the rocket-catch task.

The MJCF model is generated from `TaskConfig` rather than stored as a static
XML file, so that vehicle geometry, inertia, and catcher travel limits cannot
drift out of step with the configuration the reward and termination logic
read. One source of truth.

---- What MuJoCo is and is not doing here ----

MuJoCo integrates the booster's full 6-DoF rigid-body motion: gravity, the
gimbaled thrust applied at the engine mount, aerodynamic forces, and the
resulting coupled translational and rotational dynamics. It also enforces the
catcher's joint travel limits. That is the part of the problem where a
hand-rolled integrator would be a liability.

Contact between the arms and the booster is *disabled* by default. The catch
is adjudicated geometrically on MuJoCo's own state, with softness enforced as
a terminal constraint (see `config.CatchConditions`). The justification is
scope: once the arms touch the vehicle, what happens next is a load-path and
energy-absorption question -- a structures problem -- not a guidance one.
Tuning a contact solver to catch a 30-tonne cylinder without instability or
tunnelling is a multi-day exercise that would not change the control problem.

`SimConfig.enable_contact` turns contact on for small validation sets or demo
video, where solver instability costs nothing.

---- Why the arms are joints at all ----

Since the catch is kinematic, the arms could be pure bookkeeping in NumPy.
They are modelled as real MuJoCo joints anyway for three reasons: the travel
limits are then enforced by the simulator rather than by code that has to
remember to clamp; the arm geometry is available to the renderer, so
trajectory video shows the real mechanism; and enabling contact later is a
flag rather than a rewrite.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .config import GRAVITY, TaskConfig

# --------------------------------------------------------------------------
# Body and joint names
# --------------------------------------------------------------------------
#
# Collected as constants because MuJoCo addresses everything by name, and a
# typo in a name string fails at lookup time with an unhelpful error rather
# than at construction.

BOOSTER_BODY = "booster"
BOOSTER_JOINT = "booster_free"
ENGINE_SITE = "engine"
NOSE_SITE = "nose"

TOWER_BODY = "tower"
ARM_YAW_BODY = "arm_yaw"
ARM_YAW_JOINT = "arm_yaw_joint"
ARM_EXT_BODY = "arm_ext"
ARM_EXT_JOINT = "arm_ext_joint"
GRIP_LEFT_BODY = "grip_left"
GRIP_RIGHT_BODY = "grip_right"
GRIP_LEFT_JOINT = "grip_left_joint"
GRIP_RIGHT_JOINT = "grip_right_joint"
CATCH_SITE = "catch_point"


def build_mjcf(cfg: TaskConfig) -> str:
    """Generate the MJCF XML string for a task configuration.

    Every dimension and limit is taken from `cfg`, so the simulated vehicle
    is by construction the one the reward function assumes.
    """
    r, c, s, a = cfg.rocket, cfg.catcher, cfg.sim, cfg.aero
    ixx, iyy, izz = r.inertia
    half_len = 0.5 * r.length
    tower_x, tower_y = c.tower_offset

    # Arm geometry: the grip jaws sit at the far end of the extending beam.
    # Beam length spans the travel range so the mechanism looks right at both
    # extremes rather than only at mid-travel.
    beam_len = 0.5 * (c.r_max - c.r_min) + 1.0
    jaw_half = 0.5 * c.grip_open

    # Contact is controlled by a single pair of contype/conaffinity masks.
    # Zero on both means the geom participates in no contact pair at all,
    # which is cheaper and more explicit than relying on an exclude list.
    if s.enable_contact:
        booster_con = 'contype="1" conaffinity="1"'
        arm_con = 'contype="1" conaffinity="1"'
    else:
        booster_con = 'contype="0" conaffinity="0"'
        arm_con = 'contype="0" conaffinity="0"'

    return f"""<mujoco model="rocketcatch">
  <!-- Generated from TaskConfig '{cfg.name}'. Do not edit by hand:
       regenerate via rocketcatch.scene.build_mjcf(). -->

  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>
  <!-- inertiafromgeom="auto": an explicit <inertial> is honoured where given
       (the booster, so RocketConfig.inertia is exactly what gets integrated)
       and inertia is derived from geometry otherwise (the arm bodies, whose
       precise inertia is irrelevant since they are driven kinematically).
       "false" would require an explicit <inertial> on every moving body and
       fails on the arms with a mjMINVAL mass error. -->

  <option timestep="{s.physics_dt}"
          gravity="0 0 -{GRAVITY}"
          integrator="{s.integrator}"
          wind="0 0 0"
          density="0"
          viscosity="0"/>
  <!-- density/viscosity are zero: MuJoCo's built-in fluid model is an
       inflation-based approximation that does not capture the strong
       axial/transverse drag asymmetry of a slender booster. Aerodynamics
       are applied as explicit body forces instead (see forces.aero_wrench), so the
       model stays simple to state and check. -->

  <size njmax="200" nconmax="100"/>

  <default>
    <geom friction="0.8 0.1 0.1" solref="0.02 1" solimp="0.9 0.95 0.001"/>
    <joint damping="0"/>
  </default>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.22 0.24 0.27"
             rgb2="0.28 0.30 0.33" width="300" height="300"/>
    <material name="grid_mat" texture="grid" texrepeat="12 12" reflectance="0.05"/>
    <material name="booster_mat" rgba="0.85 0.86 0.88 1"/>
    <material name="tower_mat" rgba="0.30 0.32 0.36 1"/>
    <material name="arm_mat" rgba="0.75 0.55 0.15 1"/>
  </asset>

  <worldbody>
    <light pos="0 0 400" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="200 -200 300" dir="-0.5 0.5 -0.8" diffuse="0.4 0.4 0.4"/>

    <geom name="ground" type="plane" size="{s.world_radius} {s.world_radius} 1"
          material="grid_mat" contype="1" conaffinity="1"/>

    <!-- ================= Booster ================= -->
    <!-- Inertia is set explicitly rather than inferred from the geom, so the
         values in RocketConfig.inertia are exactly what gets integrated. -->
    <body name="{BOOSTER_BODY}" pos="0 0 200">
      <freejoint name="{BOOSTER_JOINT}"/>
      <inertial pos="0 0 0" mass="{r.mass}" diaginertia="{ixx} {iyy} {izz}"/>
      <geom name="booster_hull" type="cylinder"
            size="{r.radius} {half_len}"
            material="booster_mat" mass="0" {booster_con}/>
      <!-- Engine mount: thrust is applied here, {half_len:.1f} m below the
           centre of mass, which is the moment arm that turns gimbal
           deflection into pitch/yaw torque. -->
      <site name="{ENGINE_SITE}" pos="0 0 -{half_len}" size="0.3"
            rgba="1 0.4 0.1 1"/>
      <site name="{NOSE_SITE}" pos="0 0 {half_len}" size="0.2"
            rgba="0.3 0.6 1 1"/>
    </body>

    <!-- ================= Catcher tower ================= -->
    <body name="{TOWER_BODY}" pos="{tower_x} {tower_y} 0">
      <geom name="tower_mast" type="cylinder" size="3 {0.5 * c.catch_altitude}"
            pos="0 0 {0.5 * c.catch_altitude}" material="tower_mat"
            mass="1e6" contype="1" conaffinity="1"/>

      <!-- Arm assembly: yaw about z, then radial extension, then the jaws.
           The nested-body order makes the kinematic chain explicit, and
           matches the (yaw, radius, grip) state in geometry.ArmState. -->
      <body name="{ARM_YAW_BODY}" pos="0 0 {c.catch_altitude}">
        <joint name="{ARM_YAW_JOINT}" type="hinge" axis="0 0 1"
               limited="false" damping="0"/>
        <geom name="arm_hub" type="cylinder" size="2.5 1.5"
              material="tower_mat" mass="5000" contype="0" conaffinity="0"/>

        <body name="{ARM_EXT_BODY}" pos="0 0 0">
          <!-- Travel limits are enforced by the simulator here, so a bug in
               the action-mapping code cannot drive the arms past their
               stops. geometry.step_arms clamps independently; the two must
               agree, which tests check. -->
          <joint name="{ARM_EXT_JOINT}" type="slide" axis="1 0 0"
                 limited="true" range="{c.r_min} {c.r_max}" damping="0"/>
          <!-- The beam extends *inward* (negative x) from this frame back
               toward the hub, because the frame itself sits at the grip.
               Visual only; its exact span does not affect the dynamics. -->
          <geom name="arm_beam" type="box"
                size="{beam_len} 0.6 0.6" pos="-{beam_len} 0 0"
                material="arm_mat" mass="3000" contype="0" conaffinity="0"/>

          <!-- Jaws, straddling the frame origin. Each slides inward, so the
               grip gap is their separation. Two bodies rather than one so
               that enabling contact gives two independent bearing surfaces. -->
          <body name="{GRIP_LEFT_BODY}" pos="0 {jaw_half} 0">
            <joint name="{GRIP_LEFT_JOINT}" type="slide" axis="0 -1 0"
                   limited="true" range="0 {0.5 * (c.grip_open - c.grip_closed)}"
                   damping="0"/>
            <geom name="jaw_left" type="box" size="2.5 0.4 1.2"
                  material="arm_mat" mass="800" {arm_con}/>
          </body>
          <body name="{GRIP_RIGHT_BODY}" pos="0 -{jaw_half} 0">
            <joint name="{GRIP_RIGHT_JOINT}" type="slide" axis="0 1 0"
                   limited="true" range="0 {0.5 * (c.grip_open - c.grip_closed)}"
                   damping="0"/>
            <geom name="jaw_right" type="box" size="2.5 0.4 1.2"
                  material="arm_mat" mass="800" {arm_con}/>
          </body>

          <!-- The catch point: centre of the grip. Positioned at the
               extension body's own origin, NOT at the beam tip: the slide
               joint already translates this frame by `radius`, so adding a
               beam-length offset would double-count the extension and place
               the target at 2r. Verified against geometry.arm_catch_point. -->
          <site name="{CATCH_SITE}" pos="0 0 0" size="0.5"
                rgba="0.2 1 0.3 0.6"/>
        </body>
      </body>
    </body>
  </worldbody>

  <!-- No <actuator> block. Thrust, gimbal torque, and aerodynamic forces are
       applied through xfrc_applied so the mapping from normalised action to
       body wrench lives in Python where it can be unit-tested, rather than
       in MJCF gear strings. Arm joints are driven kinematically by setting
       qpos/qvel, since their dynamics are rate-limited kinematics, not a
       force-balance problem. -->
</mujoco>
"""


# --------------------------------------------------------------------------
# Model handle
# --------------------------------------------------------------------------


class RocketCatchScene:
    """MuJoCo model and data, with named index lookups resolved once.

    MuJoCo addresses everything by integer id, and resolving names on every
    step is both slow and a source of silent error if a name changes. All
    lookups happen here at construction.
    """

    def __init__(self, cfg: TaskConfig):
        self.cfg = cfg
        self.xml = build_mjcf(cfg)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)

        m = self.model
        self.booster_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, BOOSTER_BODY)
        self.tower_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TOWER_BODY)
        self.engine_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, ENGINE_SITE)
        self.catch_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, CATCH_SITE)

        self.yaw_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, ARM_YAW_JOINT)
        self.ext_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, ARM_EXT_JOINT)
        self.grip_l_jid = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, GRIP_LEFT_JOINT
        )
        self.grip_r_jid = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, GRIP_RIGHT_JOINT
        )

        # qpos/qvel addresses. The free joint occupies 7 qpos (3 position +
        # 4 quaternion) and 6 qvel (3 linear + 3 angular); the arm joints are
        # scalar. Addresses are read from the model rather than assumed, so
        # inserting a joint cannot silently shift the indices.
        self.booster_qpos = m.jnt_qposadr[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, BOOSTER_JOINT)
        ]
        self.booster_qvel = m.jnt_dofadr[
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, BOOSTER_JOINT)
        ]
        self.yaw_qpos = m.jnt_qposadr[self.yaw_jid]
        self.yaw_qvel = m.jnt_dofadr[self.yaw_jid]
        self.ext_qpos = m.jnt_qposadr[self.ext_jid]
        self.ext_qvel = m.jnt_dofadr[self.ext_jid]
        self.grip_l_qpos = m.jnt_qposadr[self.grip_l_jid]
        self.grip_r_qpos = m.jnt_qposadr[self.grip_r_jid]

    # ---- Booster state accessors ----

    @property
    def position(self) -> np.ndarray:
        i = self.booster_qpos
        return self.data.qpos[i : i + 3]

    @property
    def quaternion(self) -> np.ndarray:
        """Attitude, scalar-first (w, x, y, z) as MuJoCo stores it."""
        i = self.booster_qpos
        return self.data.qpos[i + 3 : i + 7]

    @property
    def velocity(self) -> np.ndarray:
        """World-frame linear velocity."""
        i = self.booster_qvel
        return self.data.qvel[i : i + 3]

    @property
    def angular_velocity(self) -> np.ndarray:
        """Body-frame angular velocity, which is what MuJoCo stores for a
        free joint and what an onboard rate gyro would measure."""
        i = self.booster_qvel
        return self.data.qvel[i + 3 : i + 6]

    def set_booster(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        vel: np.ndarray,
        omega: np.ndarray,
    ) -> None:
        """Write the booster state, used on reset."""
        i, j = self.booster_qpos, self.booster_qvel
        self.data.qpos[i : i + 3] = pos
        self.data.qpos[i + 3 : i + 7] = quat / np.linalg.norm(quat)
        self.data.qvel[j : j + 3] = vel
        self.data.qvel[j + 3 : j + 6] = omega

    # ---- Arm state accessors ----

    @property
    def arm_yaw(self) -> float:
        return float(self.data.qpos[self.yaw_qpos])

    @property
    def arm_radius(self) -> float:
        return float(self.data.qpos[self.ext_qpos])

    @property
    def arm_grip(self) -> float:
        """Current jaw separation [m].

        Each jaw slides inward from the open position, so the gap is the open
        width less both jaw displacements.
        """
        c = self.cfg.catcher
        closed_l = float(self.data.qpos[self.grip_l_qpos])
        closed_r = float(self.data.qpos[self.grip_r_qpos])
        return c.grip_open - (closed_l + closed_r)

    def set_arms(self, yaw: float, radius: float, grip: float) -> None:
        """Write the arm configuration.

        The arms are driven kinematically: their motion is rate-limited
        kinematics (see geometry.step_arms), not a force balance, so there is
        nothing for a torque actuator to add. Setting qpos directly keeps the
        simulated mechanism in exact agreement with the ArmState that the
        reward and terminal condition read.
        """
        c = self.cfg.catcher
        self.data.qpos[self.yaw_qpos] = yaw
        self.data.qpos[self.ext_qpos] = np.clip(radius, c.r_min, c.r_max)
        half_close = 0.5 * (c.grip_open - np.clip(grip, c.grip_closed, c.grip_open))
        self.data.qpos[self.grip_l_qpos] = half_close
        self.data.qpos[self.grip_r_qpos] = half_close

    def set_arm_rates(self, yaw_rate: float, radius_rate: float) -> None:
        """Write arm velocities, so the renderer and any contact see motion."""
        self.data.qvel[self.yaw_qvel] = yaw_rate
        self.data.qvel[self.ext_qvel] = radius_rate

    # ---- Derived ----

    @property
    def catch_point(self) -> np.ndarray:
        """World position of the grip centre, read from the simulator.

        Taken from the site rather than recomputed from (yaw, radius) so the
        rendered mechanism and the terminal condition cannot disagree. Tests
        check this against geometry.arm_catch_point.
        """
        return self.data.site_xpos[self.catch_sid].copy()

    @property
    def engine_point(self) -> np.ndarray:
        """World position of the engine mount."""
        return self.data.site_xpos[self.engine_sid].copy()

    def forward(self) -> None:
        """Recompute derived quantities without advancing time.

        Needed after writing qpos directly: site positions and body frames
        are stale until mj_forward runs, so reading `catch_point`
        immediately after `set_arms` without this returns the previous
        configuration.
        """
        mujoco.mj_forward(self.model, self.data)

    def reset(self) -> None:
        """Clear all state to the model defaults."""
        mujoco.mj_resetData(self.model, self.data)
