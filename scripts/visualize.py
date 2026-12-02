"""Presentation-quality visuals of the rocket-catch task.

Three subcommands, all read-only with respect to the environment and the
saved policies (nothing under rocketcatch/ or runs/ is modified):

    video    Render one rollout as MP4 (+ GIF): chase camera, picture-in-picture
             wide shot, flame, trail, catch-zone ring, and a telemetry HUD.
    compare  Side-by-side video: scripted controller vs trained policy from
             the same start state.
    figures  Report figures (PDF + PNG): 3D trajectories, top-down approach,
             time series of one catch, terminal-state scatter vs tolerances.

Examples (run from the repository root; MUJOCO_GL=egl for headless Linux):
    MUJOCO_GL=egl python scripts/visualize.py video \
        --model checkpoints/stage3_residual/model.zip --stage stage3_full_catch
    python scripts/visualize.py figures \
        --model checkpoints/stage3_residual/model.zip --stage stage3_full_catch
    MUJOCO_GL=egl python scripts/visualize.py compare \
        --model checkpoints/stage3_residual/model.zip --stage stage3_full_catch

Rendering uses a separate *visual* MuJoCo model compiled from the same MJCF
the env builds, with a sky, sun shadows, and decorative geoms added. It has
the same joints, so the recorded qpos of the physics model drives it frame
by frame. The physics model the policy was trained on is never touched.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rocketcatch.config import CURRICULUM  # noqa: E402
from rocketcatch.env import RocketCatchEnv  # noqa: E402
from rocketcatch.scene import build_mjcf  # noqa: E402

DEG = 180.0 / math.pi


# =========================================================================
# Rollouts
# =========================================================================


@dataclasses.dataclass
class Rollout:
    """Everything needed to replay and plot one episode."""

    stage: str
    seed: int
    label: str
    t: np.ndarray            # (T,) time [s]
    qpos: np.ndarray         # (T, nq) physics qpos, replayed by the renderer
    pos: np.ndarray          # (T, 3) booster CoM
    vel: np.ndarray          # (T, 3)
    tilt: np.ndarray         # (T,) [rad]
    throttle: np.ndarray     # (T,) fraction of max thrust
    fuel: np.ndarray         # (T,) fraction of budget remaining
    catch_point: np.ndarray  # (T, 3) grip centre
    engine: np.ndarray       # (T, 3) engine mount, for the exhaust trail
    success: bool
    terminal_kind: str
    catch: dict

    def save(self, path: Path) -> None:
        d = dataclasses.asdict(self)
        d["catch"] = json.dumps(d["catch"])
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: Path) -> "Rollout":
        z = np.load(path, allow_pickle=False)
        d = {k: z[k] for k in z.files}
        for k in ("stage", "label", "terminal_kind"):
            d[k] = str(d[k])
        d["seed"] = int(d["seed"])
        d["success"] = bool(d["success"])
        d["catch"] = json.loads(str(d["catch"]))
        return cls(**d)


def _run_args(model_path: Path) -> dict:
    for cand in (model_path.parent / "args.json", model_path.parent.parent / "args.json"):
        if cand.exists():
            return json.loads(cand.read_text())
    return {}


class PolicyActor:
    """Deterministic PPO policy with frozen observation normalisation."""

    def __init__(self, model_path: str, vecnormalize: str | None = None):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        mp = Path(model_path)
        run = _run_args(mp)
        self.heading_obs = bool(run.get("heading_obs", True))
        self.gamma = float(run.get("gamma", 0.995))
        vn = vecnormalize or (mp.parent / "vecnormalize.pkl")
        dummy = DummyVecEnv([lambda: RocketCatchEnv("stage1_hover",
                                                     warn_on_bad_weights=False,
                                                     heading_obs=self.heading_obs)])
        self.vn = VecNormalize.load(str(vn), dummy)
        self.vn.training = False
        self.model = PPO.load(str(mp), device="cpu")
        # Residual-RL / action-repeat runs (train.py --residual, --action-repeat):
        # executed action = clip(controller + residual * policy), with the
        # policy's correction held for `repeat` control steps. Mirrors the
        # wrappers in rocketcatch/controller.py.
        self.residual = float(run.get("residual") or 0.0)
        self.repeat = int(run.get("action_repeat") or 1)
        self.ctl = ControllerActor().fn if self.residual else None
        self.label = ("Residual PPO (controller + learned correction)" if self.residual
                      else "PPO policy")
        self.reset()

    def reset(self) -> None:
        self._k = 0
        self._held = None

    def __call__(self, env: RocketCatchEnv, obs: np.ndarray) -> np.ndarray:
        if self._held is None or self._k % self.repeat == 0:
            o = self.vn.normalize_obs(obs[None].astype(np.float32))
            a, _ = self.model.predict(o, deterministic=True)
            self._held = np.asarray(a[0], dtype=np.float32)
        self._k += 1
        if self.residual:
            base = self.ctl(env)
            return np.clip(base + self.residual * self._held, -1.0, 1.0).astype(np.float32)
        return self._held


class ControllerActor:
    """The cascaded-PD scripted controller (rocketcatch/controller.py)."""

    def __init__(self):
        from rocketcatch.controller import controller_action

        self.fn = controller_action
        self.heading_obs = True
        self.gamma = 0.995
        self.label = "Scripted PD controller"

    def __call__(self, env: RocketCatchEnv, obs: np.ndarray) -> np.ndarray:
        return self.fn(env)


def _tilt(quat: np.ndarray) -> float:
    w, x, y, z = quat
    zz = 1.0 - 2.0 * (x * x + y * y)  # world-z component of body z axis
    return math.acos(max(-1.0, min(1.0, zz)))


def rollout(actor, stage: str, seed: int) -> Rollout:
    env = RocketCatchEnv(stage, gamma=actor.gamma, warn_on_bad_weights=False,
                         heading_obs=actor.heading_obs)
    obs, _ = env.reset(seed=seed)
    if hasattr(actor, "reset"):
        actor.reset()
    rc = env.cfg.rocket
    dt = env.cfg.sim.control_dt
    budget = rc.propellant_budget
    rec = {k: [] for k in ("t", "qpos", "pos", "vel", "tilt", "throttle",
                           "fuel", "catch_point", "engine")}

    def snap(thr: float) -> None:
        s = env.scene
        rec["t"].append(env.step_count * dt)
        rec["qpos"].append(s.data.qpos.copy())
        rec["pos"].append(s.position.copy())
        rec["vel"].append(s.velocity.copy())
        rec["tilt"].append(_tilt(s.quaternion))
        rec["throttle"].append(thr)
        rec["fuel"].append(env.fuel_remaining / budget)
        rec["catch_point"].append(s.catch_point.copy())
        rec["engine"].append(s.engine_point.copy())

    snap(0.0)
    info: dict = {}
    while True:
        fuel0 = env.fuel_remaining
        action = actor(env, obs)
        obs, _, term, trunc, info = env.step(action)
        thr = (fuel0 - env.fuel_remaining) / (rc.mdot_max * dt)
        snap(float(np.clip(thr, 0.0, 1.0)))
        if term or trunc:
            break
    env.close()
    arr = {k: np.asarray(v) for k, v in rec.items()}
    return Rollout(stage=stage, seed=seed, label=actor.label, **arr,
                   success=bool(info.get("is_success", False)),
                   terminal_kind=str(info.get("terminal_kind", "")),
                   catch=info.get("catch", {}) or {})


def find_episode(actor, stage: str, want_success: bool, start_seed: int,
                 tries: int = 40) -> Rollout:
    for s in range(start_seed, start_seed + tries):
        r = rollout(actor, stage, s)
        print(f"  seed {s}: {'CAUGHT' if r.success else 'missed'} "
              f"({r.terminal_kind}, {r.t[-1]:.1f} s)")
        if r.success == want_success:
            return r
    raise RuntimeError("no episode with the requested outcome found")


# =========================================================================
# Visual model
# =========================================================================


def _replace_once(xml: str, old: str, new: str) -> str:
    assert xml.count(old) == 1, f"MJCF patch anchor not found exactly once: {old[:60]!r}"
    return xml.replace(old, new)


def build_visual_xml(cfg, width: int, height: int) -> str:
    """The env's MJCF with render-only additions. Adds no joints, so qpos
    from the physics model maps one-to-one."""
    import re

    xml = build_mjcf(cfg)
    r, c = cfg.rocket, cfg.catcher
    half = 0.5 * r.length
    rad = r.radius
    tx, ty = c.tower_offset
    za = c.catch_altitude

    xml = _replace_once(xml, '<mujoco model="rocketcatch">', f'''<mujoco model="rocketcatch">
  <visual>
    <global offwidth="{width}" offheight="{height}" fovy="38"/>
    <quality shadowsize="8192" offsamples="8"/>
    <map znear="0.002" zfar="40" haze="0.6" shadowclip="1.2" shadowscale="0.6"/>
    <headlight ambient="0.55 0.55 0.58" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/>
    <rgba haze="0.80 0.83 0.88 1"/>
  </visual>
  <statistic extent="250" center="0 0 120"/>''')

    # Sky, ground, and better materials.
    xml = _replace_once(xml, "<asset>", '''<asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.48 0.72"
             rgb2="0.93 0.86 0.78" width="512" height="3072"/>
    <texture name="pad_tex" type="2d" builtin="checker" rgb1="0.58 0.57 0.55"
             rgb2="0.62 0.61 0.59" width="512" height="512"/>
    <material name="pad_mat" texture="pad_tex" texrepeat="8 8" reflectance="0.0"/>
    <material name="hull_mat" rgba="0.93 0.93 0.94 1" specular="0.6" shininess="0.6"/>
    <material name="dark_mat" rgba="0.12 0.12 0.13 1" specular="0.3"/>
    <material name="steel_mat" rgba="0.42 0.44 0.48 1" specular="0.4" shininess="0.4"/>''')
    xml = _replace_once(
        xml,
        '<texture name="grid" type="2d" builtin="checker" rgb1="0.22 0.24 0.27"\n'
        '             rgb2="0.28 0.30 0.33" width="300" height="300"/>',
        '<texture name="grid" type="2d" builtin="checker" rgb1="0.60 0.58 0.53"\n'
        '             rgb2="0.57 0.55 0.50" width="512" height="512"/>')
    xml = re.sub(r'texrepeat="12 12" reflectance="0.05"', 'texrepeat="160 160" reflectance="0"', xml)
    xml = re.sub(r'(<geom name="ground" type="plane" size=")[^"]*"', r'\g<1>4000 4000 1"', xml, count=1)
    xml = _replace_once(xml, 'material="booster_mat" mass="0"', 'material="hull_mat" mass="0"')

    # Sun with shadows instead of the two flat lights.
    xml = re.sub(r'\s*<light pos="0 0 400"[^>]*/>\s*<light pos="200 -200 300"[^>]*/>', f'''
    <light name="sun" directional="true" castshadow="true" pos="0 0 600"
           dir="-0.45 0.35 -0.82" diffuse="0.4 0.39 0.36" specular="0.2 0.2 0.2"/>
    <light name="fill" directional="true" castshadow="false" pos="0 0 600"
           dir="0.5 -0.4 -0.5" diffuse="0.12 0.13 0.15"/>''', xml, count=1)
    assert 'name="sun"' in xml

    # Booster detailing: dark interstage band, engine skirt, four grid fins.
    fins = []
    for k in range(4):
        a = k * math.pi / 2
        fx, fy = (rad + 0.9) * math.cos(a), (rad + 0.9) * math.sin(a)
        fins.append(f'<geom type="box" size="0.8 0.06 0.8" pos="{fx:.3f} {fy:.3f} {half - 3.0:.3f}" '
                    f'euler="0 0 {a:.4f}" material="dark_mat" mass="0" contype="0" conaffinity="0"/>')
    booster_extra = "\n      ".join([
        f'<geom type="cylinder" size="{rad * 1.005:.3f} 1.6" pos="0 0 {half - 1.6:.3f}" '
        f'material="dark_mat" mass="0" contype="0" conaffinity="0"/>',
        f'<geom type="cylinder" size="{rad * 0.85:.3f} 0.9" pos="0 0 {-half - 0.7:.3f}" '
        f'material="dark_mat" mass="0" contype="0" conaffinity="0"/>',
        *fins,
    ])
    xml = re.sub(r'(<site name="nose"[^>]*/>)', r'\1\n      ' + booster_extra.replace("\\", "\\\\"),
                 xml, count=1)

    # Launch pad slab and tower legs (static, world-attached).
    pad = (f'<geom name="viz_pad" type="cylinder" size="38 0.25" pos="{tx} {ty} 0.25" '
           f'material="pad_mat" contype="0" conaffinity="0"/>')
    legs = []
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        lx, ly = tx + 4.2 * math.cos(a), ty + 4.2 * math.sin(a)
        legs.append(f'<geom type="box" size="0.35 0.35 {0.5 * za:.2f}" pos="{lx:.2f} {ly:.2f} {0.5 * za:.2f}" '
                    f'material="steel_mat" contype="0" conaffinity="0"/>')
    world_extra = "\n    ".join([pad, *legs])
    xml = _replace_once(xml, "<!-- ================= Catcher tower ================= -->",
                        world_extra + "\n    <!-- ================= Catcher tower ================= -->")
    return xml


class Renderer:
    """Offscreen renderer of the visual model, with per-frame overlays."""

    def __init__(self, cfg, width: int, height: int):
        import mujoco

        self.mj = mujoco
        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_string(build_visual_xml(cfg, width, height))
        self.data = mujoco.MjData(self.model)
        self.r = mujoco.Renderer(self.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0  # hide engine/nose/catch-point marker spheres

    def set_state(self, qpos: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        self.mj.mj_kinematics(self.model, self.data)

    def look(self, lookat, distance, azimuth, elevation) -> None:
        self.cam.lookat[:] = lookat
        self.cam.distance = distance
        self.cam.azimuth = azimuth
        self.cam.elevation = elevation

    # ---- overlays ----
    def _add(self, gtype, size, pos, mat, rgba, emission=0.0):
        scn = self.r.scene
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        self.mj.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                             np.asarray(mat, float).reshape(9), np.asarray(rgba, np.float32))
        g.emission = emission
        scn.ngeom += 1
        return g

    def _line(self, a, b, rgba, width=2.0):
        scn = self.r.scene
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        self.mj.mjv_initGeom(g, self.mj.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                             np.eye(3).reshape(9), np.asarray(rgba, np.float32))
        self.mj.mjv_connector(g, self.mj.mjtGeom.mjGEOM_LINE, width,
                              np.asarray(a, float), np.asarray(b, float))
        scn.ngeom += 1

    def _ring(self, radius, z, rgba, n=96, width=2.0):
        tx, ty = self.cfg.catcher.tower_offset
        th = np.linspace(0, 2 * np.pi, n + 1)
        pts = np.stack([tx + radius * np.cos(th), ty + radius * np.sin(th), np.full_like(th, z)], 1)
        for i in range(n):
            if i % 2 == 0:  # dashed
                self._line(pts[i], pts[i + 1], rgba, width)

    def render(self, throttle: float, trail: np.ndarray | None, flicker: float = 0.0,
               show_zone: bool = True, guides: bool = False) -> np.ndarray:
        mj = self.mj
        self.r.update_scene(self.data, camera=self.cam, scene_option=self.opt)
        c = self.cfg.catcher
        if guides:
            # Grip centre (target) and the booster's vertical drop line onto
            # the catch plane, so alignment is readable at a glance.
            sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "catch_point")
            cp = self.data.site_xpos[sid]
            self._add(mj.mjtGeom.mjGEOM_SPHERE, (0.7, 0.7, 0.7), cp, np.eye(3),
                      (0.2, 1.0, 0.45, 0.9), 0.6)
            bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "booster")
            bp = self.data.xpos[bid]
            foot = np.array([bp[0], bp[1], c.catch_altitude])
            if bp[2] > c.catch_altitude + 0.5:
                zs = np.linspace(c.catch_altitude, bp[2], 40)
                for k in range(0, len(zs) - 1, 2):
                    self._line([bp[0], bp[1], zs[k]], [bp[0], bp[1], zs[k + 1]],
                               (1.0, 0.85, 0.3, 0.8), 1.5)
            self._add(mj.mjtGeom.mjGEOM_CYLINDER, (1.0, 1.0, 0.05), foot, np.eye(3),
                      (1.0, 0.85, 0.3, 0.85), 0.5)
        if show_zone:
            self._ring(c.r_min, c.catch_altitude + 0.05, (0.2, 0.95, 0.45, 0.9))
            self._ring(c.r_max, c.catch_altitude + 0.05, (0.2, 0.95, 0.45, 0.9))
        if trail is not None and len(trail) > 1:
            n = len(trail)
            for i in range(1, n):
                a = 0.15 + 0.6 * i / n
                self._line(trail[i - 1], trail[i], (1.0, 1.0, 1.0, a), 2.5)
        if throttle > 0.02:
            bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "booster")
            R = self.data.xmat[bid].reshape(3, 3)
            down = -R[:, 2]
            half = 0.5 * self.cfg.rocket.length
            base = self.data.xpos[bid] + down * (half + 1.4)
            L = (6.0 + 22.0 * throttle) * (1.0 + 0.06 * flicker)
            rad = self.cfg.rocket.radius
            # Align ellipsoid z with the thrust plume direction: body frame works.
            for frac, rr, rgba, em in ((1.0, 0.95, (1.0, 0.45, 0.08, 0.55), 0.9),
                                       (0.6, 0.6, (1.0, 0.85, 0.45, 0.85), 1.0),
                                       (0.3, 0.35, (1.0, 0.98, 0.9, 1.0), 1.0)):
                l = L * frac
                self._add(mj.mjtGeom.mjGEOM_ELLIPSOID, (rad * rr, rad * rr, 0.5 * l),
                          base + down * 0.5 * l, R, rgba, em)
        return self.r.render().copy()


# =========================================================================
# HUD
# =========================================================================


def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    import matplotlib.font_manager as fm

    for fam in (["Inter"], ["DejaVu Sans"]):
        try:
            path = fm.findfont(fm.FontProperties(family=fam, weight="bold" if bold else "normal"),
                               fallback_to_default=False)
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


class Hud:
    def __init__(self, scale: float = 1.0):
        self.s = scale
        self.f_title = _font(int(30 * scale), True)
        self.f_sub = _font(int(19 * scale))
        self.f_lbl = _font(int(16 * scale))
        self.f_val = _font(int(22 * scale), True)
        self.f_banner = _font(int(64 * scale), True)
        self.f_small = _font(int(18 * scale))

    def draw(self, frame: np.ndarray, title: str, subtitle: str, rows: list[tuple[str, str]],
             bars: list[tuple[str, float, tuple]], banner: tuple[str, str, tuple] | None,
             banner_alpha: float = 1.0, panel_right: bool = False) -> np.ndarray:
        from PIL import Image, ImageDraw

        s = self.s
        img = Image.fromarray(frame).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        W, H = img.size
        pad = int(24 * s)

        # Title block, top-left.
        tw = max(d.textlength(title, font=self.f_title), d.textlength(subtitle, font=self.f_sub))
        d.rounded_rectangle([pad - 12 * s, pad - 10 * s, pad + tw + 14 * s, pad + 70 * s],
                            radius=int(10 * s), fill=(10, 14, 20, 140))
        d.text((pad, pad - 4 * s), title, font=self.f_title, fill=(255, 255, 255, 255))
        d.text((pad, pad + 38 * s), subtitle, font=self.f_sub, fill=(205, 212, 222, 255))

        # Telemetry panel, bottom-left.
        ph = int((len(rows) * 50 + len(bars) * 44 + 24) * s)
        textw = max([d.textlength(v, font=self.f_val) for _, v in rows] +
                    [d.textlength(l.upper(), font=self.f_lbl) for l, _ in rows] + [0])
        pw = int(max(300 * s, textw + 32 * s))
        x0, y0 = pad - int(12 * s), H - pad - ph
        if panel_right:
            x0 = W - pad + int(12 * s) - pw
        if rows or bars:
            d.rounded_rectangle([x0, y0, x0 + pw, H - pad], radius=int(10 * s), fill=(10, 14, 20, 150))
        y = y0 + int(12 * s)
        for lbl, val in rows:
            d.text((x0 + 16 * s, y), lbl.upper(), font=self.f_lbl, fill=(170, 180, 195, 255))
            d.text((x0 + 16 * s, y + 18 * s), val, font=self.f_val, fill=(255, 255, 255, 255))
            y += int(50 * s)
        for lbl, frac, col in bars:
            d.text((x0 + 16 * s, y), lbl.upper(), font=self.f_lbl, fill=(170, 180, 195, 255))
            bx0, by0 = x0 + 16 * s, y + 22 * s
            bx1 = x0 + pw - 16 * s
            d.rounded_rectangle([bx0, by0, bx1, by0 + 10 * s], radius=int(5 * s), fill=(255, 255, 255, 50))
            fx = bx0 + (bx1 - bx0) * float(np.clip(frac, 0, 1))
            if fx > bx0 + 2:
                d.rounded_rectangle([bx0, by0, fx, by0 + 10 * s], radius=int(5 * s), fill=col + (255,))
            y += int(44 * s)

        if banner is not None:
            txt, sub, col = banner
            a = int(255 * banner_alpha)
            tw = d.textlength(txt, font=self.f_banner)
            sw = d.textlength(sub, font=self.f_small) if sub else 0
            bw = max(tw, sw) + 80 * s
            bx = (W - bw) / 2
            by = H * 0.15
            d.rounded_rectangle([bx, by, bx + bw, by + (118 if sub else 92) * s],
                                radius=int(14 * s), fill=(10, 14, 20, int(170 * banner_alpha)))
            d.text(((W - tw) / 2, by + 10 * s), txt, font=self.f_banner, fill=col + (a,))
            if sub:
                d.text(((W - sw) / 2, by + 84 * s), sub, font=self.f_small, fill=(230, 230, 230, a))

        img = Image.alpha_composite(img, over)
        return np.asarray(img.convert("RGB"))


def label_pane(frame: np.ndarray, text: str, scale: float) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame).convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    f = _font(int(16 * scale), True)
    tw = d.textlength(text, font=f)
    d.rounded_rectangle([6, 6, 6 + tw + 16, 6 + 26 * scale], radius=6, fill=(10, 14, 20, 160))
    d.text((14, 8), text, font=f, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(img, over).convert("RGB"))


# =========================================================================
# Shot planning
# =========================================================================

GREEN = (52, 211, 110)
RED = (240, 90, 80)
AMBER = (255, 176, 46)
BLUE = (80, 160, 255)


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    ker = np.ones(k) / k
    pad = np.pad(x, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], ker, mode="valid") for j in range(x.shape[1])], 1)


def plan_chase(ro: Rollout, cfg) -> list[tuple]:
    """Chase camera that drifts toward a framing of booster + catch point as
    the booster nears the catch plane."""
    za = cfg.catcher.catch_altitude
    tower = np.array([*cfg.catcher.tower_offset, za])
    p = ro.pos
    # Approach direction: view from the side of the booster's start, so the
    # tower is in frame behind the booster.
    start_az = math.degrees(math.atan2(p[0, 1] - tower[1], p[0, 0] - tower[0]))
    shots = []
    n = len(p)
    for i in range(n):
        h = p[i, 2] - za
        w = float(np.clip(1.0 - (h - 15.0) / 120.0, 0.0, 1.0))  # 0 far above, 1 near plane
        w = w * w * (3 - 2 * w)
        mid = 0.5 * (p[i] + ro.catch_point[i])
        look = (1 - w) * p[i] + w * mid
        dist = (1 - w) * 95.0 + w * 70.0
        elev = (1 - w) * -8.0 + w * -14.0
        az = start_az + 90.0 + 8.0 * ro.t[i] / max(ro.t[-1], 1.0) * 3
        shots.append((look, dist, az, elev))
    looks = _smooth(np.array([s[0] for s in shots]), 15)
    return [(looks[i], *shots[i][1:]) for i in range(n)]


def plan_wide(ro: Rollout, cfg) -> list[tuple]:
    za = cfg.catcher.catch_altitude
    tower = np.array([*cfg.catcher.tower_offset, 0.0])
    p = ro.pos
    start_az = math.degrees(math.atan2(p[0, 1] - tower[1], p[0, 0] - tower[0]))
    out = []
    for i in range(len(p)):
        top = max(p[i, 2] + 25.0, za + 30.0)
        look = np.array([0.5 * (p[i, 0] + tower[0]), 0.5 * (p[i, 1] + tower[1]), 0.5 * top])
        span = max(top, np.linalg.norm(p[i, :2] - tower[:2]) + 40.0)
        out.append((look, 1.25 * span + 40.0, start_az + 90.0, -4.0))
    looks = _smooth(np.array([o[0] for o in out]), 25)
    dists = _smooth(np.array([[o[1]] for o in out]), 25)[:, 0]
    return [(looks[i], dists[i], out[i][2], out[i][3]) for i in range(len(out))]


def telemetry(ro: Rollout, i: int, za: float):
    v = ro.vel[i]
    rel = ro.pos[i] - ro.catch_point[i]
    rows = [
        ("Time", f"{ro.t[i]:.1f} s"),
        ("Height above catch plane", f"{ro.pos[i, 2] - za:.1f} m"),
        ("Vertical speed", f"{-v[2]:.1f} m/s down" if v[2] < 0 else f"{v[2]:.1f} m/s up"),
        ("Horizontal distance to grip", f"{np.linalg.norm(rel[:2]):.1f} m"),
        ("Tilt", f"{ro.tilt[i] * DEG:.1f}°"),
    ]
    bars = [("Throttle", float(ro.throttle[i]), AMBER), ("Propellant", float(ro.fuel[i]), BLUE)]
    return rows, bars


def outcome_banner(ro: Rollout):
    if ro.success:
        return ("CAUGHT", "all catch conditions met at the catch plane", GREEN)
    clauses = ro.catch.get("failed_clauses") or [ro.terminal_kind or "no catch"]
    return ("MISSED", "failed: " + ", ".join(c.replace("_", " ") for c in clauses), RED)


# =========================================================================
# Video writing
# =========================================================================


def write_outputs(frames_iter, out_base: Path, fps: int, gif_width: int, gif_fps: int,
                  gif: bool = True, gif_seconds: float = 12.0) -> None:
    """MP4 of everything; GIF of only the last `gif_seconds` (the approach and
    catch), small enough for a README or web page."""
    import collections
    import imageio.v2 as imageio
    from PIL import Image

    out_base.parent.mkdir(parents=True, exist_ok=True)
    mp4 = out_base.with_suffix(".mp4")
    w = imageio.get_writer(str(mp4), fps=fps, codec="libx264", quality=8,
                           macro_block_size=8, pixelformat="yuv420p")
    gif_frames = collections.deque(maxlen=int(gif_seconds * gif_fps))
    step = max(1, round(fps / gif_fps))
    for k, f in enumerate(frames_iter):
        w.append_data(f)
        if gif and k % step == 0:
            im = Image.fromarray(f)
            h = int(im.height * gif_width / im.width)
            gif_frames.append(im.resize((gif_width, h), Image.LANCZOS))
    w.close()
    print(f"wrote {mp4}")
    if gif and gif_frames:
        g = out_base.with_suffix(".gif")
        pal = [fr.convert("P", palette=Image.ADAPTIVE, colors=128) for fr in gif_frames]
        pal[0].save(g, save_all=True, append_images=pal[1:], duration=int(1000 / gif_fps),
                    loop=0, optimize=True)
        print(f"wrote {g}")
    if gif_frames:
        poster = out_base.with_name(out_base.name + "_poster.png")
        Image.fromarray(f).save(poster)


def video_frames(ro: Rollout, cfg, width: int, height: int, title: str, subtitle: str,
                 pip: bool = True, hold_s: float = 3.0, fps: int = 50, slowmo_last_s: float = 1.5):
    """Yield the composited frames of one rollout."""
    from PIL import Image

    s = height / 1080.0
    main = Renderer(cfg, width, height)
    pw, ph = int(width * 0.30) // 8 * 8, int(height * 0.30) // 8 * 8
    wide = Renderer(cfg, pw, ph) if pip else None
    hud = Hud(s)
    za = cfg.catcher.catch_altitude
    chase = plan_chase(ro, cfg)
    wides = plan_wide(ro, cfg)
    n = len(ro.t)
    rng = np.random.default_rng(0)
    trail_len = 150

    # Frame schedule: real time, then the last `slowmo_last_s` at quarter speed.
    idx = list(range(n))
    k0 = max(0, n - int(slowmo_last_s * fps))
    sched = [float(i) for i in range(k0)] + list(np.linspace(k0, n - 1, 4 * (n - k0)))

    def frame_at(fi: float, banner=None, balpha=1.0, cam_override=None):
        i0 = int(math.floor(fi))
        i1 = min(i0 + 1, n - 1)
        a = fi - i0
        q = (1 - a) * ro.qpos[i0] + a * ro.qpos[i1]
        q[3:7] /= np.linalg.norm(q[3:7])
        i = i1 if a > 0.5 else i0
        main.set_state(q)
        look, dist, az, el = cam_override or chase[i]
        main.look(look, dist, az, el)
        trail = ro.engine[max(0, i - trail_len):i + 1]
        img = main.render(ro.throttle[i], trail, flicker=rng.standard_normal())
        if wide is not None:
            wide.set_state(q)
            wide.look(*wides[i])
            sm = wide.render(ro.throttle[i], ro.engine[:i + 1], flicker=0.0)
            sm = label_pane(sm, "Wide view", s * 1.2)
            m = int(24 * s)
            img[m:m + ph, width - m - pw:width - m] = sm
            img[m - 2:m, width - m - pw - 2:width - m + 2] = 255
            img[m + ph:m + ph + 2, width - m - pw - 2:width - m + 2] = 255
            img[m - 2:m + ph + 2, width - m - pw - 2:width - m - pw] = 255
            img[m - 2:m + ph + 2, width - m:width - m + 2] = 255
        rows, bars = telemetry(ro, i, za)
        sub = subtitle + ("   ·   4× slow motion" if fi >= k0 and banner is None and k0 > 0 else "")
        return hud.draw(img, title, sub, rows, bars, banner, balpha)

    for fi in sched:
        yield frame_at(fi)
    # Hold: slow orbit around the final state with the outcome banner.
    ban = outcome_banner(ro)
    look, dist, az, el = chase[-1]
    nh = int(hold_s * fps)
    for k in range(nh):
        cam = (look, dist, az + 35.0 * k / nh, el)
        yield frame_at(n - 1, ban, min(1.0, k / 12.0), cam)


def arm_state(ro: Rollout, i: int, cfg) -> tuple[float, float, float]:
    """(yaw [deg], extension radius [m], grip gap [m]) from the recorded qpos.
    qpos layout after the booster free joint: arm yaw, extension, grip L, grip R."""
    q = ro.qpos[i]
    gap = cfg.catcher.grip_open - (q[9] + q[10])
    return math.degrees(q[7]), float(q[8]), float(gap)


def plan_catcher(ro: Rollout, cfg) -> list[tuple]:
    """Fixed-ish close-up of the arm assembly, viewed from the side of the
    arm's mean heading so rotation and extension both read clearly. Widens
    slightly to bring the booster in as it arrives."""
    za = cfg.catcher.catch_altitude
    tx, ty = cfg.catcher.tower_offset
    yaw = np.degrees(np.unwrap(ro.qpos[:, 7]))
    az0 = float(np.mean(yaw)) - 125.0
    out = []
    for i in range(len(ro.t)):
        h = ro.pos[i, 2] - za
        w = float(np.clip(1.0 - (h - 10.0) / 60.0, 0.0, 1.0))
        dist = 46.0 + 10.0 * w
        look = np.array([tx + 0.4 * (ro.catch_point[i, 0] - tx), ty + 0.4 * (ro.catch_point[i, 1] - ty),
                         za + 3.0 + 8.0 * w])
        out.append((look, dist, az0, -24.0))
    looks = _smooth(np.array([o[0] for o in out]), 25)
    return [(looks[i], *out[i][1:]) for i in range(len(out))]


def plan_overhead(ro: Rollout, cfg, aspect: float) -> list[tuple]:
    """Straight-down orthographic view centred on the tower, zooming in as the
    booster closes so the arm's swing toward it stays legible."""
    tx, ty = cfg.catcher.tower_offset
    half = []
    for i in range(len(ro.t)):
        dxy = np.abs(ro.pos[i, :2] - [tx, ty])
        need = max(dxy[1] + 8.0, (dxy[0] + 8.0) / aspect, 20.0)
        half.append([need])
    half = _smooth(np.array(half), 51)[:, 0]
    tan = math.tan(math.radians(19.0))
    look = np.array([tx, ty, 450.0])
    return [(look, h / tan, 90.0, -90.0) for h in half]


class SplitLayout:
    """1920x1080: booster chase (left, tall), catcher close-up (top right),
    overhead view (bottom right). Each pane has its own small readout."""

    def __init__(self, cfg, W: int = 1920, H: int = 1080):
        self.cfg = cfg
        self.W, self.H = W, H
        self.lw = (W // 2) // 8 * 8
        self.rw = W - self.lw - 8
        self.th = (H - 8) // 2
        self.left = Renderer(cfg, self.lw, H)
        self.top = Renderer(cfg, self.rw, self.th)
        self.bot = Renderer(cfg, self.rw, H - 8 - self.th)
        self.bot.cam.orthographic = 1
        s = H / 1080.0
        self.s = s
        self.hud_l = Hud(s)
        self.hud_r = Hud(s * 0.85)


def split_frames(ro: Rollout, cfg, title: str, subtitle: str, W: int = 1920, H: int = 1080,
                 hold_s: float = 3.0, fps: int = 50, slowmo_last_s: float = 1.5,
                 layout: SplitLayout | None = None):
    L = layout or SplitLayout(cfg, W, H)
    za = cfg.catcher.catch_altitude
    chase = plan_chase(ro, cfg)
    catcher = plan_catcher(ro, cfg)
    over = plan_overhead(ro, cfg, L.rw / (H - 8 - L.th))
    n = len(ro.t)
    rng = np.random.default_rng(0)
    k0 = max(0, n - int(slowmo_last_s * fps))
    sched = [float(i) for i in range(k0)] + list(np.linspace(k0, n - 1, 4 * (n - k0)))
    yaw0 = arm_state(ro, 0, cfg)[0]

    def frame_at(fi, banner=None, balpha=1.0, orbit=0.0):
        i0 = int(math.floor(fi))
        i1 = min(i0 + 1, n - 1)
        a = fi - i0
        q = (1 - a) * ro.qpos[i0] + a * ro.qpos[i1]
        q[3:7] /= np.linalg.norm(q[3:7])
        i = i1 if a > 0.5 else i0
        thr = ro.throttle[i]
        fl = rng.standard_normal()
        for r in (L.left, L.top, L.bot):
            r.set_state(q)
        look, dist, az, el = chase[i]
        L.left.look(look, dist, az + orbit, el)
        img_l = L.left.render(thr, ro.engine[max(0, i - 150):i + 1], fl)
        L.top.look(*catcher[i])
        img_t = L.top.render(thr, ro.engine[max(0, i - 150):i + 1], fl, guides=True)
        L.bot.look(*over[i])
        img_b = L.bot.render(thr, ro.pos[:i + 1], 0.0, guides=True)

        rows, bars = telemetry(ro, i, za)
        sub = subtitle + ("   ·   4× slow motion" if fi >= k0 and banner is None and k0 > 0 else "")
        img_l = L.hud_l.draw(img_l, title, sub, rows, bars, banner, balpha)
        yaw, ext, gap = arm_state(ro, i, cfg)
        c = cfg.catcher
        arm_rows = [
            ("Arm rotation (from start)", f"{(yaw - yaw0 + 180) % 360 - 180:+.1f}°"),
            ("Arm extension", f"{ext:.1f} m  (range {c.r_min:.0f}–{c.r_max:.0f})"),
            ("Grip gap", f"{gap:.2f} m  ({'closing' if gap < c.grip_open - 0.05 else 'open'})"),
        ]
        img_t = L.hud_r.draw(img_t, "Catcher arms", "close-up · green = grip centre, "
                             "yellow = booster drop point", arm_rows, [], None, panel_right=True)
        img_b = L.hud_r.draw(img_b, "Overhead view", "straight down onto the tower",
                             [], [], None)
        out = np.full((H, W, 3), 255, np.uint8)
        out[:, :L.lw] = img_l
        out[:L.th, L.lw + 8:] = img_t
        out[L.th + 8:, L.lw + 8:] = img_b
        return out

    for fi in sched:
        yield frame_at(fi)
    ban = outcome_banner(ro)
    nh = int(hold_s * fps)
    for k in range(nh):
        yield frame_at(n - 1, ban, min(1.0, k / 12.0), orbit=35.0 * k / nh)


def compare_frames(rc: Rollout, rp: Rollout, cfg, labels: tuple[str, str], subtitle: str,
                   W: int = 1920, H: int = 1080, fps: int = 50, hold_s: float = 3.0):
    """Two columns (controller | policy); each column has the booster chase on
    top and the catcher close-up below, so arm motion is visible for both."""
    cw = (W - 8) // 2 // 8 * 8
    ph = (H - 8) // 2
    cols = []
    for ro, lab in ((rc, labels[0]), (rp, labels[1])):
        cols.append(dict(ro=ro, lab=lab, top=Renderer(cfg, cw, ph), bot=Renderer(cfg, cw, H - 8 - ph),
                         chase=plan_chase(ro, cfg), catcher=plan_catcher(ro, cfg),
                         n=len(ro.t), yaw0=arm_state(ro, 0, cfg)[0]))
    hud = Hud(H / 1080.0 * 0.8)
    za = cfg.catcher.catch_altitude
    total = max(c["n"] for c in cols) + int(hold_s * fps)
    rng = np.random.default_rng(0)
    for k in range(total):
        tiles = []
        for c in cols:
            ro, n = c["ro"], c["n"]
            i = min(k, n - 1)
            done = k >= n - 1
            for r in (c["top"], c["bot"]):
                r.set_state(ro.qpos[i])
            look, dist, az, el = c["chase"][i]
            c["top"].look(look, dist, az, el)
            fl = rng.standard_normal()
            t_img = c["top"].render(ro.throttle[i], ro.engine[max(0, i - 150):i + 1], fl)
            c["bot"].look(*c["catcher"][i])
            b_img = c["bot"].render(ro.throttle[i], ro.engine[max(0, i - 150):i + 1], fl, guides=True)
            rows, bars = telemetry(ro, i, za)
            ban = outcome_banner(ro) if done else None
            t_img = hud.draw(t_img, c["lab"], subtitle, rows[:3], bars[:1], ban,
                             min(1.0, (k - n + 1) / 12.0) if done else 1.0)
            yaw, ext, gap = arm_state(ro, i, cfg)
            b_img = hud.draw(b_img, "Catcher arms", "green = grip centre, yellow = booster drop point",
                             [("Arm rotation", f"{(yaw - c['yaw0'] + 180) % 360 - 180:+.1f}°"),
                              ("Extension / grip gap", f"{ext:.1f} m / {gap:.2f} m")], [], None,
                             panel_right=True)
            col = np.full((H, cw, 3), 255, np.uint8)
            col[:ph] = t_img
            col[ph + 8:] = b_img
            tiles.append(col)
        out = np.full((H, 2 * cw + 8, 3), 255, np.uint8)
        out[:, :cw] = tiles[0]
        out[:, cw + 8:] = tiles[1]
        yield out


# =========================================================================
# Commands
# =========================================================================

STAGE_NAMES = {
    "stage0_descend": "Stage 0: vertical descent",
    "stage1_hover": "Stage 1: hover and descend",
    "stage2_fixed_azimuth": "Stage 2: off-axis approach, fixed arms",
    "stage3_full_catch": "Stage 3: full catch, live arms",
    "stage4_noisy": "Stage 4: noisy full catch",
}


def cmd_video(a) -> None:
    actor = PolicyActor(a.model, a.vecnormalize)
    print(f"Searching for a {'successful' if not a.failure else 'failed'} episode on {a.stage}")
    ro = find_episode(actor, a.stage, not a.failure, a.seed)
    cfg = CURRICULUM[a.stage]()
    out = Path(a.out) / f"{a.name or a.stage}_{'catch' if ro.success else 'miss'}_seed{ro.seed}"
    out.parent.mkdir(parents=True, exist_ok=True)
    ro.save(out.with_suffix(".npz"))
    title = a.title or "Autonomous booster catch with deep RL"
    sub = f"{STAGE_NAMES.get(a.stage, a.stage)}   ·   {actor.label}"
    if a.layout == "split":
        frames = split_frames(ro, cfg, title, sub, a.width, a.height)
    else:
        frames = video_frames(ro, cfg, a.width, a.height, title, sub, pip=not a.no_pip)
    write_outputs(frames, out, 50, a.gif_width, a.gif_fps, gif_seconds=a.gif_seconds)


def cmd_compare(a) -> None:
    from PIL import Image

    pol = PolicyActor(a.model, a.vecnormalize)
    ctl = ControllerActor()
    print("Searching for a start state the policy catches and the controller misses")
    first = None
    for sd in range(a.seed, a.seed + 60):
        rp = rollout(pol, a.stage, sd)
        if not rp.success:
            continue
        rc = rollout(ctl, a.stage, sd)
        print(f"  seed {sd}: policy CAUGHT, controller {'CAUGHT' if rc.success else 'missed'}")
        first = first or (rp, rc)
        if not rc.success:
            break
    else:
        rp, rc = first
    cfg = CURRICULUM[a.stage]()
    w, h = (a.width - 8) // 2 // 8 * 8, a.height // 8 * 8
    sub = f"{STAGE_NAMES.get(a.stage, a.stage)}   ·   same start state"
    out = Path(a.out) / f"compare_{a.stage}_seed{rp.seed}"
    out.parent.mkdir(parents=True, exist_ok=True)
    rc.save(out.with_name(out.name + "_controller.npz"))
    rp.save(out.with_name(out.name + "_policy.npz"))
    if a.layout == "split":
        write_outputs(compare_frames(rc, rp, cfg, (ctl.label, pol.label), sub, a.width, a.height),
                      out, 50, a.gif_width, a.gif_fps, gif_seconds=a.gif_seconds)
        return
    g1 = video_frames(rc, cfg, w, h, ctl.label, sub, pip=False)
    g2 = video_frames(rp, cfg, w, h, pol.label, sub, pip=False)
    last = [None, None]

    def frames():
        while True:
            got = False
            row = []
            for j, g in enumerate((g1, g2)):
                try:
                    last[j] = next(g)
                    got = True
                except StopIteration:
                    pass
                row.append(last[j])
            if not got:
                return
            img = np.concatenate([row[0], np.full((h, 8, 3), 255, np.uint8), row[1]], 1)
            yield img

    write_outputs(frames(), out, 50, a.gif_width, a.gif_fps, gif_seconds=a.gif_seconds)


def cmd_figures(a) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    actor = PolicyActor(a.model, a.vecnormalize)
    cfg = CURRICULUM[a.stage]()
    c = cfg.catcher
    za = c.catch_altitude
    tx, ty = c.tower_offset
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"figdata_{a.stage}_{a.episodes}eps_seed{a.seed}"
    ros: list[Rollout] = []
    if cache.exists():
        ros = [Rollout.load(p) for p in sorted(cache.glob("*.npz"))]
    if len(ros) < a.episodes:
        cache.mkdir(exist_ok=True)
        ros = []
        for k in range(a.episodes):
            r = rollout(actor, a.stage, a.seed + k)
            r.save(cache / f"ep{k:03d}.npz")
            ros.append(r)
            print(f"  ep {k}: {'CAUGHT' if r.success else 'missed'}")
    n_ok = sum(r.success for r in ros)
    print(f"{n_ok}/{len(ros)} caught")

    # Palette: reference categorical slots 1 (blue) and 2 (orange), plus
    # marker shape, so caught/missed is never colour-alone.
    C_OK, C_MISS = "#257de0", "#f47230"
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({
        "font.family": ["Inter", "DejaVu Sans"], "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    sname = STAGE_NAMES.get(a.stage, a.stage)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}")
        plt.close(fig)
        print(f"wrote {out / name}.pdf/.png")

    th = np.linspace(0, 2 * np.pi, 200)

    # ---- F1: 3D trajectories ----
    fig = plt.figure(figsize=(6.4, 5.2))
    ax = fig.add_subplot(projection="3d")
    for r in ros:
        col = C_OK if r.success else C_MISS
        ax.plot(r.pos[:, 0] - tx, r.pos[:, 1] - ty, r.pos[:, 2], color=col, lw=1.0,
                alpha=0.85 if r.success else 0.75)
        ax.scatter(*(r.pos[0] - [tx, ty, 0]), color=col, s=8)
    for rr in (c.r_min, c.r_max):
        ax.plot(rr * np.cos(th), rr * np.sin(th), np.full_like(th, za), color=INK, lw=0.8)
    ax.plot([0, 0], [0, 0], [0, za], color=INK2, lw=3)
    ax.set_xlabel("x from tower [m]")
    ax.set_ylabel("y from tower [m]")
    ax.set_zlabel("altitude [m]")
    ax.view_init(elev=18, azim=-60)
    ax.plot([], [], color=C_OK, label=f"caught ({n_ok})")
    ax.plot([], [], color=C_MISS, label=f"missed ({len(ros) - n_ok})")
    ax.plot([], [], color=INK, lw=0.8, label="catch annulus")
    ax.legend(loc="upper left")
    ax.set_title(f"{sname}: {len(ros)} evaluation episodes", loc="left", fontsize=10)
    save(fig, f"fig_trajectories3d_{a.stage}")

    # ---- F2: top-down approach ----
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.fill(np.r_[c.r_max * np.cos(th), c.r_min * np.cos(th[::-1])],
            np.r_[c.r_max * np.sin(th), c.r_min * np.sin(th[::-1])],
            color="#999999", alpha=0.18, lw=0)
    for r in ros:
        col = C_OK if r.success else C_MISS
        ax.plot(r.pos[:, 0] - tx, r.pos[:, 1] - ty, color=col, lw=1.0, alpha=0.85)
        ax.plot(*(r.pos[0, :2] - [tx, ty]), "o", color=col, ms=3.5)
        ax.plot(*(r.pos[-1, :2] - [tx, ty]), "o" if r.success else "X", color=col, ms=6,
                mec="white", mew=0.8)
    ax.plot(0, 0, "s", color=INK, ms=6)
    ax.annotate("tower", (0, 0), xytext=(0, -16), textcoords="offset points", ha="center", color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_aspect("equal")
    ax.set_xlabel("x from tower [m]")
    ax.set_ylabel("y from tower [m]")
    ax.plot([], [], "o-", color=C_OK, label="caught (dot = end)")
    ax.plot([], [], "X-", color=C_MISS, label="missed (X = end)")
    ax.fill([], [], color="#999999", alpha=0.3, label=f"arm reach {c.r_min:.0f}–{c.r_max:.0f} m")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"{sname}: top-down approach paths", loc="left", fontsize=10)
    save(fig, f"fig_topdown_{a.stage}")

    # ---- F3: time series of one typical catch ----
    ok = [r for r in ros if r.success]
    if ok:
        med = np.median([r.t[-1] for r in ok])
        r = min(ok, key=lambda q: abs(q.t[-1] - med))
        rel = r.pos - r.catch_point
        panels = [
            ("height above\ncatch plane [m]", r.pos[:, 2] - za, None, ""),
            ("descent rate [m/s]", -r.vel[:, 2], cfg.catch.max_vertical_speed, "catch limit"),
            ("horizontal distance\nto grip [m]", np.linalg.norm(rel[:, :2], axis=1),
             cfg.catch.max_radial_error, "radial catch limit"),
            ("tilt [deg]", r.tilt * DEG, getattr(cfg.catch, "max_tilt", None), "catch limit"),
            ("throttle", r.throttle, None, ""),
        ]
        fig, axs = plt.subplots(len(panels), 1, figsize=(6.4, 7.0), sharex=True)
        for axp, (lbl, y, tol, tname) in zip(axs, panels):
            axp.plot(r.t, y, color=C_OK, lw=1.6)
            if tol is not None:
                tv = tol * DEG if "deg" in lbl else tol
                axp.axhline(tv, color=INK2, lw=0.8, ls="--")
            axp.set_ylabel(lbl, fontsize=8)
        axs[-1].set_xlabel("time [s]")
        axs[0].set_title(f"{sname}: one catch (seed {r.seed}), state vs time\n"
                         f"dashed lines: catch limits at the catch plane", loc="left", fontsize=10)
        fig.align_ylabels(axs)
        save(fig, f"fig_timeseries_{a.stage}")

    # ---- F4: terminal state vs tolerances ----
    att = [r for r in ros if r.catch]
    if att:
        fig, ax = plt.subplots(figsize=(5.4, 4.2))
        vt, rt = cfg.catch.max_vertical_speed, cfg.catch.max_radial_error
        ax.add_patch(plt.Rectangle((0, 0), rt, vt, color="#999999", alpha=0.18, lw=0))
        ax.annotate("catch window", (rt, vt), xytext=(-4, -12), textcoords="offset points",
                    ha="right", color=INK2, fontsize=8)
        for r in att:
            x, y = abs(r.catch["radial_error"]), abs(r.catch["vertical_speed"])
            ax.plot(x, y, "o" if r.success else "X", color=C_OK if r.success else C_MISS, ms=6,
                    mec="white", mew=0.8)
        ax.plot([], [], "o", color=C_OK, label="caught")
        from collections import Counter
        cl = Counter(c_ for r in att if not r.success for c_ in r.catch.get("failed_clauses", []))
        why = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in cl.most_common(3))
        ax.plot([], [], "X", color=C_MISS, label=f"missed (failed: {why})" if why else "missed")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
        ax.set_xlabel("radial error at catch plane [m]")
        ax.set_ylabel("descent rate at catch plane [m/s]")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{sname}: terminal state of each catch attempt", loc="left", fontsize=10)
        save(fig, f"fig_terminal_{a.stage}")

    summary = {"stage": a.stage, "episodes": len(ros), "caught": n_ok,
               "model": str(a.model), "seeds": [a.seed, a.seed + a.episodes - 1]}
    (out / f"figures_{a.stage}_summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("video", "compare", "figures"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--vecnormalize", default=None)
        p.add_argument("--stage", default="stage3_full_catch", choices=sorted(CURRICULUM))
        p.add_argument("--seed", type=int, default=1000)
        p.add_argument("--out", default=str(ROOT / "outputs" / "visuals"))
        if name in ("video", "compare"):
            p.add_argument("--layout", default="split", choices=["split", "single"],
                           help="split: booster + catcher + overhead panes (1920x1080); "
                                "single: booster chase with a wide-view inset (use 1280x720)")
            p.add_argument("--width", type=int, default=1920)
            p.add_argument("--height", type=int, default=1080)
            p.add_argument("--gif-width", type=int, default=720)
            p.add_argument("--gif-fps", type=int, default=12)
            p.add_argument("--gif-seconds", type=float, default=12.0)
        if name == "video":
            p.add_argument("--failure", action="store_true", help="render a missed episode")
            p.add_argument("--no-pip", action="store_true")
            p.add_argument("--title", default=None)
            p.add_argument("--name", default=None)
        if name == "figures":
            p.add_argument("--episodes", type=int, default=30)
    a = ap.parse_args()
    {"video": cmd_video, "compare": cmd_compare, "figures": cmd_figures}[a.cmd](a)


if __name__ == "__main__":
    main()
