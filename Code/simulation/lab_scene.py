"""Visual-only Indoor UAV Test Bay backdrop for MuJoCo (zero effect on physics).

Adds decorative props (landing pad 'H', 4-corner cage frame, 0.5m height ruler poles,
wind fan housing, and live 3D wind/force arrows) with contype="0" conaffinity="0".
Does NOT alter Quadrotor_Frame_354 V3 mass, inertia, wind math, IMU, or datasets.

Usage:
    python Code/simulation/lab_scene.py --verify
    python Code/simulation/lab_scene.py --preview ../THANHVIEN1/lab_scene_preview.png
    python Code/simulation/lab_scene.py
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
CODE_DIR = SIM_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from simulation.config import DRY_MASS_KG, DT_CTRL, ScenarioConfig
from simulation.controllers import SE3ESOController
from simulation.env import QuadrotorCADEnv, build_runtime_mjcf_xml
from simulation.trajectories import TrajectoryGenerator


def _add_deco(
    parent: ET.Element,
    name: str,
    gtype: str,
    pos: str,
    size: str,
    rgba: str,
    euler: str | None = None,
) -> None:
    attrs = {
        "name": name,
        "type": gtype,
        "pos": pos,
        "size": size,
        "rgba": rgba,
        "contype": "0",
        "conaffinity": "0",
    }
    if euler is not None:
        attrs["euler"] = euler
    ET.SubElement(parent, "geom", **attrs)


def build_lab_mjcf_xml() -> str:
    """Extend base CAD V3 runtime MJCF with decorative Indoor Test Bay geometry."""
    root = ET.fromstring(build_runtime_mjcf_xml())
    wb = root.find("worldbody")
    if wb is None:
        raise ValueError("Missing <worldbody> in base MJCF")

    # Replace flat checkerboard with calm lab mat aesthetic (visual only)
    asset = root.find("asset")
    if asset is not None:
        grid = asset.find("texture[@name='grid_tex']")
        if grid is not None:
            grid.set("rgb1", "0.18 0.21 0.26")
            grid.set("rgb2", "0.14 0.17 0.21")
            grid.set("markrgb", "0.28 0.34 0.42")
        sky = asset.find("texture[@name='skybox']")
        if sky is not None:
            sky.set("rgb1", "0.13 0.17 0.23")
            sky.set("rgb2", "0.06 0.08 0.11")

    # 1. Center landing pad "H" (1.0 x 1.0 m, crisp muted studio colors)
    _add_deco(wb, "lab_pad_base", "box", "0 0 0.003", "0.52 0.52 0.003", "0.11 0.13 0.17 1")
    _add_deco(wb, "lab_pad_ring", "cylinder", "0 0 0.0065", "0.42 0.001", "0.85 0.62 0.22 0.85")
    _add_deco(wb, "lab_pad_inner", "cylinder", "0 0 0.0072", "0.38 0.001", "0.13 0.16 0.20 1")
    _add_deco(wb, "lab_pad_h_l", "box", "-0.11 0 0.0082", "0.028 0.18 0.001", "0.86 0.88 0.90 0.92")
    _add_deco(wb, "lab_pad_h_r", "box", "0.11 0 0.0082", "0.028 0.18 0.001", "0.86 0.88 0.90 0.92")
    _add_deco(wb, "lab_pad_h_c", "box", "0 0 0.0082", "0.11 0.028 0.001", "0.86 0.88 0.90 0.92")

    # 1m / 2m reference rings (flat on floor) for instant visual altitude/trajectory scale
    _add_deco(wb, "lab_zone_n", "box", "0 1.0 0.002", "1.0 0.012 0.001", "0.24 0.55 0.72 0.55")
    _add_deco(wb, "lab_zone_s", "box", "0 -1.0 0.002", "1.0 0.012 0.001", "0.24 0.55 0.72 0.55")
    _add_deco(wb, "lab_zone_e", "box", "1.0 0 0.002", "0.012 1.0 0.001", "0.24 0.55 0.72 0.55")
    _add_deco(wb, "lab_zone_w", "box", "-1.0 0 0.002", "0.012 1.0 0.001", "0.24 0.55 0.72 0.55")

    # 2. Indoor safety cage frame (4.8 x 4.8 x 2.8 m) — keeps camera views totally clear
    hx, hy, h_top = 2.4, 2.4, 2.8
    pillar_rgba = "0.22 0.25 0.30 1"
    for i, (px, py) in enumerate(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))):
        _add_deco(wb, f"lab_pillar_{i}", "cylinder", f"{px} {py} {h_top/2}", f"0.045 {h_top/2}", pillar_rgba)
        _add_deco(wb, f"lab_foot_{i}", "box", f"{px} {py} 0.02", "0.14 0.14 0.02", "0.30 0.34 0.40 1")
    # Top beams
    _add_deco(wb, "lab_beam_n", "box", f"0 {hy} {h_top}", f"{hx} 0.035 0.035", pillar_rgba)
    _add_deco(wb, "lab_beam_s", "box", f"0 {-hy} {h_top}", f"{hx} 0.035 0.035", pillar_rgba)
    _add_deco(wb, "lab_beam_e", "box", f"{hx} 0 {h_top}", f"0.035 {hy} 0.035", pillar_rgba)
    _add_deco(wb, "lab_beam_w", "box", f"{-hx} 0 {h_top}", f"0.035 {hy} 0.035", pillar_rgba)

    # Low safety curb along far edges (north & west) for depth without blocking camera
    _add_deco(wb, "lab_wall_n", "box", f"0 {hy+0.02} 1.4", f"{hx} 0.015 1.4", "0.10 0.13 0.18 0.55")
    _add_deco(wb, "lab_wall_w", "box", f"{-hx-0.02} 0 1.4", f"0.015 {hy} 1.4", "0.10 0.13 0.18 0.45")
    # Horizontal 1.5 m nominal-hover reference stripe on rear walls
    _add_deco(wb, "lab_stripe_n", "box", f"0 {hy-0.005} 1.5", f"{hx} 0.006 0.012", "0.24 0.72 0.56 0.55")
    _add_deco(wb, "lab_stripe_w", "box", f"{-hx+0.005} 0 1.5", f"0.006 {hy} 0.012", "0.24 0.72 0.56 0.45")
    # Subtle LED strip bars along rear top rail
    for k, lx in enumerate((-1.4, 0.0, 1.4)):
        _add_deco(wb, f"lab_led_{k}", "box", f"{lx} {hy-0.08} {h_top-0.06}", "0.45 0.02 0.012", "0.85 0.91 0.98 0.9")

    # 3. Height ruler pole at rear-right (2.15, 2.15) with 0.5m ticks
    rx, ry = 2.15, 2.15
    _add_deco(wb, "lab_ruler_pole", "cylinder", f"{rx} {ry} 1.1", "0.02 1.1", "0.42 0.46 0.54 1")
    for h_tick in (0.5, 1.0, 1.5, 2.0):
        col = "0.25 0.78 0.56 0.95" if abs(h_tick - 1.5) < 0.01 else "0.72 0.76 0.82 0.85"
        _add_deco(wb, f"lab_tick_{int(h_tick*10)}", "box", f"{rx-0.08} {ry} {h_tick}", "0.08 0.012 0.012", col)

    # 4. Decorative industrial wind fan unit positioned on -X side (well clear of flight path)
    fx, fy = -2.05, 0.25
    _add_deco(wb, "lab_fan_base", "box", f"{fx} {fy} 0.45", "0.22 0.55 0.45", "0.18 0.21 0.26 1")
    _add_deco(wb, "lab_fan_trim", "box", f"{fx} {fy} 0.03", "0.25 0.58 0.03", "0.85 0.62 0.22 0.75")
    _add_deco(wb, "lab_fan_shroud", "cylinder", f"{fx+0.02} {fy} 1.45", "0.52 0.16", "0.24 0.28 0.34 1", euler="0 1.5708 0")
    _add_deco(wb, "lab_fan_inner", "cylinder", f"{fx+0.175} {fy} 1.45", "0.45 0.008", "0.09 0.12 0.17 1", euler="0 1.5708 0")
    _add_deco(wb, "lab_fan_hub", "cylinder", f"{fx+0.215} {fy} 1.45", "0.095 0.025", "0.88 0.58 0.20 1", euler="0 1.5708 0")
    for k, ang in enumerate((0.0, 1.0472, 2.0944)):
        _add_deco(wb, f"lab_fan_blade_{k}", "box", f"{fx+0.20} {fy} 1.45", "0.012 0.42 0.068", "0.42 0.52 0.65 1", euler=f"{ang:.4f} 0 0")
    # Faint spinning disc motion blur inside fan shroud
    _add_deco(wb, "lab_fan_blur", "cylinder", f"{fx+0.205} {fy} 1.45", "0.43 0.004", "0.55 0.72 0.88 0.10", euler="0 1.5708 0")

    # 5. Add clean hero camera framing full landing pad 'H', fan, ruler & drone
    if wb.find("camera[@name='lab_hero_cam']") is None:
        ET.SubElement(
            wb,
            "camera",
            name="lab_hero_cam",
            pos="2.18 -2.30 2.22",
            xyaxes="0.725 0.689 0 -0.220 0.232 0.947",
        )
    if wb.find("camera[@name='lab_close_cam']") is None:
        ET.SubElement(
            wb,
            "camera",
            name="lab_close_cam",
            mode="targetbody",
            target="base_link",
            pos="0.95 -1.10 1.85",
        )

    return ET.tostring(root, encoding="unicode")


class LabQuadrotorEnv(QuadrotorCADEnv):
    """Same exact physics as QuadrotorCADEnv, only rendered inside the Indoor Test Bay."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Swap compiled model to decorative lab XML (identical base_link/payload/motor IDs)
        self._mjcf_xml = build_lab_mjcf_xml()
        self.model = mujoco.MjModel.from_xml_string(self._mjcf_xml)
        self.data = mujoco.MjData(self.model)
        self._base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._payload_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload_attached")
        self._payload_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "payload_geom")
        self._motor_sids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"motor_{i}") for i in range(4)
        ]
        self._prop_gids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"prop_visual_{i}") for i in range(4)
        ]
        self._prop_base_quats = [
            self.model.geom_quat[gid].copy() if gid >= 0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            for gid in self._prop_gids
        ]
        # Visual-only industrial fan blade handles + airflow particle seeds
        self._fan_blade_gids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"lab_fan_blade_{k}") for k in range(3)
        ]
        self._fan_blur_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "lab_fan_blur")
        self._fan_angle = 0.0
        self._stream_rng = np.random.default_rng(7)
        self._stream_pts = np.column_stack([
            self._stream_rng.uniform(-1.85, 1.95, 28),
            self._stream_rng.uniform(-1.45, 1.55, 28),
            self._stream_rng.uniform(0.75, 2.15, 28),
        ])
        self._stream_phases = self._stream_rng.uniform(0.0, 1.0, 28)
        # Visual-only falling payload state after release (zero effect on drone physics)
        self._drop_vis_active = False
        self._drop_vis_landed = False
        self._drop_vis_pos = np.zeros(3, dtype=np.float64)
        self._drop_vis_vel = np.zeros(3, dtype=np.float64)
        self._drop_vis_ang = np.zeros(3, dtype=np.float64)
        self._drop_vis_omega = np.zeros(3, dtype=np.float64)
        self._prev_dropped = False

    def reset_lab_visuals(self) -> None:
        self._drop_vis_active = False
        self._drop_vis_landed = False
        self._prev_dropped = bool(self._payload_dropped)

    def _step_falling_payload_visual(self, dt: float) -> None:
        # Trigger exact world release position & velocity the moment payload detaches
        if self._payload_dropped and not self._prev_dropped:
            self._drop_vis_active = True
            self._drop_vis_landed = False
            self._drop_vis_pos = np.array(self.data.xpos[self._payload_bid], dtype=np.float64)
            self._drop_vis_vel = np.array(self.data.qvel[0:3], dtype=np.float64)
            self._drop_vis_ang = np.zeros(3, dtype=np.float64)
            self._drop_vis_omega = np.array([2.2, -1.5, 0.8], dtype=np.float64)
        if not self._payload_dropped and self._prev_dropped:
            self._drop_vis_active = False
            self._drop_vis_landed = False
        self._prev_dropped = bool(self._payload_dropped)

        if not self._drop_vis_active or self._drop_vis_landed or dt <= 0.0:
            return

        # Ballistic free fall under gravity with one realistic damped floor bounce
        floor_z = 0.025 + 0.006  # half-height (25 mm) + landing pad top (6 mm)
        self._drop_vis_vel[2] -= 9.81 * dt
        self._drop_vis_vel[0:2] *= math.exp(-0.25 * dt)
        self._drop_vis_pos += self._drop_vis_vel * dt
        self._drop_vis_ang += self._drop_vis_omega * dt
        if self._drop_vis_pos[2] <= floor_z:
            self._drop_vis_pos[2] = floor_z
            if abs(self._drop_vis_vel[2]) > 0.65:
                self._drop_vis_vel[2] = -0.28 * self._drop_vis_vel[2]
                self._drop_vis_vel[0:2] *= 0.45
                self._drop_vis_omega *= 0.4
            else:
                self._drop_vis_vel[:] = 0.0
                self._drop_vis_omega[:] = 0.0
                self._drop_vis_ang[0:2] = 0.0  # settle flat on pad
                self._drop_vis_landed = True

    def _draw_arrow(
        self, scene: mujoco.MjvScene, p0: np.ndarray, p1: np.ndarray, radius: float, rgba: list[float]
    ) -> None:
        if scene.ngeom >= scene.maxgeom or np.linalg.norm(p1 - p0) < 0.04:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, radius, p0, p1)
        scene.ngeom += 1

    def update_lab_visuals(
        self,
        scene: mujoco.MjvScene,
        state: dict,
        dt: float,
        f_phy: np.ndarray | None = None,
        f_mlp: np.ndarray | None = None,
    ) -> None:
        """Animate fan blades, wind airflow, falling dropped payload, and observer arrows (visual only)."""
        self._step_falling_payload_visual(dt)
        wind = np.asarray(state.get("wind_w", np.zeros(3)), dtype=np.float64)
        w_mag = float(np.linalg.norm(wind))

        # 1. Rotate industrial fan blades smoothly around local X axis (speed tracks wind)
        fan_omega = 3.5 + 2.4 * min(w_mag, 12.0)  # scaled for crisp motion without strobing
        self._fan_angle = (self._fan_angle + fan_omega * dt) % (2.0 * math.pi)
        for k, gid in enumerate(self._fan_blade_gids):
            if gid < 0:
                continue
            ang = self._fan_angle + k * (math.pi / 3.0)
            half = 0.5 * ang
            self.model.geom_quat[gid] = np.array([math.cos(half), math.sin(half), 0.0, 0.0], dtype=np.float64)
        if self._fan_blur_gid >= 0:
            blur_a = float(np.clip(0.06 + 0.018 * w_mag, 0.06, 0.24))
            self.model.geom_rgba[self._fan_blur_gid, 3] = blur_a

        # 2. Advect flowing airflow streamlines across the test volume along live wind_w
        if w_mag > 0.15:
            w_dir = wind / w_mag
            # Visual speed scaled so wind streaks clearly flow across frames
            advect_v = (0.65 + 0.35 * min(w_mag, 12.0)) * w_dir
            self._stream_pts += advect_v * dt
            # Wrap streamlines cleanly inside the 3D test bay box
            mins = np.array([-1.85, -1.45, 0.70])
            maxs = np.array([1.95, 1.55, 2.20])
            span = maxs - mins
            self._stream_pts = mins + np.mod(self._stream_pts - mins, span)

            streak_len = min(0.32 + 0.08 * w_mag, 1.10)
            base_alpha = float(np.clip(0.24 + 0.05 * w_mag, 0.24, 0.72))
            for i in range(len(self._stream_pts)):
                if scene.ngeom >= scene.maxgeom:
                    break
                p0 = self._stream_pts[i]
                # Subtle sinusoidal swirl so streaks look like real airflow ribbons
                phase = 2.0 * math.pi * (self._stream_phases[i] + 0.45 * float(self.data.time))
                swirl = np.array([0.0, 0.03 * math.sin(phase), 0.025 * math.cos(phase)])
                p_tail = p0 - 0.5 * streak_len * w_dir + swirl
                p_head = p0 + 0.5 * streak_len * w_dir - swirl * 0.4
                # Soft cyan/white wind-tunnel filament color
                alpha = base_alpha * (0.65 + 0.35 * math.sin(phase) ** 2)
                g = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    g,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    np.zeros(3),
                    np.zeros(3),
                    np.zeros(9),
                    np.array([0.52, 0.86, 0.98, alpha], dtype=np.float32),
                )
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0055, p_tail, p_head)
                scene.ngeom += 1

        # 3. Visual-only falling payload box after release (orange 80x60x50 mm)
        if self._drop_vis_active and scene.ngeom < scene.maxgeom:
            g = scene.geoms[scene.ngeom]
            mat = np.zeros(9, dtype=np.float64)
            quat = np.zeros(4, dtype=np.float64)
            ax, ay, az = self._drop_vis_ang
            cx, sx = math.cos(ax * 0.5), math.sin(ax * 0.5)
            cy, sy = math.cos(ay * 0.5), math.sin(ay * 0.5)
            cz, sz = math.cos(az * 0.5), math.sin(az * 0.5)
            quat[:] = [
                cx * cy * cz + sx * sy * sz,
                sx * cy * cz - cx * sy * sz,
                cx * sy * cz + sx * cy * sz,
                cx * cy * sz - sx * sy * cz,
            ]
            mujoco.mju_quat2Mat(mat, quat)
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_BOX,
                np.array([0.040, 0.030, 0.025], dtype=np.float64),
                self._drop_vis_pos,
                mat,
                np.array([0.92, 0.36, 0.12, 1.0], dtype=np.float32),
            )
            scene.ngeom += 1

        # 4. Color-coded 3D force comparison arrows: White=TRUE, Cyan=Newton-Euler, Orange=MLP
        pos = np.asarray(state["pos"], dtype=np.float64)
        f_true = np.asarray(state.get("wrench_true", np.zeros(6)), dtype=np.float64)[:3]
        if f_phy is None and f_mlp is None:
            f_mag = float(np.linalg.norm(f_true))
            if f_mag > 0.20:
                f_dir = f_true / f_mag
                f_len = min(0.18 + 0.08 * f_mag, 0.88)
                self._draw_arrow(scene, pos + 0.16 * f_dir, pos + (0.16 + f_len) * f_dir, 0.014, [1.0, 0.58, 0.14, 0.95])
        else:
            # Draw 3 parallel-offset arrows so viewers immediately see divergence
            for vec, offset, rgba, rad in (
                (f_true, np.array([0.0, 0.0, 0.0]), [0.96, 0.97, 0.99, 0.95], 0.015),
                (f_phy, np.array([0.07, 0.05, 0.0]), [0.18, 0.84, 0.98, 0.95], 0.013),
                (f_mlp, np.array([-0.07, -0.05, 0.0]), [1.00, 0.52, 0.14, 0.95], 0.013),
            ):
                if vec is None:
                    continue
                fm = float(np.linalg.norm(vec))
                if fm > 0.15:
                    fd = vec / fm
                    fl = min(0.16 + 0.09 * fm, 0.92)
                    p0 = pos + offset + 0.16 * fd
                    self._draw_arrow(scene, p0, p0 + fl * fd, rad, rgba)


def add_live_vectors(scene: mujoco.MjvScene, state: dict) -> None:
    """Draw visual-only 3D arrows: cyan = wind velocity, amber = disturbance force F_dist."""
    pos = np.asarray(state["pos"], dtype=np.float64)
    wind = np.asarray(state.get("wind_w", np.zeros(3)), dtype=np.float64)
    wrench = np.asarray(state.get("wrench_true", np.zeros(6)), dtype=np.float64)
    f_dist = wrench[:3]

    def _arrow(p0: np.ndarray, p1: np.ndarray, radius: float, rgba: list[float]) -> None:
        if scene.ngeom >= scene.maxgeom or np.linalg.norm(p1 - p0) < 0.04:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_ARROW,
            np.zeros(3),
            np.zeros(3),
            np.zeros(9),
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, radius, p0, p1)
        scene.ngeom += 1

    # Cyan wind arrow floating above drone
    w_mag = float(np.linalg.norm(wind))
    if w_mag > 0.2:
        w_dir = wind / w_mag
        w_len = min(0.22 + 0.08 * w_mag, 1.05)
        start = pos + np.array([0.0, 0.0, 0.28]) - 0.5 * w_len * w_dir
        _arrow(start, start + w_len * w_dir, 0.016, [0.22, 0.84, 0.98, 0.95])

    # Amber disturbance force arrow starting just outside drone body so it stays clearly visible
    f_mag = float(np.linalg.norm(f_dist))
    if f_mag > 0.15:
        f_len = min(0.18 + 0.09 * f_mag, 0.95)
        f_dir = f_dist / f_mag
        f_start = pos + 0.16 * f_dir
        _arrow(f_start, f_start + f_len * f_dir, 0.020, [1.0, 0.58, 0.14, 0.98])


def verify_zero_physics_diff() -> None:
    """Prove decorative backdrop changes ZERO physics values (bit-for-bit identical)."""
    sc = ScenarioConfig(
        name="parity_check",
        trajectory="figure8",
        duration_s=1.0,
        payload_mass_kg=0.30,
        payload_pos_m=(0.0, 0.0, -0.055),
        drop_time_s=0.5,
        post_drop_mass_kg=0.0,
        wind_enabled=True,
        wind_mean_w=(2.0, -1.5, 0.0),
        wind_gust_peak_mps=8.0,
        wind_turbulence_sigma=0.6,
        use_imu_noise=True,
        seed=10000,
    )
    e_base = QuadrotorCADEnv(scenario=sc, action_mode="thrust")
    e_lab = LabQuadrotorEnv(scenario=sc, action_mode="thrust")
    _, s_b = e_base.reset(seed=sc.seed)
    _, s_l = e_lab.reset(seed=sc.seed)
    assert e_base.model.nv == e_lab.model.nv and e_base.model.nq == e_lab.model.nq
    assert np.allclose(e_base.model.body_mass[e_base._base_bid], e_lab.model.body_mass[e_lab._base_bid])
    assert np.allclose(e_base.model.body_inertia[e_base._base_bid], e_lab.model.body_inertia[e_lab._base_bid])

    c_b, c_l = SE3ESOController(), SE3ESOController()
    c_b.reset(); c_l.reset()
    max_pos_d, max_w_d = 0.0, 0.0
    for _ in range(100):
        u_b = np.asarray(c_b.compute_control(s_b, dt=DT_CTRL)["thrust"])
        u_l = np.asarray(c_l.compute_control(s_l, dt=DT_CTRL)["thrust"])
        _, _, _, _, s_b = e_base.step(u_b)
        _, _, _, _, s_l = e_lab.step(u_l)
        max_pos_d = max(max_pos_d, float(np.max(np.abs(s_b["pos"] - s_l["pos"]))))
        max_w_d = max(max_w_d, float(np.max(np.abs(s_b["wrench_true"] - s_l["wrench_true"]))))
    e_base.close(); e_lab.close()
    print(f"[VERIFY] nv={e_lab.model.nv}, max_pos_diff={max_pos_d:.3e} m, max_wrench_diff={max_w_d:.3e}")
    assert max_pos_d == 0.0 and max_w_d == 0.0
    print("[VERIFY] PASS: Decorative lab backdrop has EXACTLY 0.0 effect on physics.")


def render_preview(png_path: Path, gif_path: Path | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    sc = ScenarioConfig(
        name="lab_preview",
        trajectory="figure8",
        duration_s=5.0,
        hover_pos=(0.0, 0.0, 1.5),
        start_pos=(0.0, 0.0, 1.5),
        payload_mass_kg=0.30,
        payload_pos_m=(0.0, 0.0, -0.055),
        drop_time_s=2.5,
        post_drop_mass_kg=0.0,
        wind_enabled=True,
        wind_mean_w=(2.2, -1.2, 0.0),
        wind_gust_peak_mps=8.5,
        wind_turbulence_sigma=0.6,
        gust_rate_hz=0.35,
        use_imu_noise=True,
        seed=10000,
    )
    env = LabQuadrotorEnv(scenario=sc, action_mode="thrust")
    _, state = env.reset(seed=sc.seed)
    env.traj_gen = TrajectoryGenerator(mode="figure8", center=sc.hover_pos, amp_xy=(0.75, 0.45), amp_z=0.12, period_s=5.0)
    state = env.get_state()
    ctrl = SE3ESOController(); ctrl.reset()

    r_hero = mujoco.Renderer(env.model, height=480, width=720)
    r_close = mujoco.Renderer(env.model, height=360, width=480)
    n_steps = int(round(sc.duration_s / DT_CTRL))
    shots = {}
    gif_frames = []

    for i in range(n_steps):
        u = np.asarray(ctrl.compute_control(state, dt=DT_CTRL)["thrust"])
        _, _, term, trunc, state = env.step(u)
        t = i * DT_CTRL
        if i in (0, 120, 240, 260, 380):
            r_hero.update_scene(env.data, camera="lab_hero_cam")
            env.update_lab_visuals(r_hero.scene, state, DT_CTRL)
            img_h = r_hero.render().copy()
            r_close.update_scene(env.data, camera="lab_close_cam")
            env.update_lab_visuals(r_close.scene, state, 0.0)
            img_c = r_close.render().copy()
            shots[i] = (t, img_h, img_c, state["wind_w"].copy(), state["wrench_true"].copy(), bool(env._payload_dropped))
        elif i % 4 != 0:
            # Keep fan & airflow continuously animated even between sampled preview frames
            env.update_lab_visuals(r_hero.scene, state, DT_CTRL)
        if gif_path is not None and i % 4 == 0:
            r_hero.update_scene(env.data, camera="lab_hero_cam")
            env.update_lab_visuals(r_hero.scene, state, DT_CTRL)
            im = Image.fromarray(r_hero.render().copy())
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 720, 32], fill=(14, 18, 24))
            tag = "SAU THA TAI (0g)" if env._payload_dropped else "DANG MANG 300g"
            w_spd = float(np.linalg.norm(state["wind_w"]))
            d.text((10, 9), f"t={t:4.2f}s | {tag} | Gio={w_spd:4.1f} m/s (luong gio) | Fz={state['wrench_true'][2]:+5.2f} N (cam)", fill=(238, 210, 130))
            gif_frames.append(im)
        if term or trunc:
            break
    env.close()

    # Compose clean 2x2 showcase PNG (large hero shots + close-ups)
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(14, 8.6), dpi=130, facecolor="#11151c")
    gs = fig.add_gridspec(2, 2, hspace=0.22, wspace=0.08)
    panels = [
        (0, 0, shots[120], "Góc toàn cảnh phòng thử — đang mang 300g + gió"),
        (0, 1, shots[260], "Ngay sau khi thả tải (t = 2.60 s) — mất hộp tải"),
        (1, 0, shots[120], "Cận cảnh drone & mũi tên lực (đang mang tải)"),
        (1, 1, shots[380], "Cận cảnh bay ổn định sau thả tải (t = 3.80 s)"),
    ]
    for r, c, data, title in panels:
        t, img_h, img_c, wind, wr, dropped = data
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(img_h if r == 0 else img_c)
        w_spd = float(np.linalg.norm(wind))
        ax.set_title(f"{title}\nGió={w_spd:.1f} m/s | F_dist=[{wr[0]:+.2f}, {wr[1]:+.2f}, {wr[2]:+.2f}] N", fontsize=9.8, color="#e9edf4")
        ax.axis("off")

    fig.suptitle(
        "MÔI TRƯỜNG THAM CHIẾU PHÒNG THỬ UAV (CAD V3 · TRANG TRÍ THUẦN HÌNH ẢNH, KHÔNG ĐỔI VẬT LÝ)",
        fontsize=12.5,
        fontweight="bold",
        color="#f2f5fa",
    )
    fig.text(
        0.5, 0.012,
        "Chú thích: Dải luồng xanh trắng = luồng gió đang trôi theo wind_w | Cánh quạt công nghiệp quay theo tốc độ gió | Mũi tên cam = F_dist | contype=0",
        ha="center", fontsize=8.8, color="#9ba6b8",
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, bbox_inches="tight", facecolor="#11151c")
    plt.close(fig)
    print(f"[PREVIEW] Saved PNG: {png_path} ({png_path.stat().st_size:,} bytes)")

    if gif_path is not None and gif_frames:
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=40, loop=0)
        print(f"[PREVIEW] Saved GIF: {gif_path} ({gif_path.stat().st_size:,} bytes, {len(gif_frames)} frames)")


def run_interactive() -> None:
    import mujoco.viewer

    sc = ScenarioConfig(
        name="lab_live",
        trajectory="figure8",
        duration_s=60.0,
        hover_pos=(0.0, 0.0, 1.5),
        start_pos=(0.0, 0.0, 1.5),
        payload_mass_kg=0.30,
        payload_pos_m=(0.0, 0.0, -0.055),
        drop_time_s=6.0,
        post_drop_mass_kg=0.0,
        wind_enabled=True,
        wind_mean_w=(2.2, -1.2, 0.0),
        wind_gust_peak_mps=8.5,
        wind_turbulence_sigma=0.6,
        use_imu_noise=True,
        seed=10000,
    )
    env = LabQuadrotorEnv(scenario=sc, action_mode="thrust")
    _, state = env.reset(seed=sc.seed)
    env.traj_gen = TrajectoryGenerator(mode="figure8", center=sc.hover_pos, amp_xy=(0.75, 0.45), amp_z=0.12, period_s=6.0)
    state = env.get_state()
    ctrl = SE3ESOController(); ctrl.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 1.1]
        viewer.cam.distance = 4.6
        viewer.cam.azimuth = 132
        viewer.cam.elevation = -20
        while viewer.is_running():
            t0 = time.perf_counter()
            u = np.asarray(ctrl.compute_control(state, dt=DT_CTRL)["thrust"])
            _, _, term, trunc, state = env.step(u)
            viewer.user_scn.ngeom = 0
            env.update_lab_visuals(viewer.user_scn, state, DT_CTRL)
            viewer.sync()
            if term or trunc:
                _, state = env.reset(seed=sc.seed)
                ctrl.reset()
            rem = DT_CTRL - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
    env.close()


def render_gen_preview(png_path: Path, gif_path: Path | None = None) -> None:
    """Render 3 real dataset episodes (ep00 figure8, ep01 helix+drop, ep02 hover) side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    from deep_learning.generate_dataset import WINDOW_LEN, _sample_episode_config
    from simulation.controllers import GeometricSE3Controller

    rng = np.random.default_rng(2026)
    cfgs = []
    for ep_id in range(3):
        sc, tp = _sample_episode_config("train", ep_id, rng)
        cfgs.append((ep_id, sc, tp))

    env = LabQuadrotorEnv(scenario="nominal_hover", action_mode="thrust")
    r_hero = mujoco.Renderer(env.model, height=360, width=540)

    ep_results = []
    gif_frames = []
    total_windows = 0

    for ep_id, sc, tp in cfgs:
        env.scenario = sc
        _, state = env.reset(seed=sc.seed)
        env.traj_gen = TrajectoryGenerator(
            mode=sc.trajectory,
            center=sc.hover_pos,
            amp_xy=tp["amp_xy"],
            amp_z=tp["amp_z"],
            period_s=tp["period_s"],
        )
        state = env.get_state()
        pilot_name = "SE3+ESO" if ep_id % 2 == 0 else "SE3"
        ctrl = SE3ESOController() if ep_id % 2 == 0 else GeometricSE3Controller()
        ctrl.reset()

        n_steps = int(round(sc.duration_s / DT_CTRL))
        ts, fzs, fxs, taus = [], [], [], []
        snap_rgb = None
        snap_t = 0.0
        snap_idx = int(n_steps * (0.65 if sc.drop_time_s is not None else 0.45))

        for i in range(n_steps):
            u = np.asarray(ctrl.compute_control(state, dt=DT_CTRL)["thrust"], dtype=np.float64)
            _, _, term, trunc, state = env.step(u)
            t = i * DT_CTRL
            w = state["wrench_true"]
            ts.append(t); fxs.append(float(w[0])); fzs.append(float(w[2])); taus.append(float(np.linalg.norm(w[3:])))

            need_render = (i == snap_idx) or (gif_path is not None and i % 6 == 0)
            if need_render:
                r_hero.update_scene(env.data, camera="lab_hero_cam")
                env.update_lab_visuals(r_hero.scene, state, DT_CTRL if i % 6 == 0 else 0.0)
                rgb = r_hero.render().copy()
                if i == snap_idx:
                    snap_rgb = rgb
                    snap_t = t
                if gif_path is not None and i % 6 == 0:
                    n_win_now = max(0, (i + 1) - WINDOW_LEN + 1)
                    im = Image.fromarray(rgb)
                    d = ImageDraw.Draw(im)
                    d.rectangle([0, 0, 540, 44], fill=(14, 18, 24))
                    w_spd = float(np.linalg.norm(state["wind_w"]))
                    drop_tag = " | THA TAI" if env._payload_dropped else f" | {sc.payload_mass_kg*1000:.0f}g"
                    d.text((8, 6), f"train ep{ep_id:02d} | {sc.trajectory.upper()} | {pilot_name}{drop_tag} | Gio {w_spd:.1f} m/s", fill=(140, 220, 250))
                    d.text((8, 24), f"t={t:4.2f}s | Da ghi: {total_windows + n_win_now:4d} mau (16x16->6) | Fz={w[2]:+5.2f} N", fill=(242, 206, 120))
                    gif_frames.append(im)
            elif gif_path is not None:
                env.update_lab_visuals(r_hero.scene, state, DT_CTRL)

            if term or trunc:
                break

        n_win_ep = max(0, len(ts) - WINDOW_LEN + 1)
        total_windows += n_win_ep
        ep_results.append((ep_id, sc, pilot_name, snap_rgb, snap_t, ts, fxs, fzs, taus, n_win_ep))
        print(f"[GEN-PREVIEW] ep{ep_id:02d} {sc.trajectory:7s} {pilot_name:7s} payload={sc.payload_mass_kg*1000:3.0f}g gust={sc.wind_gust_peak_mps:4.1f}m/s drop={sc.drop_time_s} -> {n_win_ep} windows")

    env.close()

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(15, 7.6), dpi=130, facecolor="#11151c")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.9], hspace=0.34, wspace=0.14)

    for col, (ep_id, sc, pilot_name, rgb, snap_t, ts, fxs, fzs, taus, n_win_ep) in enumerate(ep_results):
        ax_im = fig.add_subplot(gs[0, col])
        ax_im.imshow(rgb)
        drop_txt = f"thả @{sc.drop_time_s:.2f}s" if sc.drop_time_s is not None else "không thả"
        ax_im.set_title(
            f"ep{ep_id:02d} · {sc.trajectory} · {pilot_name}\n"
            f"Tải {sc.payload_mass_kg*1000:.0f}g ({drop_txt}) · Gió giật {sc.wind_gust_peak_mps:.1f} m/s · t={snap_t:.2f}s",
            fontsize=9.5, color="#eef2f8", fontweight="bold",
        )
        ax_im.axis("off")

        ax_p = fig.add_subplot(gs[1, col], facecolor="#191f2a")
        ax_p.plot(ts, fzs, color="#f28444", lw=1.8, label="Fz (N)")
        ax_p.plot(ts, fxs, color="#4cd4a3", lw=1.3, label="Fx (N)")
        if sc.drop_time_s is not None:
            ax_p.axvline(sc.drop_time_s, color="#e74c3c", ls="--", lw=1.4, label="Thả tải")
        ax_p.axhline(0, color="#667085", lw=0.7)
        ax_p.set_title(f"Nhãn ghi được: {n_win_ep} cửa sổ (16×16 → 6)", fontsize=9.2, color="#d8e0ec")
        ax_p.set_xlabel("Thời gian (s)", fontsize=8.5)
        if col == 0:
            ax_p.set_ylabel("Lực nhiễu (N)", fontsize=8.5)
        ax_p.grid(alpha=0.2)
        ax_p.legend(loc="best", fontsize=7.5, facecolor="#11151c")

    fig.suptitle(
        "MINH HỌA QUÁ TRÌNH SINH DỮ LIỆU THẬT (seed=2026) — 3 CHUYẾN ĐẦU TRONG 45 CHUYẾN TRAIN",
        fontsize=12.5, fontweight="bold", color="#f2f5fa",
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, bbox_inches="tight", facecolor="#11151c")
    plt.close(fig)
    print(f"[GEN-PREVIEW] Saved PNG: {png_path} ({png_path.stat().st_size:,} bytes)")

    if gif_path is not None and gif_frames:
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=55, loop=0)
        print(f"[GEN-PREVIEW] Saved GIF: {gif_path} ({gif_path.stat().st_size:,} bytes, {len(gif_frames)} frames)")


def run_watch_generation(speed: float = 1.5, max_eps: int = 73) -> None:
    """Open interactive 3D MuJoCo viewer and play through the real seed=2026 dataset episodes."""
    import mujoco.viewer
    from deep_learning.generate_dataset import WINDOW_LEN, _sample_episode_config
    from simulation.controllers import GeometricSE3Controller

    rng = np.random.default_rng(2026)
    schedule = []
    ep_id = 0
    for split_name, count in (("train", 45), ("val", 8), ("test_indist", 8), ("test_ood", 12)):
        for _ in range(count):
            sc, tp = _sample_episode_config(split_name, ep_id, rng)
            schedule.append((split_name, ep_id, sc, tp))
            ep_id += 1
    schedule = schedule[:max_eps]

    env = LabQuadrotorEnv(scenario="nominal_hover", action_mode="thrust")
    total_windows = 0

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 1.1]
        viewer.cam.distance = 4.6
        viewer.cam.azimuth = 132
        viewer.cam.elevation = -20

        for split_name, ep_id, sc, tp in schedule:
            if not viewer.is_running():
                break
            env.scenario = sc
            _, state = env.reset(seed=sc.seed)
            env.traj_gen = TrajectoryGenerator(
                mode=sc.trajectory,
                center=sc.hover_pos,
                amp_xy=tp["amp_xy"],
                amp_z=tp["amp_z"],
                period_s=tp["period_s"],
            )
            state = env.get_state()
            pilot_name = "SE3+ESO" if ep_id % 2 == 0 else "SE3"
            ctrl = SE3ESOController() if ep_id % 2 == 0 else GeometricSE3Controller()
            ctrl.reset()

            drop_s = f"{sc.drop_time_s:.2f}s" if sc.drop_time_s is not None else "khong"
            print(
                f"\n=== [{split_name:11s}] ep{ep_id:02d}/72 | bay={sc.trajectory:7s} | lai={pilot_name:7s} "
                f"| tai={sc.payload_mass_kg*1000:3.0f}g | gio={sc.wind_gust_peak_mps:4.1f}m/s | tha={drop_s} ===",
                flush=True,
            )

            n_steps = int(round(sc.duration_s / DT_CTRL))
            step_sleep = DT_CTRL / max(speed, 0.1)
            for i in range(n_steps):
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                u = np.asarray(ctrl.compute_control(state, dt=DT_CTRL)["thrust"], dtype=np.float64)
                _, _, term, trunc, state = env.step(u)
                viewer.user_scn.ngeom = 0
                env.update_lab_visuals(viewer.user_scn, state, DT_CTRL)
                viewer.sync()
                if i % 50 == 0 or (sc.drop_time_s is not None and abs(i * DT_CTRL - sc.drop_time_s) < 0.011):
                    w = state["wrench_true"]
                    n_win_now = max(0, (i + 1) - WINDOW_LEN + 1)
                    st_drop = "DROPPED" if env._payload_dropped else "LOADED "
                    print(
                        f"  t={i*DT_CTRL:4.2f}s | {st_drop} | ghi={total_windows + n_win_now:5d} mau "
                        f"| F=[{w[0]:+5.2f},{w[1]:+5.2f},{w[2]:+5.2f}]N | T=[{w[3]:+5.2f},{w[4]:+5.2f},{w[5]:+5.2f}]Nm",
                        flush=True,
                    )
                if term or trunc:
                    break
                rem = step_sleep - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

            total_windows += max(0, (i + 1) - WINDOW_LEN + 1)
    env.close()
    print(f"\n[WATCH-GEN] Da dung. Tong so mau da trinh dien: {total_windows}")


def run_watch_observers(speed: float = 1.0, model_dir: str = "Model_v3") -> None:
    """Open 3D MuJoCo test bay and run Newton-Euler + MLP (V3) side-by-side with live HUD + falling payload."""
    from collections import deque
    import mujoco.viewer
    from observers import load_observer

    obs_phy = load_observer("physics", model_dir=model_dir, device="cpu")
    obs_mlp = load_observer("mlp", model_dir=model_dir, device="cpu")

    sc = ScenarioConfig(
        name="watch_observers_v3",
        trajectory="figure8",
        duration_s=12.0,
        hover_pos=(0.0, 0.0, 1.5),
        start_pos=(0.0, 0.0, 1.5),
        payload_mass_kg=0.30,
        payload_pos_m=(0.0, 0.0, -0.055),
        drop_time_s=4.0,
        post_drop_mass_kg=0.0,
        wind_enabled=True,
        wind_mean_w=(2.2, -1.2, 0.0),
        wind_gust_peak_mps=8.5,
        wind_turbulence_sigma=0.6,
        use_imu_noise=True,
        seed=99999,
    )
    env = LabQuadrotorEnv(scenario=sc, action_mode="thrust")
    _, state = env.reset(seed=sc.seed)
    env.reset_lab_visuals()
    env.traj_gen = TrajectoryGenerator(mode="figure8", center=sc.hover_pos, amp_xy=(0.75, 0.45), amp_z=0.12, period_s=6.0)
    state = env.get_state()
    ctrl = SE3ESOController(); ctrl.reset()
    buf: deque[np.ndarray] = deque(maxlen=16)

    sq_phy, sq_mlp, n_eval = 0.0, 0.0, 0
    last_phy, last_mlp = None, None
    print("\n=== CHAY TRUC TIEP NEWTON-EULER (XANH) vs MLP V3 (CAM) TRONG MUJOCO ===")
    print("Mui ten: TRANG = TRUE | XANH NGOC = Newton-Euler | CAM = MLP (seed 42)")
    print("time(s) | TAI          | Fz_TRUE  Fz_PHY   Fz_MLP  | RMSE_PHY RMSE_MLP | DANG HON", flush=True)

    step_sleep = DT_CTRL / max(speed, 0.1)
    i = 0
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.95]
        viewer.cam.distance = 4.5
        viewer.cam.azimuth = 132
        viewer.cam.elevation = -18
        while viewer.is_running():
            t0 = time.perf_counter()
            u = np.asarray(ctrl.compute_control(state, dt=DT_CTRL)["thrust"], dtype=np.float64)
            _, _, term, trunc, state = env.step(u)

            R = np.asarray(state["R"], dtype=np.float64)
            feat = np.concatenate([state["imu_acc"], state["imu_gyro"], R[:, 0], R[:, 1], state["thrust_cmd"]]).astype(np.float32)
            buf.append(feat)

            w = state["wrench_true"]
            if len(buf) == 16:
                win = np.stack(buf, axis=0)[None, :, :]
                p_phy, _ = obs_phy.predict_numpy(win)
                p_mlp, _ = obs_mlp.predict_numpy(win)
                last_phy = p_phy[0, :3].copy()
                last_mlp = p_mlp[0, :3].copy()
                sq_phy += float(np.mean((last_phy - w[:3]) ** 2))
                sq_mlp += float(np.mean((last_mlp - w[:3]) ** 2))
                n_eval += 1
                rmse_p = math.sqrt(sq_phy / n_eval)
                rmse_m = math.sqrt(sq_mlp / n_eval)
                winner = "Newton-Euler" if rmse_p < rmse_m else "MLP (V3 s42)"
            else:
                rmse_p, rmse_m, winner = 0.0, 0.0, "dang khoi dong..."

            if env._drop_vis_landed:
                pay_txt = "DA CHAM DAT"
            elif env._drop_vis_active:
                pay_txt = "DANG ROI..."
            else:
                pay_txt = "MANG 300g  "

            if n_eval > 0 and (i % 25 == 0 or abs(i * DT_CTRL - 4.0) < 0.011):
                print(
                    f" {i*DT_CTRL:5.2f}s | {pay_txt:12s} | {w[2]:+7.2f} {last_phy[2]:+7.2f} {last_mlp[2]:+7.2f} "
                    f"| {rmse_p:8.4f} {rmse_m:8.4f} | {winner}",
                    flush=True,
                )

            viewer.user_scn.ngeom = 0
            env.update_lab_visuals(viewer.user_scn, state, DT_CTRL, f_phy=last_phy, f_mlp=last_mlp)

            # Native in-window scoreboard so viewer immediately sees which model is running & winning
            fz_p = f"{last_phy[2]:+6.2f} N" if last_phy is not None else "  --  "
            fz_m = f"{last_mlp[2]:+6.2f} N" if last_mlp is not None else "  --  "
            w_spd = float(np.linalg.norm(state.get("wind_w", np.zeros(3))))
            viewer.set_texts([
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    "SO SANH TRUC TIEP (CAD V3)\nTRUE (Trang)\nNewton-Euler (Xanh ngoc)\nMLP V3 s42 (Cam)\n\nDANG TOT HON (RMSE F)",
                    f"t = {i*DT_CTRL:4.2f} s\nFz = {w[2]:+6.2f} N\nFz = {fz_p} | RMSE {rmse_p:.3f} N\nFz = {fz_m} | RMSE {rmse_m:.3f} N\n\n>> {winner} <<",
                ),
                (
                    mujoco.mjtFontScale.mjFONTSCALE_100,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "Trang thai tai\nGio hien tai\nGhi chu",
                    f"{pay_txt.strip()}\n{w_spd:.1f} m/s\nCuc tai roi & canh phong thu la trang tri (contype=0)",
                ),
            ])
            viewer.sync()
            i += 1
            if term or trunc:
                print(f"\n=== KET QUA CHUYEN BAY (12 s): Newton-Euler RMSE_F={rmse_p:.4f} N vs MLP RMSE_F={rmse_m:.4f} N => THANG: {winner} ===\n", flush=True)
                _, state = env.reset(seed=sc.seed)
                env.reset_lab_visuals()
                env.traj_gen = TrajectoryGenerator(mode="figure8", center=sc.hover_pos, amp_xy=(0.75, 0.45), amp_z=0.12, period_s=6.0)
                state = env.get_state()
                ctrl.reset()
                buf.clear()
                sq_phy = sq_mlp = 0.0
                n_eval = 0
                last_phy = last_mlp = None
                i = 0
            rem = step_sleep - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
    env.close()


def render_compare_preview(png_path: Path, gif_path: Path | None = None, model_dir: str = "Model_v3") -> None:
    """Render 4-panel showcase with falling payload box, 3 color-coded arrows, and model RMSE scoreboard."""
    from collections import deque
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    from observers import load_observer

    obs_phy = load_observer("physics", model_dir=model_dir, device="cpu")
    obs_mlp = load_observer("mlp", model_dir=model_dir, device="cpu")

    sc = ScenarioConfig(
        name="compare_drop_v3",
        trajectory="figure8",
        duration_s=6.0,
        hover_pos=(0.0, 0.0, 1.5),
        start_pos=(0.0, 0.0, 1.5),
        payload_mass_kg=0.30,
        payload_pos_m=(0.0, 0.0, -0.055),
        drop_time_s=2.5,
        post_drop_mass_kg=0.0,
        wind_enabled=True,
        wind_mean_w=(2.2, -1.2, 0.0),
        wind_gust_peak_mps=8.5,
        wind_turbulence_sigma=0.6,
        use_imu_noise=True,
        seed=99999,
    )
    env = LabQuadrotorEnv(scenario=sc, action_mode="thrust")
    _, state = env.reset(seed=sc.seed)
    env.reset_lab_visuals()
    env.traj_gen = TrajectoryGenerator(mode="figure8", center=sc.hover_pos, amp_xy=(0.75, 0.45), amp_z=0.12, period_s=6.0)
    state = env.get_state()
    ctrl = SE3ESOController(); ctrl.reset()
    buf: deque[np.ndarray] = deque(maxlen=16)

    r_hero = mujoco.Renderer(env.model, height=440, width=680)
    shots = {}
    gif_frames = []
    sq_p = sq_m = 0.0
    n_eval = 0
    ts, y_t, y_p, y_m = [], [], [], []
    snap_ids = (200, 272, 315, 420)  # loaded, mid-fall, just landed, flying after landing

    for i in range(int(round(sc.duration_s / DT_CTRL))):
        u = np.asarray(ctrl.compute_control(state, dt=DT_CTRL)["thrust"], dtype=np.float64)
        _, _, term, trunc, state = env.step(u)
        R = np.asarray(state["R"], dtype=np.float64)
        buf.append(np.concatenate([state["imu_acc"], state["imu_gyro"], R[:, 0], R[:, 1], state["thrust_cmd"]]).astype(np.float32))
        w = state["wrench_true"]
        lp = lm = None
        if len(buf) == 16:
            win = np.stack(buf, axis=0)[None, :, :]
            pp, _ = obs_phy.predict_numpy(win); pm, _ = obs_mlp.predict_numpy(win)
            lp, lm = pp[0, :3].copy(), pm[0, :3].copy()
            sq_p += float(np.mean((lp - w[:3]) ** 2)); sq_m += float(np.mean((lm - w[:3]) ** 2))
            n_eval += 1
            ts.append(i * DT_CTRL); y_t.append(float(w[2])); y_p.append(float(lp[2])); y_m.append(float(lm[2]))

        if i in snap_ids or (gif_path is not None and i % 4 == 0):
            r_hero.update_scene(env.data, camera="lab_hero_cam")
            env.update_lab_visuals(r_hero.scene, state, DT_CTRL, f_phy=lp, f_mlp=lm)
            rgb = r_hero.render().copy()
            rp = math.sqrt(sq_p / n_eval) if n_eval else 0.0
            rm = math.sqrt(sq_m / n_eval) if n_eval else 0.0
            win_name = "Newton-Euler" if rp < rm else "MLP V3 s42"
            if i in snap_ids:
                shots[i] = (i * DT_CTRL, rgb, rp, rm, win_name, env._drop_vis_active, env._drop_vis_landed, w[2], lp[2] if lp is not None else 0.0, lm[2] if lm is not None else 0.0)
            if gif_path is not None and i % 4 == 0:
                im = Image.fromarray(rgb)
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, 680, 44], fill=(12, 16, 22))
                st_txt = "DA CHAM DAT" if env._drop_vis_landed else ("DANG ROI!" if env._drop_vis_active else "MANG 300g")
                d.text((10, 6), f"t={i*DT_CTRL:4.2f}s | {st_txt:11s} | TRANG=TRUE | XANH=PHY ({rp:.3f}N) | CAM=MLP ({rm:.3f}N)", fill=(235, 240, 248))
                d.text((10, 24), f"DANG TOT HON (RMSE F): {win_name}  |  Fz: T={w[2]:+.2f}  PHY={lp[2] if lp is not None else 0:+.2f}  MLP={lm[2] if lm is not None else 0:+.2f}", fill=(248, 206, 112))
                gif_frames.append(im)
        else:
            env._step_falling_payload_visual(DT_CTRL)
            env.update_lab_visuals(r_hero.scene, state, 0.0, f_phy=lp, f_mlp=lm)
        if term or trunc:
            break
    env.close()

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(14.5, 9.2), dpi=130, facecolor="#11151c")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.8], hspace=0.30, wspace=0.10)
    labels = {
        200: "1. Đang mang 300g (t = 2.00 s)",
        272: "2. Vừa thả — CỤC TẢI ĐANG RƠI (t = 2.72 s)",
        315: "3. Vừa chạm đất trên bãi H (t = 3.15 s)",
        420: "4. Bay tiếp sau khi rơi (t = 4.20 s)",
    }
    for idx, sid in enumerate(snap_ids):
        t, rgb, rp, rm, win_name, act, lnd, ft, fp, fm = shots[sid]
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        ax.imshow(rgb)
        ax.set_title(
            f"{labels[sid]}\nNewton-Euler={rp:.3f} N vs MLP={rm:.3f} N → Hơn: {win_name}",
            fontsize=9.6, color="#eef2f8", fontweight="bold",
        )
        ax.axis("off")

    ax_c = fig.add_subplot(gs[2, :], facecolor="#191f2a")
    ax_c.plot(ts, y_t, color="#f4f6fa", lw=2.2, label="TRUE (MuJoCo) — mũi tên TRẮNG")
    ax_c.plot(ts, y_p, color="#2ed6fa", lw=1.6, label=f"Newton-Euler — mũi tên XANH NGỌC (RMSE_F={math.sqrt(sq_p/n_eval):.3f} N)")
    ax_c.plot(ts, y_m, color="#ff8524", lw=1.7, ls="--", label=f"MLP V3 s42 — mũi tên CAM (RMSE_F={math.sqrt(sq_m/n_eval):.3f} N)")
    ax_c.axvline(2.5, color="#e74c3c", ls=":", lw=1.6, label="Thời điểm thả tải (t = 2.50 s)")
    ax_c.set_xlabel("Thời gian (s)"); ax_c.set_ylabel("Lực dọc Fz (N)")
    ax_c.set_title("Đường bám lực dọc Fz trực tuyến (seed mới 99999)", fontsize=10.5, fontweight="bold")
    ax_c.grid(alpha=0.22); ax_c.legend(ncol=2, fontsize=8.5, facecolor="#11151c")

    fig.suptitle(
        f"SO SÁNH TRỰC TIẾP TRONG PHÒNG THỬ — CỤC TẢI RƠI THẬT + 3 MŨI TÊN LỰC (THẮNG: {'Newton-Euler' if sq_p < sq_m else 'MLP V3'})",
        fontsize=12.5, fontweight="bold", color="#f2f5fa",
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, bbox_inches="tight", facecolor="#11151c")
    plt.close(fig)
    print(f"[COMPARE] Saved PNG={png_path} ({png_path.stat().st_size:,} B) | PHY={math.sqrt(sq_p/n_eval):.4f} N | MLP={math.sqrt(sq_m/n_eval):.4f} N")
    if gif_path is not None and gif_frames:
        gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=40, loop=0)
        print(f"[COMPARE] Saved GIF={gif_path} ({gif_path.stat().st_size:,} B, {len(gif_frames)} frames)")


def main() -> None:
    p = argparse.ArgumentParser(description="Visual-only Indoor UAV Test Bay for CAD V3")
    p.add_argument("--verify", action="store_true", help="Verify zero physics change vs base QuadrotorCADEnv")
    p.add_argument("--preview", type=Path, default=None, help="Save 2x2 preview PNG")
    p.add_argument("--gif", type=Path, default=None, help="Save animation GIF")
    p.add_argument("--gen-preview", type=Path, default=None, help="Save 3-episode dataset generation montage PNG")
    p.add_argument("--gen-gif", type=Path, default=None, help="Save 3-episode dataset generation GIF")
    p.add_argument("--watch-gen", action="store_true", help="Watch all 73 real seed=2026 episodes fly live in 3D")
    p.add_argument("--watch-observers", action="store_true", help="Watch Newton-Euler vs MLP (V3) run live in 3D")
    p.add_argument("--compare-preview", type=Path, default=None, help="Save falling-payload comparison PNG")
    p.add_argument("--compare-gif", type=Path, default=None, help="Save falling-payload comparison GIF")
    p.add_argument("--model-dir", type=str, default="Model_v3", help="Checkpoint dir for --watch-observers")
    p.add_argument("--speed", type=float, default=1.5, help="Playback speed multiplier")
    p.add_argument("--max-eps", type=int, default=73, help="Max episodes to show in --watch-gen")
    args = p.parse_args()
    if args.verify:
        verify_zero_physics_diff()
    if args.preview is not None:
        render_preview(args.preview, args.gif)
    if args.gen_preview is not None:
        render_gen_preview(args.gen_preview, args.gen_gif)
    if args.compare_preview is not None:
        render_compare_preview(args.compare_preview, args.compare_gif, model_dir=args.model_dir)
    if args.watch_gen:
        run_watch_generation(speed=args.speed, max_eps=args.max_eps)
    if args.watch_observers:
        run_watch_observers(speed=args.speed, model_dir=args.model_dir)
    if not any((args.verify, args.preview, args.gen_preview, args.compare_preview, args.watch_gen, args.watch_observers)):
        run_interactive()


if __name__ == "__main__":
    main()
