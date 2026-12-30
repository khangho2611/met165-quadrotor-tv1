"""MuJoCo 6-DoF Quadrotor Simulation Environment backed by SolidWorks CAD MJCF."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .config import (
    B_ALLOC,
    CAD_OUTPUT_DIR,
    CAD_XML_PATH,
    DRY_COM_M,
    DRY_INERTIA_3X3,
    DRY_MASS_KG,
    DT_CTRL,
    DT_SIM,
    GRAVITY,
    K_F,
    K_M,
    MOTOR_SPIN_SIGNS,
    SCENARIOS,
    SUBSTEPS,
    T_MAX,
    T_MIN,
    ScenarioConfig,
)
from .disturbances import IMUNoiseModel, WindDisturbanceModel
from .trajectories import TrajectoryGenerator

# Reference CAD payload dimensions (80 x 60 x 50 mm) for proportional box inertia
_PAYLOAD_DIMS_M = (0.080, 0.060, 0.050)


def compute_steiner_composite_inertia(
    m1: float,
    com1: np.ndarray | Tuple[float, float, float] | list[float],
    J1: np.ndarray,
    m2: float,
    com2: np.ndarray | Tuple[float, float, float] | list[float],
    J2: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Combine two rigid bodies via Steiner's parallel axis theorem in a shared frame.

    Parameters
    ----------
    m1, com1, J1 : Mass [kg], CoM [m], and 3x3 inertia tensor about com1 [kg*m^2].
    m2, com2, J2 : Mass [kg], CoM [m], and 3x3 inertia tensor about com2 [kg*m^2].

    Returns
    -------
    m_total : Total composite mass [kg].
    com_total : Composite center of mass [m].
    J_total : Symmetric 3x3 inertia tensor about com_total [kg*m^2].
    """
    m1_f = float(m1)
    m2_f = float(m2)
    m_total = m1_f + m2_f
    if m_total <= 0.0:
        raise ValueError(f"Composite mass must be positive, got {m_total}")

    c1 = np.asarray(com1, dtype=np.float64).reshape(3)
    c2 = np.asarray(com2, dtype=np.float64).reshape(3)
    j1 = np.asarray(J1, dtype=np.float64).reshape(3, 3)
    j2 = np.asarray(J2, dtype=np.float64).reshape(3, 3)

    com_total = (m1_f * c1 + m2_f * c2) / m_total

    def _shift_inertia(m: float, c: np.ndarray, j: np.ndarray) -> np.ndarray:
        if m <= 0.0:
            return np.zeros((3, 3), dtype=np.float64)
        r = c - com_total
        return j + m * (float(np.dot(r, r)) * np.eye(3, dtype=np.float64) - np.outer(r, r))

    j_total = _shift_inertia(m1_f, c1, j1) + _shift_inertia(m2_f, c2, j2)
    j_total = 0.5 * (j_total + j_total.T)
    return m_total, com_total, j_total


def _payload_box_inertia(mass_kg: float) -> np.ndarray:
    """Compute diagonal 3x3 inertia tensor of the 80x60x50 mm payload box."""
    if mass_kg <= 1e-9:
        return np.zeros((3, 3), dtype=np.float64)
    a, b, c = _PAYLOAD_DIMS_M
    ixx = mass_kg * (b * b + c * c) / 12.0
    iyy = mass_kg * (a * a + c * c) / 12.0
    izz = mass_kg * (a * a + b * b) / 12.0
    return np.diag([ixx, iyy, izz]).astype(np.float64)


def build_runtime_mjcf_xml(
    cad_xml_path: str | None = None,
    stl_dir: str | None = None,
) -> str:
    """Build a complete runnable MJCF XML string from read-only SolidWorks CAD export.

    Resolves absolute STL meshdir, adds skybox/ground textures, floor plane, lighting,
    and tracking cameras without modifying the source CAD XML file.
    """
    src_xml = CAD_XML_PATH if cad_xml_path is None else cad_xml_path
    mesh_dir = (CAD_OUTPUT_DIR / "stl").resolve().as_posix() if stl_dir is None else stl_dir

    tree = ET.parse(src_xml)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("angle", "radian")
    compiler.set("meshdir", mesh_dir)
    compiler.set("inertiafromgeom", "false")
    compiler.set("balanceinertia", "true")

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", f"{DT_SIM:.6f}")
    option.set("gravity", f"0 0 -{GRAVITY:.2f}")
    option.set("integrator", "RK4")

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    if visual.find("global") is None:
        ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    if visual.find("headlight") is None:
        ET.SubElement(
            visual,
            "headlight",
            diffuse="0.58 0.58 0.60",
            ambient="0.30 0.31 0.34",
            specular="0.22 0.22 0.24",
        )
    if visual.find("rgba") is None:
        ET.SubElement(visual, "rgba", haze="0.13 0.16 0.22 1")
    if visual.find("quality") is None:
        ET.SubElement(visual, "quality", shadowsize="2048")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    # Use NoProps dry mesh + separate visual spinning propellers when exported
    from pathlib import Path as _Path
    _mesh_root = _Path(mesh_dir)
    _use_spin_props = (_mesh_root / "Quadrotor_Frame_354_NoProps.STL").exists() and (_mesh_root / "17_propeller_7in.STL").exists()
    if _use_spin_props:
        for mesh_elem in asset.findall("mesh"):
            if mesh_elem.attrib.get("name") == "frame_body":
                mesh_elem.set("file", "Quadrotor_Frame_354_NoProps.STL")
        if asset.find("mesh[@name='prop_7in']") is None:
            ET.SubElement(asset, "mesh", name="prop_7in", file="17_propeller_7in.STL", scale="0.001 0.001 0.001")
    for mesh_elem in asset.findall("mesh"):
        if "scale" not in mesh_elem.attrib:
            mesh_elem.set("scale", "0.001 0.001 0.001")
    if asset.find("texture[@name='skybox']") is None:
        ET.SubElement(
            asset,
            "texture",
            name="skybox",
            type="skybox",
            builtin="gradient",
            rgb1="0.16 0.20 0.27",
            rgb2="0.08 0.10 0.14",
            width="512",
            height="512",
        )
    if asset.find("texture[@name='grid_tex']") is None:
        ET.SubElement(
            asset,
            "texture",
            name="grid_tex",
            type="2d",
            builtin="checker",
            rgb1="0.22 0.25 0.30",
            rgb2="0.16 0.19 0.24",
            width="512",
            height="512",
            mark="edge",
            markrgb="0.33 0.39 0.48",
        )
    if asset.find("material[@name='ground_mat']") is None:
        ET.SubElement(
            asset,
            "material",
            name="ground_mat",
            texture="grid_tex",
            texrepeat="16 16",
            texuniform="true",
            reflectance="0.05",
        )

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("CAD MJCF XML is missing <worldbody>")

    if worldbody.find("geom[@name='ground_plane']") is None:
        floor = ET.Element(
            "geom",
            name="ground_plane",
            type="plane",
            pos="0 0 0",
            size="15 15 0.1",
            material="ground_mat",
            condim="3",
            friction="0.8 0.01 0.001",
        )
        worldbody.insert(0, floor)

    if worldbody.find("light[@name='fill_light']") is None:
        ET.SubElement(
            worldbody,
            "light",
            name="fill_light",
            pos="2 -2 4",
            dir="-0.4 0.4 -0.8",
            diffuse="0.6 0.6 0.6",
            directional="true",
        )

    base_body = worldbody.find("body[@name='base_link']")
    if base_body is not None:
        col_geom = base_body.find("geom[@name='frame_collision']")
        if col_geom is not None:
            col_geom.set("rgba", "0.2 0.2 0.2 0.0")
        frame_vis = base_body.find("geom[@name='frame_visual']")
        if frame_vis is not None:
            frame_vis.set("rgba", "0.52 0.57 0.64 1")
        if _use_spin_props:
            for i in range(4):
                site = base_body.find(f"site[@name='motor_{i}']")
                if site is None or base_body.find(f"geom[@name='prop_visual_{i}']") is not None:
                    continue
                sx, sy, _ = [float(v) for v in site.attrib["pos"].split()]
                prop_color = "0.22 0.62 0.92 1" if i in (2, 3) else "0.90 0.34 0.24 1"
                disc_color = "0.35 0.68 0.95 0.14" if i in (2, 3) else "0.95 0.45 0.32 0.14"
                ET.SubElement(
                    base_body,
                    "geom",
                    name=f"prop_visual_{i}",
                    type="mesh",
                    mesh="prop_7in",
                    pos=f"{sx:.4f} {sy:.4f} 0.0240",
                    rgba=prop_color,
                    contype="0",
                    conaffinity="0",
                )
                ET.SubElement(
                    base_body,
                    "geom",
                    name=f"prop_disc_{i}",
                    type="cylinder",
                    pos=f"{sx:.4f} {sy:.4f} 0.0270",
                    size="0.0889 0.0008",
                    rgba=disc_color,
                    contype="0",
                    conaffinity="0",
                )
        if base_body.find("camera[@name='track_cam']") is None:
            ET.SubElement(
                base_body,
                "camera",
                name="track_cam",
                mode="trackcom",
                pos="0.50 -0.54 0.36",
                xyaxes="0.735 0.678 0.0 -0.278 0.301 0.912",
            )

    if worldbody.find("camera[@name='overview_cam']") is None:
        ET.SubElement(
            worldbody,
            "camera",
            name="overview_cam",
            mode="targetbody",
            target="base_link",
            pos="0.75 -0.82 2.05",
        )

    return ET.tostring(root, encoding="unicode")


class QuadrotorCADEnv(gym.Env):
    """6-DoF SolidWorks CAD MuJoCo environment with wind, motor lag, IMU noise & payload drop."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        scenario: str | ScenarioConfig = "nominal_hover",
        action_mode: str = "thrust",
        base_controller: Any | None = None,
        residual_scale_n: float = 3.5,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(scenario, str):
            if scenario not in SCENARIOS:
                raise ValueError(f"Unknown scenario '{scenario}'. Available: {list(SCENARIOS.keys())}")
            self.scenario = SCENARIOS[scenario]
        else:
            self.scenario = scenario

        if action_mode not in ("thrust", "residual"):
            raise ValueError(f"action_mode must be 'thrust' or 'residual', got '{action_mode}'")
        self.action_mode = action_mode
        self.residual_scale_n = float(residual_scale_n)
        self.render_mode = render_mode

        if self.action_mode == "residual" and base_controller is None:
            from .controllers import GeometricSE3Controller

            self.base_controller = GeometricSE3Controller()
        else:
            self.base_controller = base_controller

        self._mjcf_xml = build_runtime_mjcf_xml()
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
        # Preserve MuJoCo's compiled mesh-alignment quaternion so spinning stays horizontal in XY
        self._prop_base_quats = [
            self.model.geom_quat[gid].copy() if gid >= 0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            for gid in self._prop_gids
        ]
        self._prop_angles = np.array([0.26, 0.79, 1.31, 1.83], dtype=np.float64)

        self.traj_gen = TrajectoryGenerator(
            mode=self.scenario.trajectory,
            center=self.scenario.hover_pos,
        )
        self.wind_model = WindDisturbanceModel(
            enabled=self.scenario.wind_enabled,
            mean_wind_w=self.scenario.wind_mean_w,
            gust_peak_mps=self.scenario.wind_gust_peak_mps,
            turbulence_sigma=self.scenario.wind_turbulence_sigma,
            gust_rate_hz=self.scenario.gust_rate_hz,
            seed=self.scenario.seed,
        )
        self.imu_model = IMUNoiseModel(
            enabled=self.scenario.use_imu_noise,
            seed=self.scenario.seed + 1000,
        )

        # Observation: [pos_err(3), vel_err(3), R_col12(6), omega_B(3), acc_B(3), thrust_prev(4)] = 22D
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(22,), dtype=np.float32)
        if self.action_mode == "thrust":
            self.action_space = spaces.Box(
                low=np.full(4, T_MIN, dtype=np.float32),
                high=np.full(4, T_MAX, dtype=np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=-np.ones(4, dtype=np.float32),
                high=np.ones(4, dtype=np.float32),
                dtype=np.float32,
            )

        self._renderer: mujoco.Renderer | None = None
        self._renderer_size: Tuple[int, int] = (0, 0)

        self._step_count = 0
        self._payload_dropped = False
        self._current_payload_mass = float(self.scenario.payload_mass_kg)
        self._current_payload_pos = np.asarray(self.scenario.payload_pos_m, dtype=np.float64)
        self._current_total_mass = DRY_MASS_KG
        self._current_com_b = DRY_COM_M.copy()
        self._current_inertia_b = DRY_INERTIA_3X3.copy()

        self._thrust_cmd = np.full(4, DRY_MASS_KG * GRAVITY / 4.0, dtype=np.float64)
        self._thrust_actual = self._thrust_cmd.copy()
        self._rotor_omegas = np.sqrt(np.maximum(self._thrust_actual, 0.0) / K_F)

        self._last_wind_w = np.zeros(3, dtype=np.float64)
        self._last_aero_force_w = np.zeros(3, dtype=np.float64)
        self._last_aero_torque_b = np.zeros(3, dtype=np.float64)
        self._last_inflow_scale = 1.0
        self._last_imu_acc = np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
        self._last_imu_gyro = np.zeros(3, dtype=np.float64)
        self._last_wrench_true = np.zeros(6, dtype=np.float64)

        self.reset(seed=self.scenario.seed)

    def _apply_payload_config(
        self,
        mass_kg: float,
        pos_m: Tuple[float, float, float] | np.ndarray,
        preserve_state: bool = True,
    ) -> None:
        """Update payload body mass, CoM offset, inertia, and visibility safely."""
        m_p = max(float(mass_kg), 0.0)
        p_pos = np.asarray(pos_m, dtype=np.float64).reshape(3)
        j_p = _payload_box_inertia(m_p)

        self.model.body_mass[self._payload_bid] = m_p
        self.model.body_pos[self._payload_bid] = p_pos
        self.model.body_inertia[self._payload_bid] = np.diag(j_p)
        # Reset body_iquat to identity because MuJoCo sorts compiled principal axes
        self.model.body_iquat[self._payload_bid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if self._payload_gid >= 0:
            active = m_p > 1e-6
            self.model.geom_rgba[self._payload_gid] = np.array([0.85, 0.32, 0.12, 1.0 if active else 0.0], dtype=np.float32)
            self.model.geom_contype[self._payload_gid] = 1 if active else 0
            self.model.geom_conaffinity[self._payload_gid] = 1 if active else 0

        if preserve_state:
            qpos_bak = self.data.qpos.copy()
            qvel_bak = self.data.qvel.copy()
            t_bak = float(self.data.time)
            mujoco.mj_setConst(self.model, self.data)
            self.data.qpos[:] = qpos_bak
            self.data.qvel[:] = qvel_bak
            self.data.time = t_bak
        else:
            mujoco.mj_setConst(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)

        self._current_payload_mass = m_p
        self._current_payload_pos = p_pos.copy()
        m_tot, com_tot, j_tot = compute_steiner_composite_inertia(
            DRY_MASS_KG, DRY_COM_M, DRY_INERTIA_3X3, m_p, p_pos, j_p
        )
        self._current_total_mass = m_tot
        self._current_com_b = com_tot
        self._current_inertia_b = j_tot

    def _update_prop_visuals(self, dt: float) -> None:
        """Rotate visual-only propeller meshes (zero effect on physics/inertia/DOFs)."""
        for i, gid in enumerate(self._prop_gids):
            if gid < 0:
                continue
            # Visual speed proportional to rotor RPM (scaled to keep crisp rotation without harsh strobing)
            vis_omega = 0.06 * float(self._rotor_omegas[i])
            self._prop_angles[i] = (self._prop_angles[i] + float(MOTOR_SPIN_SIGNS[i]) * vis_omega * dt) % (2.0 * math.pi)
            half = 0.5 * float(self._prop_angles[i])
            q_spin = np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)
            q_out = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_out, q_spin, self._prop_base_quats[i])
            self.model.geom_quat[gid] = q_out

    def _compute_wrench_and_imu(self, thrust_cmd: np.ndarray, corrupt_imu: bool = True) -> None:
        """Compute exact 6-DoF disturbance wrench relative to dry nominal (m0, J0) & IMU reading."""
        R = self.data.xmat[self._base_bid].reshape(3, 3).copy()
        a_base_w = self.data.qacc[0:3].copy()
        omega_b = self.data.qvel[3:6].copy()
        alpha_b = self.data.qacc[3:6].copy()
        g_vec = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)

        specific_force_b = R.T @ (a_base_w - g_vec)
        if corrupt_imu:
            self._last_imu_acc, self._last_imu_gyro = self.imu_model.corrupt(
                specific_force_b, omega_b, DT_CTRL
            )
        else:
            self._last_imu_acc = specific_force_b.copy()
            self._last_imu_gyro = omega_b.copy()

        a_com0_w = a_base_w + R @ (
            np.cross(alpha_b, DRY_COM_M) + np.cross(omega_b, np.cross(omega_b, DRY_COM_M))
        )
        w_cmd = B_ALLOC @ thrust_cmd
        f_nom_w = R @ np.array([0.0, 0.0, w_cmd[0]], dtype=np.float64)
        tau_nom_c0_b = w_cmd[1:4] + np.cross(
            -DRY_COM_M, np.array([0.0, 0.0, w_cmd[0]], dtype=np.float64)
        )

        f_dist_w = DRY_MASS_KG * (a_com0_w - g_vec) - f_nom_w
        tau_dist_b = (
            DRY_INERTIA_3X3 @ alpha_b + np.cross(omega_b, DRY_INERTIA_3X3 @ omega_b) - tau_nom_c0_b
        )
        self._last_wrench_true = np.concatenate([f_dist_w, tau_dist_b])

    def _apply_wrenches(self, thrust_eff: np.ndarray, aero_force_w: np.ndarray, aero_torque_b: np.ndarray) -> None:
        """Apply 4 motor thrusts and off-center wind wrench via mujoco.mj_applyFT."""
        self.data.qfrc_applied[:] = 0.0
        R = self.data.xmat[self._base_bid].reshape(3, 3)

        for i in range(4):
            f_m_w = R @ np.array([0.0, 0.0, float(thrust_eff[i])], dtype=np.float64)
            tau_m_w = R @ np.array([0.0, 0.0, MOTOR_SPIN_SIGNS[i] * K_M * float(thrust_eff[i])], dtype=np.float64)
            mujoco.mj_applyFT(
                self.model,
                self.data,
                f_m_w,
                tau_m_w,
                self.data.site_xpos[self._motor_sids[i]],
                self._base_bid,
                self.data.qfrc_applied,
            )

        if np.any(aero_force_w != 0.0) or np.any(aero_torque_b != 0.0):
            r_cp_b = self.wind_model.r_cp_body
            p_cp_w = self.data.xpos[self._base_bid] + R @ r_cp_b
            # WindDisturbanceModel.torque_b already includes r_cp x f_aero_b; subtract to avoid double-counting.
            f_aero_b = R.T @ aero_force_w
            tau_flap_b = aero_torque_b - np.cross(r_cp_b, f_aero_b)
            mujoco.mj_applyFT(
                self.model,
                self.data,
                aero_force_w,
                R @ tau_flap_b,
                p_cp_w,
                self._base_bid,
                self.data.qfrc_applied,
            )

    def _get_obs(self) -> np.ndarray:
        state = self.get_state()
        ref = state["ref"]
        pos_err = state["pos"] - ref["pos"]
        vel_err = state["vel"] - ref["vel"]
        R = state["R"]
        r_col12 = np.concatenate([R[:, 0], R[:, 1]])
        obs = np.concatenate(
            [
                pos_err,
                vel_err,
                r_col12,
                self._last_imu_gyro,
                self._last_imu_acc,
                self._thrust_cmd,
            ]
        )
        return obs.astype(np.float32)

    def get_state(self) -> Dict[str, Any]:
        """Return full physical, reference, IMU, and ground-truth disturbance state."""
        pos = self.data.qpos[0:3].copy()
        quat = self.data.qpos[3:7].copy()
        vel = self.data.qvel[0:3].copy()
        omega = self.data.qvel[3:6].copy()
        R = self.data.xmat[self._base_bid].reshape(3, 3).copy()
        ref = self.traj_gen.sample(float(self.data.time))
        pos_err = float(np.linalg.norm(pos - ref["pos"]))
        tilt_deg = float(math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))))
        return {
            "t": float(self.data.time),
            "step": int(self._step_count),
            "pos": pos,
            "vel": vel,
            "quat": quat,
            "R": R,
            "omega": omega,
            "acc_w": self.data.qacc[0:3].copy(),
            "alpha_b": self.data.qacc[3:6].copy(),
            "imu_acc": self._last_imu_acc.copy(),
            "imu_gyro": self._last_imu_gyro.copy(),
            "thrust_cmd": self._thrust_cmd.copy(),
            "thrust_actual": self._thrust_actual.copy(),
            "rotor_omegas": self._rotor_omegas.copy(),
            "ref": ref,
            "pos_err": pos_err,
            "tilt_deg": tilt_deg,
            "mass_true": float(self._current_total_mass),
            "com_true_b": self._current_com_b.copy(),
            "inertia_true_b": self._current_inertia_b.copy(),
            "payload_mass": float(self._current_payload_mass),
            "payload_dropped": bool(self._payload_dropped),
            "wind_w": self._last_wind_w.copy(),
            "aero_force_w": self._last_aero_force_w.copy(),
            "aero_torque_b": self._last_aero_torque_b.copy(),
            "inflow_scale": float(self._last_inflow_scale),
            "wrench_true": self._last_wrench_true.copy(),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        eff_seed = self.scenario.seed if seed is None else int(seed)

        self.wind_model.enabled = self.scenario.wind_enabled
        self.wind_model.mean_wind_w = np.asarray(self.scenario.wind_mean_w, dtype=np.float64)
        self.wind_model.gust_peak_mps = float(self.scenario.wind_gust_peak_mps)
        self.wind_model.sigma = float(self.scenario.wind_turbulence_sigma)
        self.wind_model.gust_rate_hz = float(self.scenario.gust_rate_hz)
        self.wind_model.reset(seed=eff_seed)
        self.imu_model.enabled = self.scenario.use_imu_noise
        self.imu_model.reset(seed=eff_seed + 1000)

        self.traj_gen = TrajectoryGenerator(
            mode=self.scenario.trajectory,
            center=self.scenario.hover_pos,
        )
        if self.base_controller is not None and hasattr(self.base_controller, "reset"):
            self.base_controller.reset()

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = np.asarray(self.scenario.start_pos, dtype=np.float64)
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.data.qvel[:] = 0.0
        self.data.time = 0.0
        self.data.qfrc_applied[:] = 0.0

        self._step_count = 0
        self._payload_dropped = False
        self._apply_payload_config(
            self.scenario.payload_mass_kg,
            self.scenario.payload_pos_m,
            preserve_state=True,
        )

        # Initialize hover equilibrium thrust matching nominal dry or true initial hover
        hover_each = np.clip(DRY_MASS_KG * GRAVITY / 4.0, T_MIN, T_MAX)
        self._thrust_cmd = np.full(4, hover_each, dtype=np.float64)
        self._thrust_actual = np.full(4, self._current_total_mass * GRAVITY / 4.0, dtype=np.float64)
        self._rotor_omegas = np.sqrt(np.maximum(self._thrust_actual, 0.0) / K_F)
        self._update_prop_visuals(0.0)

        self._last_wind_w = np.zeros(3, dtype=np.float64)
        self._last_aero_force_w = np.zeros(3, dtype=np.float64)
        self._last_aero_torque_b = np.zeros(3, dtype=np.float64)
        self._last_inflow_scale = 1.0

        self._apply_wrenches(self._thrust_actual, self._last_aero_force_w, self._last_aero_torque_b)
        mujoco.mj_forward(self.model, self.data)
        self._compute_wrench_and_imu(self._thrust_cmd, corrupt_imu=False)

        state = self.get_state()
        return self._get_obs(), state

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64).reshape(4)
        if self.action_mode == "thrust":
            thrust_cmd = np.clip(act, T_MIN, T_MAX)
        else:
            pre_state = self.get_state()
            base_out = self.base_controller.compute_control(pre_state)
            base_thrust = np.asarray(base_out["thrust"], dtype=np.float64)
            residual = np.clip(act, -1.0, 1.0) * self.residual_scale_n
            thrust_cmd = np.clip(base_thrust + residual, T_MIN, T_MAX)

        self._thrust_cmd = thrust_cmd.copy()

        # Check scheduled mid-flight payload drop or shift
        if (
            self.scenario.drop_time_s is not None
            and not self._payload_dropped
            and float(self.data.time) >= float(self.scenario.drop_time_s) - 1e-9
        ):
            self._apply_payload_config(
                self.scenario.post_drop_mass_kg,
                self.scenario.post_drop_pos_m,
                preserve_state=True,
            )
            self._payload_dropped = True

        alpha_m = 1.0 - math.exp(-DT_SIM / max(float(self.scenario.tau_m), 1e-4))
        last_thrust_eff = self._thrust_actual.copy()
        for _ in range(SUBSTEPS):
            self._thrust_actual += alpha_m * (thrust_cmd - self._thrust_actual)
            self._rotor_omegas = np.sqrt(np.maximum(self._thrust_actual, 0.0) / K_F)

            R_sub = self.data.xmat[self._base_bid].reshape(3, 3).copy()
            pos_sub = self.data.qpos[0:3].copy()
            vel_sub = self.data.qvel[0:3].copy()
            aero = self.wind_model.step(
                float(self.data.time),
                DT_SIM,
                pos_sub,
                vel_sub,
                R_sub,
                self._rotor_omegas,
            )
            inflow_scale = float(aero["inflow_scale"])
            aero_force_w = np.asarray(aero["force_w"], dtype=np.float64)
            aero_torque_b = np.asarray(aero["torque_b"], dtype=np.float64)
            thrust_eff = np.clip(self._thrust_actual * inflow_scale, 0.0, 1.35 * T_MAX)

            self._apply_wrenches(thrust_eff, aero_force_w, aero_torque_b)
            mujoco.mj_step(self.model, self.data)

            last_thrust_eff = thrust_eff
            self._last_wind_w = np.asarray(aero["wind_w"], dtype=np.float64)
            self._last_aero_force_w = aero_force_w
            self._last_aero_torque_b = aero_torque_b
            self._last_inflow_scale = inflow_scale

        # Re-evaluate forward dynamics at the new state so data.qacc matches current state
        self._apply_wrenches(last_thrust_eff, self._last_aero_force_w, self._last_aero_torque_b)
        mujoco.mj_forward(self.model, self.data)
        self._update_prop_visuals(DT_CTRL)
        self._compute_wrench_and_imu(thrust_cmd, corrupt_imu=True)
        self._step_count += 1

        state = self.get_state()
        pos = state["pos"]
        vel = state["vel"]
        ref = state["ref"]
        pos_err = state["pos_err"]
        vel_err = float(np.linalg.norm(vel - ref["vel"]))
        tilt_rad = math.radians(state["tilt_deg"])
        omega_norm = float(np.linalg.norm(state["omega"]))

        finite_ok = bool(
            np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
            and np.all(np.isfinite(self._last_wrench_true))
        )
        crashed = bool(pos[2] < 0.08 or state["tilt_deg"] > 78.0 or not finite_ok)
        terminated = crashed
        truncated = bool(float(self.data.time) >= float(self.scenario.duration_s) - 1e-9)

        reward = (
            1.0
            - 2.5 * pos_err
            - 0.25 * vel_err
            - 0.35 * tilt_rad
            - 0.05 * omega_norm
        )
        if crashed:
            reward -= 25.0

        return self._get_obs(), float(reward), terminated, truncated, state

    def render_rgb(
        self,
        width: int = 960,
        height: int = 720,
        camera: str = "track_cam",
    ) -> np.ndarray | None:
        """Render an RGB frame via MuJoCo Renderer with graceful OpenGL fallback."""
        try:
            if self._renderer is None or self._renderer_size != (height, width):
                if self._renderer is not None:
                    self._renderer.close()
                self._renderer = mujoco.Renderer(self.model, height=height, width=width)
                self._renderer_size = (height, width)
            self._renderer.update_scene(self.data, camera=camera)
            return self._renderer.render().copy()
        except Exception:
            return None

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
            self._renderer_size = (0, 0)
