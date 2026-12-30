"""Flight controllers (PID, SE3, INDI, 6-DoF ESO) and Prioritized HOCBF-QP safety filter."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import osqp
from scipy import sparse

from .config import (
    B_ALLOC,
    B_ALLOC_INV,
    DRY_INERTIA_3X3,
    DRY_MASS_KG,
    DT_CTRL,
    GRAVITY,
    T_MAX,
    T_MIN,
    TAU_M_NOM,
)


def _vee_so3(mat: np.ndarray) -> np.ndarray:
    """Inverse skew-symmetric operator mapping 3x3 skew matrix to R^3."""
    return np.array(
        [
            0.5 * (mat[2, 1] - mat[1, 2]),
            0.5 * (mat[0, 2] - mat[2, 0]),
            0.5 * (mat[1, 0] - mat[0, 1]),
        ],
        dtype=np.float64,
    )


def _clamp_desired_force_tilt(f_des_w: np.ndarray, mass: float, max_tilt_deg: float = 38.0) -> np.ndarray:
    """Enforce upward thrust floor and maximum desired thrust-vector tilt angle."""
    fz_min = 0.25 * mass * GRAVITY
    fz = max(float(f_des_w[2]), fz_min)
    f_xy = float(math.hypot(f_des_w[0], f_des_w[1]))
    f_xy_max = fz * math.tan(math.radians(max_tilt_deg))
    if f_xy > f_xy_max and f_xy > 1e-9:
        scale = f_xy_max / f_xy
        return np.array([f_des_w[0] * scale, f_des_w[1] * scale, fz], dtype=np.float64)
    return np.array([f_des_w[0], f_des_w[1], fz], dtype=np.float64)


def _desired_rotation_from_force(f_des_w: np.ndarray, yaw_ref: float) -> np.ndarray:
    """Construct desired SO(3) body-to-world rotation matrix from desired force and yaw."""
    norm_f = float(np.linalg.norm(f_des_w))
    if norm_f < 1e-6:
        b3_des = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        b3_des = f_des_w / norm_f

    b1_c = np.array([math.cos(yaw_ref), math.sin(yaw_ref), 0.0], dtype=np.float64)
    b2_raw = np.cross(b3_des, b1_c)
    b2_norm = float(np.linalg.norm(b2_raw))
    if b2_norm < 1e-6:
        b2_des = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        b2_des = b2_raw / b2_norm
    b1_des = np.cross(b2_des, b3_des)
    return np.column_stack([b1_des, b2_des, b3_des])


def _rotation_to_euler_zyx(R: np.ndarray) -> np.ndarray:
    """Extract [roll, pitch, yaw] in FLU ZYX convention."""
    sin_p = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = math.asin(sin_p)
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw], dtype=np.float64)


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class CascadedPIDController:
    """Baseline Cascaded Position-Attitude PID controller in FLU."""

    def __init__(
        self,
        mass: float = DRY_MASS_KG,
        kp_pos: Tuple[float, float, float] = (3.8, 3.8, 7.6),
        kd_pos: Tuple[float, float, float] = (3.0, 3.0, 4.8),
        ki_pos: Tuple[float, float, float] = (0.75, 0.75, 2.2),
        kp_att: Tuple[float, float, float] = (2.0, 2.0, 0.60),
        kd_att: Tuple[float, float, float] = (0.30, 0.30, 0.14),
        ki_att: Tuple[float, float, float] = (0.18, 0.18, 0.04),
        max_tilt_deg: float = 38.0,
    ) -> None:
        self.mass = float(mass)
        self.kp_pos = np.asarray(kp_pos, dtype=np.float64)
        self.kd_pos = np.asarray(kd_pos, dtype=np.float64)
        self.ki_pos = np.asarray(ki_pos, dtype=np.float64)
        self.kp_att = np.asarray(kp_att, dtype=np.float64)
        self.kd_att = np.asarray(kd_att, dtype=np.float64)
        self.ki_att = np.asarray(ki_att, dtype=np.float64)
        self.max_tilt_deg = float(max_tilt_deg)
        self.reset()

    def reset(self) -> None:
        self._int_pos = np.zeros(3, dtype=np.float64)
        self._int_att = np.zeros(3, dtype=np.float64)

    def compute_control(self, state: Dict[str, Any], dt: float = DT_CTRL) -> Dict[str, Any]:
        pos = np.asarray(state["pos"], dtype=np.float64)
        vel = np.asarray(state["vel"], dtype=np.float64)
        R = np.asarray(state["R"], dtype=np.float64)
        omega = np.asarray(state.get("imu_gyro", state["omega"]), dtype=np.float64)
        ref = state["ref"]

        e_p = pos - np.asarray(ref["pos"], dtype=np.float64)
        e_v = vel - np.asarray(ref["vel"], dtype=np.float64)
        a_ref = np.asarray(ref["acc"], dtype=np.float64)
        yaw_ref = float(ref.get("yaw", 0.0))
        yaw_rate_ref = float(ref.get("yaw_rate", 0.0))

        self._int_pos = np.clip(self._int_pos + e_p * dt, -2.5, 2.5)
        f_des_w = self.mass * (
            a_ref
            + np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
            - self.kp_pos * e_p
            - self.kd_pos * e_v
            - self.ki_pos * self._int_pos
        )
        f_des_w = _clamp_desired_force_tilt(f_des_w, self.mass, self.max_tilt_deg)

        # Rotate desired force into yaw-aligned frame to extract roll/pitch commands
        c_y, s_y = math.cos(yaw_ref), math.sin(yaw_ref)
        b3_des = f_des_w / max(float(np.linalg.norm(f_des_w)), 1e-6)
        bx = c_y * b3_des[0] + s_y * b3_des[1]
        by = -s_y * b3_des[0] + c_y * b3_des[1]
        bz = max(float(b3_des[2]), 0.25)

        sin_max = math.sin(math.radians(self.max_tilt_deg))
        roll_des = math.asin(float(np.clip(-by, -sin_max, sin_max)))
        pitch_des = float(np.clip(math.atan2(bx, bz), -math.radians(self.max_tilt_deg), math.radians(self.max_tilt_deg)))
        rpy_des = np.array([roll_des, pitch_des, yaw_ref], dtype=np.float64)

        rpy = _rotation_to_euler_zyx(R)
        e_rpy = rpy - rpy_des
        e_rpy[2] = _wrap_angle(float(e_rpy[2]))
        self._int_att = np.clip(self._int_att + e_rpy * dt, -0.4, 0.4)

        omega_des = np.array([0.0, 0.0, yaw_rate_ref], dtype=np.float64)
        e_w = omega - omega_des

        f_total = max(float(np.dot(f_des_w, R[:, 2])), 4.0 * T_MIN)
        tau_des = -self.kp_att * e_rpy - self.kd_att * e_w - self.ki_att * self._int_att
        wrench_des = np.array([f_total, tau_des[0], tau_des[1], tau_des[2]], dtype=np.float64)
        thrust = np.clip(B_ALLOC_INV @ wrench_des, T_MIN, T_MAX)

        return {
            "thrust": thrust,
            "wrench_des": wrench_des,
            "f_hat_w": np.zeros(3, dtype=np.float64),
            "tau_hat_b": np.zeros(3, dtype=np.float64),
            "wrench_hat": np.zeros(6, dtype=np.float64),
        }


class GeometricSE3Controller:
    """Lee et al. Geometric SO(3)/SE(3) tracking controller with optional wrench feedforward."""

    def __init__(
        self,
        mass: float = DRY_MASS_KG,
        inertia: np.ndarray = DRY_INERTIA_3X3,
        kp_pos: Tuple[float, float, float] = (4.0, 4.0, 8.0),
        kd_pos: Tuple[float, float, float] = (3.2, 3.2, 5.2),
        ki_pos: Tuple[float, float, float] = (0.45, 0.45, 2.0),
        kr_att: Tuple[float, float, float] = (2.2, 2.2, 0.65),
        kw_att: Tuple[float, float, float] = (0.32, 0.32, 0.15),
        max_tilt_deg: float = 38.0,
    ) -> None:
        self.mass = float(mass)
        self.inertia = np.asarray(inertia, dtype=np.float64).reshape(3, 3)
        self.kp_pos = np.asarray(kp_pos, dtype=np.float64)
        self.kd_pos = np.asarray(kd_pos, dtype=np.float64)
        self.ki_pos = np.asarray(ki_pos, dtype=np.float64)
        self.kr_att = np.asarray(kr_att, dtype=np.float64)
        self.kw_att = np.asarray(kw_att, dtype=np.float64)
        self.max_tilt_deg = float(max_tilt_deg)
        self._int_pos = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self._int_pos = np.zeros(3, dtype=np.float64)

    def compute_control(
        self,
        state: Dict[str, Any],
        f_ff_w: Optional[np.ndarray] = None,
        tau_ff_b: Optional[np.ndarray] = None,
        dt: float = DT_CTRL,
    ) -> Dict[str, Any]:
        pos = np.asarray(state["pos"], dtype=np.float64)
        vel = np.asarray(state["vel"], dtype=np.float64)
        R = np.asarray(state["R"], dtype=np.float64)
        omega = np.asarray(state.get("imu_gyro", state["omega"]), dtype=np.float64)
        ref = state["ref"]

        e_p = pos - np.asarray(ref["pos"], dtype=np.float64)
        e_v = vel - np.asarray(ref["vel"], dtype=np.float64)
        a_ref = np.asarray(ref["acc"], dtype=np.float64)
        yaw_ref = float(ref.get("yaw", 0.0))
        yaw_rate_ref = float(ref.get("yaw_rate", 0.0))

        use_ff = f_ff_w is not None or tau_ff_b is not None
        f_comp = np.zeros(3, dtype=np.float64) if f_ff_w is None else np.asarray(f_ff_w, dtype=np.float64)
        tau_comp = np.zeros(3, dtype=np.float64) if tau_ff_b is None else np.asarray(tau_ff_b, dtype=np.float64)

        if use_ff:
            int_term = np.zeros(3, dtype=np.float64)
        else:
            self._int_pos = np.clip(self._int_pos + e_p * dt, -2.5, 2.5)
            int_term = self.ki_pos * self._int_pos

        f_des_w = (
            self.mass
            * (
                a_ref
                + np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
                - self.kp_pos * e_p
                - self.kd_pos * e_v
                - int_term
            )
            - f_comp
        )
        f_des_w = _clamp_desired_force_tilt(f_des_w, self.mass, self.max_tilt_deg)

        R_des = _desired_rotation_from_force(f_des_w, yaw_ref)
        e_R = _vee_so3(R_des.T @ R - R.T @ R_des)
        omega_des = R.T @ R_des @ np.array([0.0, 0.0, yaw_rate_ref], dtype=np.float64)
        e_w = omega - omega_des

        f_total = max(float(np.dot(f_des_w, R[:, 2])), 4.0 * T_MIN)
        tau_des = (
            -self.kr_att * e_R
            - self.kw_att * e_w
            + np.cross(omega, self.inertia @ omega)
            - tau_comp
        )
        wrench_des = np.array([f_total, tau_des[0], tau_des[1], tau_des[2]], dtype=np.float64)
        thrust = np.clip(B_ALLOC_INV @ wrench_des, T_MIN, T_MAX)

        return {
            "thrust": thrust,
            "wrench_des": wrench_des,
            "f_hat_w": f_comp.copy(),
            "tau_hat_b": tau_comp.copy(),
            "wrench_hat": np.concatenate([f_comp, tau_comp]),
        }


class SE3INDIController:
    """SE(3) Outer-Loop + Incremental Nonlinear Dynamic Inversion (INDI) Inner/Thrust Loop."""

    def __init__(
        self,
        mass: float = DRY_MASS_KG,
        inertia: np.ndarray = DRY_INERTIA_3X3,
        kp_pos: Tuple[float, float, float] = (4.0, 4.0, 8.0),
        kd_pos: Tuple[float, float, float] = (3.2, 3.2, 5.2),
        kr_att: Tuple[float, float, float] = (2.2, 2.2, 0.65),
        kw_att: Tuple[float, float, float] = (0.32, 0.32, 0.15),
        tau_lpf: float = 0.045,
        tau_dist: float = 0.070,
        tau_m_est: float = TAU_M_NOM,
        max_tilt_deg: float = 38.0,
    ) -> None:
        self.mass = float(mass)
        self.inertia = np.asarray(inertia, dtype=np.float64).reshape(3, 3)
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.kp_pos = np.asarray(kp_pos, dtype=np.float64)
        self.kd_pos = np.asarray(kd_pos, dtype=np.float64)
        self.kr_att = np.asarray(kr_att, dtype=np.float64)
        self.kw_att = np.asarray(kw_att, dtype=np.float64)
        self.tau_lpf = float(tau_lpf)
        self.tau_dist = float(tau_dist)
        self.tau_m_est = float(tau_m_est)
        self.max_tilt_deg = float(max_tilt_deg)
        self.reset()

    def reset(self) -> None:
        self._initialized = False
        self._omega_f = np.zeros(3, dtype=np.float64)
        self._omega_f_prev = np.zeros(3, dtype=np.float64)
        self._acc_z_f = GRAVITY
        self._u_lag = np.full(4, self.mass * GRAVITY / 4.0, dtype=np.float64)
        self._u_f = self._u_lag.copy()
        self._u_f_prev = self._u_lag.copy()
        self._f_dist_z_b = 0.0
        self._tau_dist_b = np.zeros(3, dtype=np.float64)

    def compute_control(self, state: Dict[str, Any], dt: float = DT_CTRL) -> Dict[str, Any]:
        pos = np.asarray(state["pos"], dtype=np.float64)
        vel = np.asarray(state["vel"], dtype=np.float64)
        R = np.asarray(state["R"], dtype=np.float64)
        omega_meas = np.asarray(state.get("imu_gyro", state["omega"]), dtype=np.float64)
        acc_meas_b = np.asarray(state.get("imu_acc", np.array([0.0, 0.0, GRAVITY])), dtype=np.float64)
        thrust_prev = np.asarray(state["thrust_cmd"], dtype=np.float64)
        ref = state["ref"]

        if not self._initialized:
            self._omega_f = omega_meas.copy()
            self._omega_f_prev = omega_meas.copy()
            self._acc_z_f = float(acc_meas_b[2])
            self._u_lag = thrust_prev.copy()
            self._u_f = thrust_prev.copy()
            self._u_f_prev = thrust_prev.copy()
            self._f_dist_z_b = 0.0
            self._tau_dist_b = np.zeros(3, dtype=np.float64)
            self._initialized = True

        # Synchronized 1st-order LPF on IMU measurements and motor-lagged actuator state
        alpha_m = 1.0 - math.exp(-dt / max(self.tau_m_est, 1e-4))
        self._u_lag = self._u_lag + alpha_m * (thrust_prev - self._u_lag)

        alpha_f = dt / (self.tau_lpf + dt)
        self._omega_f_prev = self._omega_f.copy()
        self._u_f_prev = self._u_f.copy()
        self._omega_f = self._omega_f + alpha_f * (omega_meas - self._omega_f)
        self._acc_z_f = self._acc_z_f + alpha_f * (float(acc_meas_b[2]) - self._acc_z_f)
        self._u_f = self._u_f + alpha_f * (self._u_lag - self._u_f)

        # Midpoint-synchronized angular acceleration & filtered control wrench
        alpha_est = (self._omega_f - self._omega_f_prev) / max(dt, 1e-4)
        omega_mid = 0.5 * (self._omega_f + self._omega_f_prev)
        w_f_mid = B_ALLOC @ (0.5 * (self._u_f + self._u_f_prev))
        w_f_cur = B_ALLOC @ self._u_f

        # Incremental disturbance estimates (filtered for 30 ms motor-lag phase margin)
        alpha_d = dt / (self.tau_dist + dt)
        f_dist_z_inst = self.mass * self._acc_z_f - float(w_f_cur[0])
        tau_dist_inst = (
            self.inertia @ alpha_est + np.cross(omega_mid, self.inertia @ omega_mid) - w_f_mid[1:4]
        )
        self._f_dist_z_b = float(np.clip(self._f_dist_z_b + alpha_d * (f_dist_z_inst - self._f_dist_z_b), -12.0, 12.0))
        self._tau_dist_b = np.clip(self._tau_dist_b + alpha_d * (tau_dist_inst - self._tau_dist_b), -1.5, 1.5)

        # Outer-loop desired force + incremental vertical thrust compensation
        e_p = pos - np.asarray(ref["pos"], dtype=np.float64)
        e_v = vel - np.asarray(ref["vel"], dtype=np.float64)
        a_ref = np.asarray(ref["acc"], dtype=np.float64)
        yaw_ref = float(ref.get("yaw", 0.0))
        yaw_rate_ref = float(ref.get("yaw_rate", 0.0))

        f_hat_w = R @ np.array([0.0, 0.0, self._f_dist_z_b], dtype=np.float64)
        f_des_w = (
            self.mass
            * (
                a_ref
                + np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
                - self.kp_pos * e_p
                - self.kd_pos * e_v
            )
            - f_hat_w
        )
        f_des_w = _clamp_desired_force_tilt(f_des_w, self.mass, self.max_tilt_deg)
        R_des = _desired_rotation_from_force(f_des_w, yaw_ref)

        f_total = max(float(np.dot(f_des_w, R[:, 2])), 4.0 * T_MIN)

        # Rotational INDI (equivalent to SE3 + incremental torque cancellation)
        e_R = _vee_so3(R_des.T @ R - R.T @ R_des)
        omega_des = R.T @ R_des @ np.array([0.0, 0.0, yaw_rate_ref], dtype=np.float64)
        e_w = omega_meas - omega_des

        tau_des = (
            -self.kr_att * e_R
            - self.kw_att * e_w
            + np.cross(omega_meas, self.inertia @ omega_meas)
            - self._tau_dist_b
        )
        wrench_des = np.array([f_total, tau_des[0], tau_des[1], tau_des[2]], dtype=np.float64)
        thrust = np.clip(B_ALLOC_INV @ wrench_des, T_MIN, T_MAX)

        return {
            "thrust": thrust,
            "wrench_des": wrench_des,
            "f_hat_w": f_hat_w,
            "tau_hat_b": self._tau_dist_b.copy(),
            "wrench_hat": np.concatenate([f_hat_w, self._tau_dist_b]),
        }


class SE3ESOController:
    """Geometric SE(3) controller augmented with a 6-DoF Extended State Observer (ESO)."""

    def __init__(
        self,
        mass: float = DRY_MASS_KG,
        inertia: np.ndarray = DRY_INERTIA_3X3,
        kp_pos: Tuple[float, float, float] = (4.0, 4.0, 8.0),
        kd_pos: Tuple[float, float, float] = (3.2, 3.2, 5.2),
        kr_att: Tuple[float, float, float] = (2.2, 2.2, 0.65),
        kw_att: Tuple[float, float, float] = (0.32, 0.32, 0.15),
        omega_o_pos: float = 11.0,
        omega_o_att: float = 13.0,
        tau_m_est: float = TAU_M_NOM,
        max_tilt_deg: float = 38.0,
    ) -> None:
        self.mass = float(mass)
        self.inertia = np.asarray(inertia, dtype=np.float64).reshape(3, 3)
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.omega_o_pos = float(omega_o_pos)
        self.omega_o_att = float(omega_o_att)
        self.tau_m_est = float(tau_m_est)
        self.se3 = GeometricSE3Controller(
            mass=mass,
            inertia=inertia,
            kp_pos=kp_pos,
            kd_pos=kd_pos,
            kr_att=kr_att,
            kw_att=kw_att,
            max_tilt_deg=max_tilt_deg,
        )
        self.reset()

    def reset(self) -> None:
        self._initialized = False
        self._v_hat = np.zeros(3, dtype=np.float64)
        self._f_hat_w = np.zeros(3, dtype=np.float64)
        self._w_hat = np.zeros(3, dtype=np.float64)
        self._tau_hat_b = np.zeros(3, dtype=np.float64)
        self._u_lag = np.full(4, self.mass * GRAVITY / 4.0, dtype=np.float64)

    def update_observer(self, state: Dict[str, Any], dt: float = DT_CTRL) -> Tuple[np.ndarray, np.ndarray]:
        vel = np.asarray(state["vel"], dtype=np.float64)
        R = np.asarray(state["R"], dtype=np.float64)
        omega = np.asarray(state.get("imu_gyro", state["omega"]), dtype=np.float64)
        thrust_prev = np.asarray(state["thrust_cmd"], dtype=np.float64)

        if not self._initialized:
            self._v_hat = vel.copy()
            self._w_hat = omega.copy()
            self._f_hat_w = np.zeros(3, dtype=np.float64)
            self._tau_hat_b = np.zeros(3, dtype=np.float64)
            self._u_lag = thrust_prev.copy()
            self._initialized = True
            return self._f_hat_w.copy(), self._tau_hat_b.copy()

        # Propagate 1st-order motor lag estimate for observer model synchronization
        alpha_m = 1.0 - math.exp(-dt / max(self.tau_m_est, 1e-4))
        self._u_lag = self._u_lag + alpha_m * (thrust_prev - self._u_lag)
        w_nom = B_ALLOC @ self._u_lag

        # Sub-step ESO integration (2 substeps for crisp numerical stability)
        sub_dt = 0.5 * dt
        b1_v = 2.0 * self.omega_o_pos
        b2_v = self.omega_o_pos ** 2
        b1_w = 2.0 * self.omega_o_att
        b2_w = self.omega_o_att ** 2
        f_nom_w = R @ np.array([0.0, 0.0, float(w_nom[0])], dtype=np.float64)
        g_vec = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)

        for _ in range(2):
            ev = vel - self._v_hat
            dv_hat = g_vec + (f_nom_w + self._f_hat_w) / self.mass + b1_v * ev
            df_hat = b2_v * self.mass * ev
            self._v_hat = self._v_hat + sub_dt * dv_hat
            self._f_hat_w = np.clip(self._f_hat_w + sub_dt * df_hat, -18.0, 18.0)

            ew = omega - self._w_hat
            dw_hat = (
                self.inertia_inv
                @ (w_nom[1:4] - np.cross(self._w_hat, self.inertia @ self._w_hat) + self._tau_hat_b)
                + b1_w * ew
            )
            dtau_hat = b2_w * (self.inertia @ ew)
            self._w_hat = self._w_hat + sub_dt * dw_hat
            self._tau_hat_b = np.clip(self._tau_hat_b + sub_dt * dtau_hat, -1.8, 1.8)

        return self._f_hat_w.copy(), self._tau_hat_b.copy()

    def compute_control(self, state: Dict[str, Any], dt: float = DT_CTRL) -> Dict[str, Any]:
        f_hat_w, tau_hat_b = self.update_observer(state, dt=dt)
        return self.se3.compute_control(state, f_ff_w=f_hat_w, tau_ff_b=tau_hat_b)


class PrioritizedHOCBFQPFilter:
    """Relative-degree-2 Prioritized HOCBF-QP safety filter solved via OSQP (6 variables)."""

    def __init__(
        self,
        theta_max_deg: float = 42.0,
        z_min: float = 0.25,
        w_tilt: float = 1.0e6,
        w_z: float = 1.0e4,
        alpha1: float = 8.0,
        alpha2: float = 10.0,
        beta1: float = 4.5,
        beta2: float = 6.0,
        mass: float = DRY_MASS_KG,
        inertia: np.ndarray = DRY_INERTIA_3X3,
    ) -> None:
        self.theta_max_rad = math.radians(float(theta_max_deg))
        self.cos_theta_max = math.cos(self.theta_max_rad)
        self.z_min = float(z_min)
        self.w_tilt = float(w_tilt)
        self.w_z = float(w_z)
        self.alpha1 = float(alpha1)
        self.alpha2 = float(alpha2)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.mass = float(mass)
        self.inertia = np.asarray(inertia, dtype=np.float64).reshape(3, 3)
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.B_tau = B_ALLOC[1:4, :].copy()

        # Pre-allocate OSQP problem with fixed CSC sparsity structure:
        # Decision vector x = [T0, T1, T2, T3, s_tilt, s_z]
        P_diag = np.array([1.0, 1.0, 1.0, 1.0, 2.0 * self.w_tilt, 2.0 * self.w_z], dtype=np.float64)
        self._P = sparse.diags(P_diag, format="csc")

        # Constraint rows (8):
        # 0..3: T_min <= T_i <= T_max
        # 4:    0 <= s_tilt <= inf
        # 5:    0 <= s_z <= inf
        # 6:    a_tilt @ T + 1.0 * s_tilt >= b_tilt
        # 7:    a_z @ T    + 1.0 * s_z    >= b_z
        # Build explicit CSC structure so zero values never collapse nnz!
        # Col 0..3: rows [i, 6, 7] (3 entries each)
        # Col 4: rows [4, 6] (2 entries)
        # Col 5: rows [5, 7] (2 entries)
        # Total nnz = 4*3 + 2 + 2 = 16
        self._A_indptr = np.array([0, 3, 6, 9, 12, 14, 16], dtype=np.int32)
        self._A_indices = np.array(
            [0, 6, 7, 1, 6, 7, 2, 6, 7, 3, 6, 7, 4, 6, 5, 7],
            dtype=np.int32,
        )
        init_data = np.array(
            [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            dtype=np.float64,
        )
        A_init = sparse.csc_matrix((init_data, self._A_indices, self._A_indptr), shape=(8, 6))
        self._l = np.array([T_MIN, T_MIN, T_MIN, T_MIN, 0.0, 0.0, -1e6, -1e6], dtype=np.float64)
        self._u = np.array([T_MAX, T_MAX, T_MAX, T_MAX, np.inf, np.inf, np.inf, np.inf], dtype=np.float64)
        q_init = np.array([-4.0, -4.0, -4.0, -4.0, 1.0, 0.1], dtype=np.float64)

        self._prob = osqp.OSQP()
        self._prob.setup(
            P=self._P,
            q=q_init,
            A=A_init,
            l=self._l,
            u=self._u,
            warm_starting=True,
            polishing=False,
            verbose=False,
            eps_abs=1e-5,
            eps_rel=1e-5,
            max_iter=2000,
        )
        self.reset()

    def reset(self) -> None:
        self._solve_ms_list: List[float] = []
        self._interventions = 0
        self._feasible_count = 0
        self._total_count = 0
        self._max_s_tilt = 0.0
        self._max_s_z = 0.0

    @staticmethod
    def _parse_eps_d(eps_d: float | np.ndarray | Tuple[float, ...]) -> Tuple[float, float]:
        arr = np.asarray(eps_d, dtype=np.float64).ravel()
        if arr.size == 1:
            e = max(float(arr[0]), 0.0)
            return e, 0.08 * e
        if arr.size == 2:
            return max(float(arr[0]), 0.0), max(float(arr[1]), 0.0)
        if arr.size >= 6:
            return float(abs(arr[2])), float(np.linalg.norm(arr[3:6]))
        e = float(np.linalg.norm(arr))
        return e, 0.08 * e

    def filter(
        self,
        thrust_nom: np.ndarray,
        state: Dict[str, Any],
        eps_d: float | np.ndarray | Tuple[float, ...] = 0.0,
        f_hat_w: Optional[np.ndarray] = None,
        tau_hat_b: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Filter nominal thrust [T0..T3] through the prioritized HOCBF-QP."""
        t0 = time.perf_counter()
        u_nom = np.clip(np.asarray(thrust_nom, dtype=np.float64).reshape(4), T_MIN, T_MAX)

        pos = np.asarray(state["pos"], dtype=np.float64)
        vel = np.asarray(state["vel"], dtype=np.float64)
        R = np.asarray(state["R"], dtype=np.float64)
        omega = np.asarray(state.get("imu_gyro", state["omega"]), dtype=np.float64)

        f_est_z = 0.0 if f_hat_w is None else float(f_hat_w[2])
        tau_est = np.zeros(3, dtype=np.float64) if tau_hat_b is None else np.asarray(tau_hat_b, dtype=np.float64)
        eps_f_z, eps_tau = self._parse_eps_d(eps_d)

        # 1. Tilt HOCBF: h_tilt = R33 - cos(theta_max) >= 0
        r3 = R[2, :].copy()  # R^T e3
        h_tilt = float(r3[2] - self.cos_theta_max)
        c_theta = np.array([-r3[1], r3[0], 0.0], dtype=np.float64)  # e3 x r3
        h_tilt_dot = float(np.dot(c_theta, omega))
        drift_tilt = float(np.dot(r3, omega) * omega[2] - r3[2] * float(np.dot(omega, omega)))

        c_jinv = c_theta @ self.inertia_inv
        a_tilt = c_jinv @ self.B_tau
        tau_margin = float(np.linalg.norm(c_jinv)) * eps_tau
        b_tilt = (
            -drift_tilt
            + float(np.dot(c_jinv, np.cross(omega, self.inertia @ omega) - tau_est))
            - (self.alpha1 + self.alpha2) * h_tilt_dot
            - (self.alpha1 * self.alpha2) * h_tilt
            + tau_margin
        )

        # 2. Floor Altitude HOCBF: h_z = z - z_min >= 0
        h_z = float(pos[2] - self.z_min)
        h_z_dot = float(vel[2])
        r33 = max(float(r3[2]), 0.15)
        a_z = np.full(4, r33 / self.mass, dtype=np.float64)
        b_z = (
            GRAVITY
            - f_est_z / self.mass
            - (self.beta1 + self.beta2) * h_z_dot
            - (self.beta1 * self.beta2) * h_z
            + eps_f_z / self.mass
        )

        Ax = np.array(
            [
                1.0, float(a_tilt[0]), float(a_z[0]),
                1.0, float(a_tilt[1]), float(a_z[1]),
                1.0, float(a_tilt[2]), float(a_z[2]),
                1.0, float(a_tilt[3]), float(a_z[3]),
                1.0, 1.0,
                1.0, 1.0,
            ],
            dtype=np.float64,
        )
        l_vec = np.array([T_MIN, T_MIN, T_MIN, T_MIN, 0.0, 0.0, float(b_tilt), float(b_z)], dtype=np.float64)
        q_vec = np.array([-u_nom[0], -u_nom[1], -u_nom[2], -u_nom[3], 1.0, 0.1], dtype=np.float64)

        self._prob.update(q=q_vec, Ax=Ax, l=l_vec)
        res = self._prob.solve(raise_error=False)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        status_val = int(res.info.status_val)
        feasible = bool(status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x)))
        if feasible:
            x_sol = np.asarray(res.x, dtype=np.float64)
            u_safe = np.clip(x_sol[:4], T_MIN, T_MAX)
            s_tilt = max(float(x_sol[4]), 0.0)
            s_z = max(float(x_sol[5]), 0.0)
        else:
            u_safe = u_nom.copy()
            s_tilt = 0.0
            s_z = 0.0

        intervened = bool(np.linalg.norm(u_safe - u_nom) > 1e-3)
        self._solve_ms_list.append(solve_ms)
        self._total_count += 1
        if feasible:
            self._feasible_count += 1
        if intervened:
            self._interventions += 1
        self._max_s_tilt = max(self._max_s_tilt, s_tilt)
        self._max_s_z = max(self._max_s_z, s_z)

        return u_safe, {
            "solve_ms": solve_ms,
            "intervened": intervened,
            "feasible": feasible,
            "status": str(res.info.status),
            "s_tilt": s_tilt,
            "s_z": s_z,
            "h_tilt": h_tilt,
            "h_z": h_z,
        }

    def get_stats(self) -> Dict[str, Any]:
        n = max(self._total_count, 1)
        avg_ms = float(np.mean(self._solve_ms_list)) if self._solve_ms_list else 0.0
        max_ms = float(np.max(self._solve_ms_list)) if self._solve_ms_list else 0.0
        return {
            "avg_solve_ms": avg_ms,
            "max_solve_ms": max_ms,
            "feasible_rate": self._feasible_count / n,
            "interventions": self._interventions,
            "total_steps": self._total_count,
            "intervention_rate": self._interventions / n,
            "max_s_tilt": self._max_s_tilt,
            "max_s_z": self._max_s_z,
        }
