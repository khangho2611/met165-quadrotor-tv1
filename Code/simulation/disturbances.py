"""3D Dryden turbulence, Beta-Poisson wind gusts, rotor aero drag, and BMI088 IMU noise."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


class WindDisturbanceModel:
    """MIL-F-8785C Dryden turbulence + Poisson Beta-shaped wind gusts + rotor aero."""

    def __init__(
        self,
        enabled: bool = False,
        mean_wind_w: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        gust_peak_mps: float = 0.0,
        turbulence_sigma: float = 0.0,
        gust_rate_hz: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.enabled = enabled
        self.mean_wind_w = np.asarray(mean_wind_w, dtype=np.float64)
        self.gust_peak_mps = float(gust_peak_mps)
        self.sigma = float(turbulence_sigma)
        self.gust_rate_hz = float(gust_rate_hz)
        self.rng = np.random.default_rng(seed)

        # Aerodynamic coefficients tuned for 1.7 kg 7-inch quadrotor
        self.k_rotor_drag = 2.6e-4
        self.body_drag_area = np.array([0.042, 0.042, 0.085], dtype=np.float64)
        self.air_density = 1.225
        self.k_inflow = 0.14
        self.v_hover = 6.2
        self.r_cp_body = np.array([0.010, -0.008, -0.025], dtype=np.float64)
        self.k_flap = 2.2e-5

        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._u_g = 0.0
        self._v_state = np.zeros(2, dtype=np.float64)
        self._w_state = np.zeros(2, dtype=np.float64)
        self._active_gusts: List[Dict[str, object]] = []
        self._wind_w = self.mean_wind_w.copy() if self.enabled else np.zeros(3, dtype=np.float64)

    def _spawn_gust_if_needed(self, dt: float) -> None:
        if self.gust_peak_mps <= 0.0 or self.gust_rate_hz <= 0.0:
            return
        if self.rng.random() < self.gust_rate_hz * dt:
            dur = float(self.rng.uniform(0.9, 1.8))
            amp = float(self.rng.uniform(0.60, 1.05) * self.gust_peak_mps)
            az = float(self.rng.uniform(0.0, 2.0 * math.pi))
            el = float(self.rng.uniform(-0.18, 0.18))
            direction = np.array(
                [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
                dtype=np.float64,
            )
            self._active_gusts.append({"age": 0.0, "dur": dur, "vec": amp * direction})

    def _step_dryden(self, dt: float, airspeed: float, altitude: float) -> np.ndarray:
        h = max(float(altitude), 0.5)
        va = max(float(airspeed), 1.5)
        lw = h
        lu = h / ((0.177 + 0.000823 * h) ** 1.2)
        lv = lu

        # First-order longitudinal Dryden
        tau_u = lu / va
        alpha_u = math.exp(-dt / max(tau_u, 1e-3))
        gain_u = self.sigma * math.sqrt(max(1.0 - alpha_u**2, 1e-8))
        self._u_g = alpha_u * self._u_g + gain_u * float(self.rng.standard_normal())

        # Second-order lateral/vertical Dryden approximation via two cascaded 1st-order modes
        tau_v = lv / va
        alpha_v = math.exp(-dt / max(tau_v, 1e-3))
        gain_v = self.sigma * math.sqrt(max(1.0 - alpha_v**2, 1e-8))
        self._v_state[0] = alpha_v * self._v_state[0] + gain_v * float(self.rng.standard_normal())
        self._v_state[1] = 0.85 * self._v_state[1] + 0.15 * self._v_state[0]

        tau_w = lw / va
        alpha_w = math.exp(-dt / max(tau_w, 1e-3))
        gain_w = 0.7 * self.sigma * math.sqrt(max(1.0 - alpha_w**2, 1e-8))
        self._w_state[0] = alpha_w * self._w_state[0] + gain_w * float(self.rng.standard_normal())
        self._w_state[1] = 0.85 * self._w_state[1] + 0.15 * self._w_state[0]

        return np.array([self._u_g, self._v_state[1], self._w_state[1]], dtype=np.float64)

    def step(
        self,
        t: float,
        dt: float,
        pos_w: np.ndarray,
        vel_w: np.ndarray,
        R: np.ndarray,
        rotor_omegas: np.ndarray,
    ) -> Dict[str, object]:
        """Advance wind field and return aero force_w, torque_b, inflow_scale, wind_w."""
        if not self.enabled:
            return {
                "force_w": np.zeros(3, dtype=np.float64),
                "torque_b": np.zeros(3, dtype=np.float64),
                "inflow_scale": 1.0,
                "wind_w": np.zeros(3, dtype=np.float64),
            }

        self._spawn_gust_if_needed(dt)
        gust_sum = np.zeros(3, dtype=np.float64)
        remaining = []
        for g in self._active_gusts:
            age = float(g["age"]) + dt
            dur = float(g["dur"])
            if age < dur:
                s = age / dur
                # Smooth symmetric Beta(2, 2)-like envelope normalized to peak=1.0
                env = 16.0 * (s**2) * ((1.0 - s) ** 2)
                gust_sum += env * g["vec"]  # type: ignore[operator]
                g["age"] = age
                remaining.append(g)
        self._active_gusts = remaining

        # Mild multi-sinusoid background shear
        shear = np.array(
            [
                0.7 * math.sin(0.9 * t + 0.3) + 0.4 * math.cos(2.1 * t),
                0.7 * math.cos(0.7 * t - 0.5) + 0.4 * math.sin(1.8 * t),
                0.25 * math.sin(1.4 * t),
            ],
            dtype=np.float64,
        )

        va_est = float(np.linalg.norm(vel_w - (self.mean_wind_w + gust_sum)))
        turb = self._step_dryden(dt, va_est, float(pos_w[2]))
        self._wind_w = self.mean_wind_w + gust_sum + shear + turb

        # Relative air velocity in body FLU frame
        v_rel_b = R.T @ (vel_w - self._wind_w)
        v_rel_norm = float(np.linalg.norm(v_rel_b))
        omega_sum = float(np.sum(rotor_omegas))

        # Induced rotor drag (XY) + quadratic bluff-body drag
        f_rotor_drag_b = -self.k_rotor_drag * omega_sum * np.array([v_rel_b[0], v_rel_b[1], 0.0])
        f_body_drag_b = -0.5 * self.air_density * self.body_drag_area * v_rel_norm * v_rel_b
        f_aero_b = f_rotor_drag_b + f_body_drag_b
        f_aero_w = R @ f_aero_b

        # Axial inflow thrust scaling factor
        inflow_scale = float(np.clip(1.0 - self.k_inflow * (v_rel_b[2] / self.v_hover), 0.65, 1.25))

        # Off-center CP aerodynamic torque + blade flapping moment
        tau_cp_b = np.cross(self.r_cp_body, f_aero_b)
        e3_cross_vxy = np.array([-v_rel_b[1], v_rel_b[0], 0.0], dtype=np.float64)
        tau_flap_b = self.k_flap * omega_sum * e3_cross_vxy
        tau_aero_b = tau_cp_b + tau_flap_b

        return {
            "force_w": f_aero_w,
            "torque_b": tau_aero_b,
            "inflow_scale": inflow_scale,
            "wind_w": self._wind_w.copy(),
        }


class IMUNoiseModel:
    """BMI088-class accelerometer and gyroscope noise + slow bias random walk."""

    def __init__(self, enabled: bool = False, seed: int = 7) -> None:
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)
        self.accel_noise_std = 0.035  # m/s^2
        self.gyro_noise_std = 0.004   # rad/s
        self.accel_bias_rw = 0.002
        self.gyro_bias_rw = 0.0002
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.accel_bias = np.zeros(3, dtype=np.float64)
        self.gyro_bias = np.zeros(3, dtype=np.float64)

    def corrupt(
        self, specific_force_b: np.ndarray, omega_b: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.enabled:
            return specific_force_b.copy(), omega_b.copy()
        s_dt = math.sqrt(max(dt, 1e-6))
        self.accel_bias = np.clip(
            self.accel_bias + self.accel_bias_rw * s_dt * self.rng.standard_normal(3), -0.15, 0.15
        )
        self.gyro_bias = np.clip(
            self.gyro_bias + self.gyro_bias_rw * s_dt * self.rng.standard_normal(3), -0.02, 0.02
        )
        acc_meas = specific_force_b + self.accel_bias + self.accel_noise_std * self.rng.standard_normal(3)
        gyro_meas = omega_b + self.gyro_bias + self.gyro_noise_std * self.rng.standard_normal(3)
        return acc_meas, gyro_meas
