"""Smooth 3D reference trajectory generators for quadrotor tracking."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


class TrajectoryGenerator:
    """Analytical smooth 3D trajectory generator (hover, figure8, helix)."""

    def __init__(
        self,
        mode: str = "hover",
        center: Tuple[float, float, float] = (0.0, 0.0, 1.5),
        amp_xy: Tuple[float, float] = (0.85, 0.45),
        amp_z: float = 0.15,
        period_s: float = 6.0,
        ramp_s: float = 1.2,
    ) -> None:
        self.mode = mode
        self.center = np.asarray(center, dtype=np.float64)
        self.ax, self.ay = float(amp_xy[0]), float(amp_xy[1])
        self.az = float(amp_z)
        self.omega = 2.0 * math.pi / max(period_s, 1e-3)
        self.ramp_s = max(float(ramp_s), 1e-3)

    def _ramp(self, t: float) -> Tuple[float, float, float]:
        """Quintic smoothstep scalar s(t) in [0, 1] and its first/second derivatives."""
        if t <= 0.0:
            return 0.0, 0.0, 0.0
        if t >= self.ramp_s:
            return 1.0, 0.0, 0.0
        u = t / self.ramp_s
        s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        ds = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / self.ramp_s
        dds = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (self.ramp_s**2)
        return s, ds, dds

    def sample(self, t: float) -> Dict[str, object]:
        """Return reference pos, vel, acc, yaw, and yaw_rate at time t (seconds)."""
        if self.mode == "hover":
            return {
                "pos": self.center.copy(),
                "vel": np.zeros(3, dtype=np.float64),
                "acc": np.zeros(3, dtype=np.float64),
                "yaw": 0.0,
                "yaw_rate": 0.0,
            }

        w = self.omega
        s, ds, dds = self._ramp(t)

        if self.mode == "figure8":
            f = np.array(
                [
                    self.ax * math.sin(w * t),
                    self.ay * math.sin(2.0 * w * t),
                    self.az * math.sin(w * t),
                ],
                dtype=np.float64,
            )
            df = np.array(
                [
                    self.ax * w * math.cos(w * t),
                    self.ay * 2.0 * w * math.cos(2.0 * w * t),
                    self.az * w * math.cos(w * t),
                ],
                dtype=np.float64,
            )
            ddf = np.array(
                [
                    -self.ax * (w**2) * math.sin(w * t),
                    -self.ay * ((2.0 * w) ** 2) * math.sin(2.0 * w * t),
                    -self.az * (w**2) * math.sin(w * t),
                ],
                dtype=np.float64,
            )
        elif self.mode == "helix":
            f = np.array(
                [
                    self.ax * math.sin(w * t),
                    self.ax * (1.0 - math.cos(w * t)),
                    self.az * math.sin(0.5 * w * t),
                ],
                dtype=np.float64,
            )
            df = np.array(
                [
                    self.ax * w * math.cos(w * t),
                    self.ax * w * math.sin(w * t),
                    self.az * 0.5 * w * math.cos(0.5 * w * t),
                ],
                dtype=np.float64,
            )
            ddf = np.array(
                [
                    -self.ax * (w**2) * math.sin(w * t),
                    self.ax * (w**2) * math.cos(w * t),
                    -self.az * ((0.5 * w) ** 2) * math.sin(0.5 * w * t),
                ],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"Unknown trajectory mode: {self.mode}")

        pos = self.center + s * f
        vel = s * df + ds * f
        acc = s * ddf + 2.0 * ds * df + dds * f
        return {
            "pos": pos,
            "vel": vel,
            "acc": acc,
            "yaw": 0.0,
            "yaw_rate": 0.0,
        }
