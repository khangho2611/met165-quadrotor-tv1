"""Single source of truth for Stage 1 MuJoCo 6-DoF quadrotor simulation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

SIM_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SIM_DIR.parent
CAD_OUTPUT_DIR: Path = PROJECT_ROOT / "cad_solidworks" / "output"
CAD_XML_PATH: Path = CAD_OUTPUT_DIR / "quadrotor_cad_exported.xml"
CAD_STL_PATH: Path = CAD_OUTPUT_DIR / "stl" / "Quadrotor_Frame_354.STL"
MASS_PROPERTIES_PATH: Path = CAD_OUTPUT_DIR / "mass_properties.json"
RESULTS_DIR: Path = SIM_DIR / "results"

# Simulation rates
SIM_HZ: int = 500
CTRL_HZ: int = 100
SUBSTEPS: int = SIM_HZ // CTRL_HZ
DT_SIM: float = 1.0 / SIM_HZ
DT_CTRL: float = 1.0 / CTRL_HZ
GRAVITY: float = 9.81

# Physical propulsion specs (2807 1300KV + 7" 7040-3, 6S)
MOTOR_XY: float = 0.125
MOTOR_Z: float = 0.020
T_MIN: float = 0.2
T_MAX: float = 12.0
K_M: float = 0.016
K_F: float = 1.5e-5
TAU_M_NOM: float = 0.030

# Exact FLU allocation matrix matching motor_0..3 in quadrotor_cad_exported.xml:
#   motor_0: (+L, -L), CCW (s = -1)
#   motor_1: (-L, +L), CCW (s = -1)
#   motor_2: (+L, +L), CW  (s = +1)
#   motor_3: (-L, -L), CW  (s = +1)
MOTOR_SPIN_SIGNS: np.ndarray = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
B_ALLOC: np.ndarray = np.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [-MOTOR_XY, MOTOR_XY, MOTOR_XY, -MOTOR_XY],
        [-MOTOR_XY, MOTOR_XY, -MOTOR_XY, MOTOR_XY],
        [-K_M, -K_M, K_M, K_M],
    ],
    dtype=np.float64,
)
B_ALLOC_INV: np.ndarray = np.linalg.inv(B_ALLOC)


def fullinertia_to_matrix(fullinertia: Tuple[float, ...] | list[float]) -> np.ndarray:
    """Convert MuJoCo [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] into 3x3 symmetric matrix."""
    ixx, iyy, izz, ixy, ixz, iyz = [float(v) for v in fullinertia]
    return np.array(
        [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ],
        dtype=np.float64,
    )


def load_cad_mass_properties() -> Dict[str, Dict[str, object]]:
    """Load verified SolidWorks FLU mass, CoM, and 3x3 inertia from mass_properties.json."""
    with MASS_PROPERTIES_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    configs = raw["configurations"]
    out: Dict[str, Dict[str, object]] = {}
    for key in ("Bare_Frame", "Dry_UAV_BaseLink", "Full_Sim_Mass"):
        c = configs[key]
        out[key] = {
            "mass_kg": float(c["mass_kg"]),
            "com_m": np.array(c["com_m"], dtype=np.float64),
            "fullinertia_mjcf": np.array(c["fullinertia_mjcf"], dtype=np.float64),
            "inertia_3x3": np.array(c["inertia_matrix_3x3"], dtype=np.float64),
        }
    return out


_CAD_PROPS = load_cad_mass_properties()
DRY_MASS_KG: float = float(_CAD_PROPS["Dry_UAV_BaseLink"]["mass_kg"])
DRY_COM_M: np.ndarray = _CAD_PROPS["Dry_UAV_BaseLink"]["com_m"]  # type: ignore[assignment]
DRY_INERTIA_3X3: np.ndarray = _CAD_PROPS["Dry_UAV_BaseLink"]["inertia_3x3"]  # type: ignore[assignment]
FULL_MASS_KG: float = float(_CAD_PROPS["Full_Sim_Mass"]["mass_kg"])
FULL_COM_M: np.ndarray = _CAD_PROPS["Full_Sim_Mass"]["com_m"]  # type: ignore[assignment]
FULL_INERTIA_3X3: np.ndarray = _CAD_PROPS["Full_Sim_Mass"]["inertia_3x3"]  # type: ignore[assignment]


@dataclass
class ScenarioConfig:
    """Configuration for a MuJoCo 6-DoF flight test scenario."""

    name: str
    trajectory: str = "hover"  # hover | figure8 | helix
    duration_s: float = 8.0
    hover_pos: Tuple[float, float, float] = (0.0, 0.0, 1.5)
    start_pos: Tuple[float, float, float] = (0.0, 0.0, 1.5)
    payload_mass_kg: float = 0.30
    payload_pos_m: Tuple[float, float, float] = (0.035, -0.020, -0.055)
    drop_time_s: float | None = None
    post_drop_mass_kg: float = 0.0
    post_drop_pos_m: Tuple[float, float, float] = (0.035, -0.020, -0.055)
    wind_enabled: bool = False
    wind_mean_w: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    wind_gust_peak_mps: float = 0.0
    wind_turbulence_sigma: float = 0.0
    gust_rate_hz: float = 0.35
    tau_m: float = TAU_M_NOM
    use_imu_noise: bool = False
    seed: int = 42


SCENARIOS: Dict[str, ScenarioConfig] = {
    "nominal_hover": ScenarioConfig(
        name="nominal_hover",
        trajectory="hover",
        duration_s=6.0,
        hover_pos=(0.0, 0.0, 1.5),
        start_pos=(0.0, 0.0, 1.45),
        payload_mass_kg=0.30,
        payload_pos_m=(0.035, -0.020, -0.055),
        wind_enabled=False,
        use_imu_noise=False,
        seed=42,
    ),
    "asymmetric_wind_fig8": ScenarioConfig(
        name="asymmetric_wind_fig8",
        trajectory="figure8",
        duration_s=10.0,
        hover_pos=(0.0, 0.0, 1.5),
        start_pos=(0.0, 0.0, 1.5),
        payload_mass_kg=0.40,
        payload_pos_m=(0.050, -0.032, -0.055),
        wind_enabled=True,
        wind_mean_w=(2.8, -1.8, 0.2),
        wind_gust_peak_mps=9.5,
        wind_turbulence_sigma=1.2,
        gust_rate_hz=0.40,
        tau_m=0.032,
        use_imu_noise=True,
        seed=101,
    ),
    "midflight_drop_gust": ScenarioConfig(
        name="midflight_drop_gust",
        trajectory="figure8",
        duration_s=10.0,
        hover_pos=(0.0, 0.0, 1.5),
        start_pos=(0.0, 0.0, 1.5),
        payload_mass_kg=0.40,
        payload_pos_m=(0.052, -0.032, -0.055),
        drop_time_s=4.5,
        post_drop_mass_kg=0.0,
        wind_enabled=True,
        wind_mean_w=(2.5, 2.2, -0.2),
        wind_gust_peak_mps=10.0,
        wind_turbulence_sigma=1.3,
        gust_rate_hz=0.42,
        tau_m=0.032,
        use_imu_noise=True,
        seed=202,
    ),
}
