"""MuJoCo 6-DoF Simulation Package for SolidWorks 354mm Quadrotor (WORP-CBF Stage 1)."""

from .config import (
    B_ALLOC,
    B_ALLOC_INV,
    CTRL_HZ,
    DT_CTRL,
    DT_SIM,
    MOTOR_SPIN_SIGNS,
    SCENARIOS,
    SIM_HZ,
    ScenarioConfig,
    load_cad_mass_properties,
)
from .controllers import (
    CascadedPIDController,
    GeometricSE3Controller,
    PrioritizedHOCBFQPFilter,
    SE3ESOController,
    SE3INDIController,
)
from .env import QuadrotorCADEnv, build_runtime_mjcf_xml, compute_steiner_composite_inertia

__all__ = [
    "B_ALLOC",
    "B_ALLOC_INV",
    "CTRL_HZ",
    "DT_CTRL",
    "DT_SIM",
    "MOTOR_SPIN_SIGNS",
    "SCENARIOS",
    "SIM_HZ",
    "ScenarioConfig",
    "load_cad_mass_properties",
    "CascadedPIDController",
    "GeometricSE3Controller",
    "PrioritizedHOCBFQPFilter",
    "SE3ESOController",
    "SE3INDIController",
    "QuadrotorCADEnv",
    "build_runtime_mjcf_xml",
    "compute_steiner_composite_inertia",
]
