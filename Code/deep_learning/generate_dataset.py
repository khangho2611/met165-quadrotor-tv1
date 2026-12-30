"""Generate strictly episode-split 6-DoF wrench dataset from MuJoCo QuadrotorCADEnv.

Zero data leakage guarantee:
- train:       45 episodes (distinct random seeds, trajectories, wind & payload params)
- val:          8 episodes
- test_indist:  8 episodes
- test_ood:    12 episodes (heavier/wider CoM shift up to 0.48 kg & +-5.5 cm,
                            gusts up to 13 m/s, mid-flight drops, BMI088 IMU noise)

Window length L=16, 16-D proprioceptive features:
    [imu_acc(3), imu_gyro(3), R_col12(6), thrust_prev(4)]
Target 6-D ground-truth wrench relative to dry nominal (m0=1.42 kg, J0):
    [f_dist_W(3), tau_dist_B(3)]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.config import DRY_MASS_KG, DT_CTRL, ScenarioConfig
from simulation.controllers import GeometricSE3Controller, SE3ESOController
from simulation.env import QuadrotorCADEnv
from simulation.trajectories import TrajectoryGenerator

WINDOW_LEN: int = 16
FEAT_DIM: int = 16
TARGET_DIM: int = 6


def _sample_episode_config(split: str, ep_id: int, rng: np.random.Generator) -> Tuple[ScenarioConfig, dict]:
    is_ood = split == "test_ood"
    traj_choices = ("figure8", "helix", "hover")
    traj_mode = str(traj_choices[ep_id % 3]) if not is_ood else ("figure8" if ep_id % 2 == 0 else "helix")

    if is_ood:
        payload_m = float(rng.uniform(0.38, 0.48))
        sx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.040, 0.055))
        sy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.032, 0.055))
        drop_t = float(rng.uniform(2.5, 4.8)) if (ep_id % 4 != 0) else None
        wind_mean = (
            float(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 3.6)),
            float(rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 3.4)),
            float(rng.uniform(-0.35, 0.35)),
        )
        gust_peak = float(rng.uniform(10.0, 13.0))
        turb_sigma = float(rng.uniform(1.05, 1.55))
        gust_rate = float(rng.uniform(0.38, 0.55))
        tau_m = float(rng.uniform(0.030, 0.040))
        duration_s = 7.5
        amp_xy = (float(rng.uniform(0.75, 1.05)), float(rng.uniform(0.40, 0.65)))
        amp_z = float(rng.uniform(0.12, 0.25))
        period_s = float(rng.uniform(5.2, 6.8))
    else:
        payload_m = float(rng.uniform(0.0, 0.36))
        sx = float(rng.uniform(-0.040, 0.042))
        sy = float(rng.uniform(-0.032, 0.032))
        drop_t = float(rng.uniform(2.4, 4.5)) if rng.random() < 0.35 else None
        wind_mean = (
            float(rng.uniform(-2.6, 2.6)),
            float(rng.uniform(-2.4, 2.4)),
            float(rng.uniform(-0.25, 0.25)),
        )
        gust_peak = float(rng.uniform(0.0, 9.5))
        turb_sigma = float(rng.uniform(0.25, 1.20))
        gust_rate = float(rng.uniform(0.25, 0.45))
        tau_m = float(rng.uniform(0.025, 0.036))
        duration_s = 6.0
        amp_xy = (float(rng.uniform(0.60, 0.95)), float(rng.uniform(0.35, 0.55)))
        amp_z = float(rng.uniform(0.08, 0.20))
        period_s = float(rng.uniform(5.0, 7.0))

    sc = ScenarioConfig(
        name=f"{split}_ep{ep_id}",
        trajectory=traj_mode,
        duration_s=duration_s,
        hover_pos=(0.0, 0.0, float(rng.uniform(1.35, 1.75))),
        start_pos=(0.0, 0.0, 1.5),
        payload_mass_kg=payload_m,
        payload_pos_m=(sx, sy, -0.055),
        drop_time_s=drop_t,
        post_drop_mass_kg=0.0,
        wind_enabled=True,
        wind_mean_w=wind_mean,
        wind_gust_peak_mps=gust_peak,
        wind_turbulence_sigma=turb_sigma,
        gust_rate_hz=gust_rate,
        tau_m=tau_m,
        use_imu_noise=True,
        seed=10000 + ep_id * 17,
    )
    traj_params = {"amp_xy": amp_xy, "amp_z": amp_z, "period_s": period_s}
    return sc, traj_params


def _rollout_episode(
    env: QuadrotorCADEnv,
    split: str,
    ep_id: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sc, traj_params = _sample_episode_config(split, ep_id, rng)
    env.scenario = sc
    _, state = env.reset(seed=sc.seed)
    env.traj_gen = TrajectoryGenerator(
        mode=sc.trajectory,
        center=sc.hover_pos,
        amp_xy=traj_params["amp_xy"],
        amp_z=traj_params["amp_z"],
        period_s=traj_params["period_s"],
    )
    state = env.get_state()

    # Alternate between SE3 and SE3+ESO pilots for diverse closed-loop wrench excitation
    ctrl = SE3ESOController() if (ep_id % 2 == 0) else GeometricSE3Controller()
    ctrl.reset()

    feats: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    innovs: List[float] = []

    n_steps = int(round(sc.duration_s / DT_CTRL))
    for _ in range(n_steps):
        out = ctrl.compute_control(state, dt=DT_CTRL)
        thrust_cmd = np.asarray(out["thrust"], dtype=np.float64)
        _, _, terminated, truncated, state = env.step(thrust_cmd)

        R = np.asarray(state["R"], dtype=np.float64)
        imu_acc = np.asarray(state["imu_acc"], dtype=np.float64)
        imu_gyro = np.asarray(state["imu_gyro"], dtype=np.float64)
        t_cmd = np.asarray(state["thrust_cmd"], dtype=np.float64)
        wrench_true = np.asarray(state["wrench_true"], dtype=np.float64)

        feat = np.concatenate([imu_acc, imu_gyro, R[:, 0], R[:, 1], t_cmd]).astype(np.float32)
        acc_nom_b = np.array([0.0, 0.0, float(np.sum(t_cmd)) / DRY_MASS_KG], dtype=np.float64)
        innov = float(np.linalg.norm(imu_acc - acc_nom_b))

        feats.append(feat)
        targets.append(wrench_true.astype(np.float32))
        innovs.append(innov)

        if terminated or truncated:
            break

    feat_arr = np.stack(feats, axis=0)
    tgt_arr = np.stack(targets, axis=0)
    inn_arr = np.asarray(innovs, dtype=np.float32)

    # Build causal sliding windows of length L=16 within THIS episode only
    n_valid = len(feat_arr) - WINDOW_LEN + 1
    if n_valid <= 0:
        return (
            np.zeros((0, WINDOW_LEN, FEAT_DIM), dtype=np.float32),
            np.zeros((0, TARGET_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )

    X_ep = np.stack([feat_arr[i : i + WINDOW_LEN] for i in range(n_valid)], axis=0)
    Y_ep = tgt_arr[WINDOW_LEN - 1 :]
    I_ep = inn_arr[WINDOW_LEN - 1 :]
    E_ep = np.full(n_valid, ep_id, dtype=np.int64)
    return X_ep, Y_ep, E_ep, I_ep


def generate_dataset(
    out_path: Path,
    n_train: int = 45,
    n_val: int = 8,
    n_test_indist: int = 8,
    n_test_ood: int = 12,
    seed: int = 2026,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    splits = [
        ("train", n_train),
        ("val", n_val),
        ("test_indist", n_test_indist),
        ("test_ood", n_test_ood),
    ]

    t0 = time.perf_counter()
    env = QuadrotorCADEnv(scenario="nominal_hover", action_mode="thrust")
    arrays: Dict[str, np.ndarray] = {}
    ep_counter = 0
    stats: Dict[str, Dict[str, object]] = {}

    for split_name, count in splits:
        xs, ys, es, ins = [], [], [], []
        for _ in range(count):
            x_ep, y_ep, e_ep, i_ep = _rollout_episode(env, split_name, ep_counter, rng)
            xs.append(x_ep)
            ys.append(y_ep)
            es.append(e_ep)
            ins.append(i_ep)
            ep_counter += 1
        X_sp = np.concatenate(xs, axis=0)
        Y_sp = np.concatenate(ys, axis=0)
        E_sp = np.concatenate(es, axis=0)
        I_sp = np.concatenate(ins, axis=0)
        arrays[f"{split_name}_X"] = X_sp
        arrays[f"{split_name}_Y"] = Y_sp
        arrays[f"{split_name}_ep"] = E_sp
        arrays[f"{split_name}_innov"] = I_sp
        stats[split_name] = {
            "episodes": int(len(np.unique(E_sp))),
            "windows": int(len(X_sp)),
            "force_std_N": [round(float(v), 3) for v in Y_sp[:, :3].std(axis=0)],
            "torque_std_Nm": [round(float(v), 4) for v in Y_sp[:, 3:].std(axis=0)],
        }
        print(
            f"[{split_name:11s}] episodes={stats[split_name]['episodes']} windows={stats[split_name]['windows']} "
            f"f_std={stats[split_name]['force_std_N']} tau_std={stats[split_name]['torque_std_Nm']}",
            flush=True,
        )

    env.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    elapsed_s = time.perf_counter() - t0
    stats["meta"] = {
        "out_path": str(out_path),
        "window_len": WINDOW_LEN,
        "feat_dim": FEAT_DIM,
        "target_dim": TARGET_DIM,
        "elapsed_s": round(elapsed_s, 2),
    }
    print("Saved dataset:", json.dumps(stats, indent=2))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate strictly episode-split 6-DoF wrench dataset")
    parser.add_argument("--out", type=Path, default=DL_DIR / "data" / "wrench_dataset.npz")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    generate_dataset(out_path=args.out, seed=args.seed)


if __name__ == "__main__":
    main()
