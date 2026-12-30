"""Rigorous multi-seed closed-loop feedforward evaluation on CAD V3.

Tests 10 fresh paired flight seeds in ID and 10 fresh paired flight seeds in OOD:
  - SE3 bare                (no disturbance feedforward)
  - SE3 + Newton-Euler      (full 6-DoF raw causal NE, alpha=0.25)
  - SE3 + NE (force only)   (tests root cause: removes noisy d(omega)/dt torque loop)
  - SE3 + MLP V3 (3 seeds)  (training seeds 42, 43, 44 x 10 flights = 30 rollouts/regime)
  - SE3 + ESO               (built-in classical Extended State Observer)

Saves:
  THANHVIEN1/closed_loop_multiseed_v3.csv
  THANHVIEN1/closed_loop_multiseed_v3.png
"""

from __future__ import annotations

import csv
import sys
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Code"))

from observers import build_observer, load_observer
from simulation.config import DT_CTRL, ScenarioConfig
from simulation.controllers import GeometricSE3Controller, SE3ESOController
from simulation.lab_scene import LabQuadrotorEnv
from simulation.trajectories import TrajectoryGenerator

OUT_DIR = Path(__file__).resolve().parent
OUT_CSV = OUT_DIR / "closed_loop_multiseed_v3.csv"
OUT_PNG = OUT_DIR / "closed_loop_multiseed_v3.png"
MODEL_DIR = ROOT / "Model_v3"


def load_mlp_ckpt(ckpt_path: Path):
    model = build_observer("mlp")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model.load_state_dict(sd, strict=True)
    return model.eval()


def run_one(env: LabQuadrotorEnv, sc: ScenarioConfig, mode: str, obs_phy, obs_mlp=None, alpha: float = 0.25) -> dict:
    env.scenario = sc
    _, state = env.reset(seed=sc.seed)
    env.traj_gen = TrajectoryGenerator(
        mode="figure8", center=sc.hover_pos, amp_xy=(0.75, 0.45), amp_z=0.12, period_s=6.0
    )
    state = env.get_state()

    ctrl_se3 = GeometricSE3Controller()
    ctrl_eso = SE3ESOController()
    ctrl_se3.reset()
    ctrl_eso.reset()
    buf: deque[np.ndarray] = deque(maxlen=16)

    f_ff = np.zeros(3, dtype=np.float64)
    t_ff = np.zeros(3, dtype=np.float64)

    pos_errs, tilts = [], []
    crashed = False

    for _ in range(int(round(sc.duration_s / DT_CTRL))):
        if mode == "SE3 trần":
            u = np.asarray(ctrl_se3.compute_control(state, dt=DT_CTRL)["thrust"], dtype=np.float64)
        elif mode == "SE3 + ESO":
            u = np.asarray(ctrl_eso.compute_control(state, dt=DT_CTRL)["thrust"], dtype=np.float64)
        else:
            if len(buf) == 16:
                win = np.stack(buf, axis=0)[None, :, :]
                obs = obs_mlp if mode == "SE3 + MLP V3" else obs_phy
                pred, _ = obs.predict_numpy(win)
                f_raw = np.clip(pred[0, :3].astype(np.float64), -14.0, 14.0)
                t_raw = np.zeros(3, dtype=np.float64) if mode == "SE3 + NE (chỉ bù F)" else np.clip(pred[0, 3:].astype(np.float64), -1.2, 1.2)
                f_ff = (1.0 - alpha) * f_ff + alpha * f_raw
                t_ff = (1.0 - alpha) * t_ff + alpha * t_raw
            u = np.asarray(
                ctrl_se3.compute_control(state, f_ff_w=f_ff, tau_ff_b=t_ff, dt=DT_CTRL)["thrust"],
                dtype=np.float64,
            )

        _, _, term, trunc, state = env.step(u)
        R = np.asarray(state["R"], dtype=np.float64)
        buf.append(
            np.concatenate([state["imu_acc"], state["imu_gyro"], R[:, 0], R[:, 1], state["thrust_cmd"]]).astype(np.float32)
        )
        pos_errs.append(float(np.linalg.norm(state["pos"] - state["ref"]["pos"])) * 100.0)
        tilts.append(float(state["tilt_deg"]))
        if term:
            crashed = True
            break
        if trunc:
            break

    pe = np.asarray(pos_errs)
    return {
        "rmse_cm": float(np.sqrt(np.mean(pe ** 2))),
        "max_cm": float(np.max(pe)),
        "max_tilt_deg": float(np.max(tilts)),
        "crashed": int(crashed),
        "steps": int(len(pe)),
    }


def make_scenario(regime: str, flight_seed: int) -> ScenarioConfig:
    rng = np.random.default_rng(flight_seed)
    if regime == "ID":
        return ScenarioConfig(
            name=f"id_{flight_seed}",
            trajectory="figure8",
            duration_s=6.0,
            hover_pos=(0.0, 0.0, 1.5),
            start_pos=(0.0, 0.0, 1.5),
            payload_mass_kg=float(rng.uniform(0.15, 0.35)),
            payload_pos_m=(float(rng.uniform(-0.025, 0.025)), float(rng.uniform(-0.025, 0.025)), -0.055),
            drop_time_s=float(rng.uniform(2.2, 3.6)),
            post_drop_mass_kg=0.0,
            wind_enabled=True,
            wind_mean_w=(float(rng.uniform(-2.4, 2.4)), float(rng.uniform(-2.2, 2.2)), 0.0),
            wind_gust_peak_mps=float(rng.uniform(5.0, 9.5)),
            wind_turbulence_sigma=float(rng.uniform(0.4, 1.0)),
            use_imu_noise=True,
            seed=flight_seed,
        )
    return ScenarioConfig(
        name=f"ood_{flight_seed}",
        trajectory="figure8",
        duration_s=6.0,
        hover_pos=(0.0, 0.0, 1.5),
        start_pos=(0.0, 0.0, 1.5),
        payload_mass_kg=float(rng.uniform(0.38, 0.48)),
        payload_pos_m=(
            float(rng.choice([-1.0, 1.0]) * rng.uniform(0.040, 0.055)),
            float(rng.choice([-1.0, 1.0]) * rng.uniform(0.032, 0.050)),
            -0.055,
        ),
        drop_time_s=float(rng.uniform(2.2, 3.6)),
        post_drop_mass_kg=0.0,
        wind_enabled=True,
        wind_mean_w=(float(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 3.5)), float(rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 3.2)), 0.0),
        wind_gust_peak_mps=float(rng.uniform(10.0, 13.0)),
        wind_turbulence_sigma=float(rng.uniform(1.0, 1.5)),
        use_imu_noise=True,
        seed=flight_seed,
    )


def main() -> None:
    t0 = time.perf_counter()
    obs_phy = load_observer("physics", model_dir=str(MODEL_DIR), device="cpu")
    mlp_models = [
        (42, load_mlp_ckpt(MODEL_DIR / "mlp.pt")),
        (43, load_mlp_ckpt(MODEL_DIR / "mlp_s43.pt")),
        (44, load_mlp_ckpt(MODEL_DIR / "mlp_s44.pt")),
    ]

    flight_seeds = {
        "ID": list(range(90001, 90011)),   # 10 fresh ID flights
        "OOD": list(range(95001, 95011)),  # 10 fresh OOD flights
    }
    modes = [
        "SE3 trần",
        "SE3 + Newton-Euler",
        "SE3 + NE (chỉ bù F)",
        "SE3 + MLP V3",
        "SE3 + ESO",
    ]

    env = LabQuadrotorEnv(scenario="nominal_hover", action_mode="thrust")
    rows = []

    try:
        for regime, seeds in flight_seeds.items():
            for fs in seeds:
                sc = make_scenario(regime, fs)
                for mode in modes:
                    if mode == "SE3 + MLP V3":
                        for m_seed, obs_m in mlp_models:
                            r = run_one(env, sc, mode, obs_phy, obs_mlp=obs_m)
                            rows.append({"regime": regime, "flight_seed": fs, "mode": mode, "model_seed": str(m_seed), **r})
                    else:
                        r = run_one(env, sc, mode, obs_phy)
                        rows.append({"regime": regime, "flight_seed": fs, "mode": mode, "model_seed": "-", **r})
    finally:
        env.close()

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nCompleted {len(rows)} rollouts in {time.perf_counter()-t0:.1f}s -> {OUT_CSV}\n")
    summary = {}
    for regime in ("ID", "OOD"):
        print(f"=== {regime} ({len(flight_seeds[regime])} chuyến bay mới; MLP x 3 train seeds = 30 lượt) ===")
        for mode in modes:
            sub = [r for r in rows if r["regime"] == regime and r["mode"] == mode]
            arr = np.array([r["rmse_cm"] for r in sub], dtype=float)
            crashes = sum(r["crashed"] for r in sub)
            tilts = np.array([r["max_tilt_deg"] for r in sub], dtype=float)
            summary[(regime, mode)] = (arr, crashes)
            print(
                f"  {mode:20s} | RMSE={arr.mean():5.2f}±{arr.std():5.2f} cm | "
                f"med={np.median(arr):5.2f} | min..max={arr.min():5.2f}..{arr.max():5.2f} | "
                f"tilt_max={tilts.max():4.1f}° | crash={crashes}/{len(sub)}"
            )
        print()

    # Plot clean dark-studio boxplot + crash count
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=130, facecolor="#11151c", sharey=False)
    palette = ["#94a3b8", "#2ed6fa", "#38bdf8", "#ff8524", "#4cd4a3"]
    short_labels = ["SE3\ntrần", "SE3 +\nNE (6D)", "SE3 +\nNE (chỉ F)", "SE3 +\nMLP (3s)", "SE3 +\nESO"]

    for ax, regime, title in (
        (axes[0], "ID", "Trong vùng học (ID) — 10 chuyến bay mới"),
        (axes[1], "OOD", "Ngoài vùng học (OOD) — 10 chuyến bay gió mạnh + tải nặng"),
    ):
        ax.set_facecolor("#191f2a")
        data = [summary[(regime, m)][0] for m in modes]
        crashes = [summary[(regime, m)][1] for m in modes]
        ns = [len(d) for d in data]

        bp = ax.boxplot(
            data,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "#fff", "markeredgecolor": "#111", "markersize": 5.5},
            medianprops={"color": "#111", "linewidth": 1.6},
            whiskerprops={"color": "#cbd5e1"},
            capprops={"color": "#cbd5e1"},
        )
        for patch, col in zip(bp["boxes"], palette):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)

        rng_j = np.random.default_rng(0)
        for idx, (arr, col, cr, n) in enumerate(zip(data, palette, crashes, ns), start=1):
            jx = idx + rng_j.uniform(-0.14, 0.14, len(arr))
            ax.scatter(jx, arr, color=col, edgecolors="#0b0e13", s=24, alpha=0.85, zorder=4)
            ymax = float(np.max(arr))
            lbl = f"μ={arr.mean():.1f}\ncrash {cr}/{n}" if cr > 0 else f"μ={arr.mean():.1f}"
            ax.text(idx, ymax + (2.5 if regime == "ID" else 3.5), lbl, ha="center", va="bottom",
                    fontsize=8.2, color="#f4a493" if cr > 0 else "#eef2f8", fontweight="bold")

        ax.set_xticks(range(1, len(modes) + 1))
        ax.set_xticklabels(short_labels, fontsize=8.8)
        ax.set_ylabel("RMSE sai số vị trí (cm) — càng thấp càng tốt")
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#eef2f8")
        top_lim = max(float(np.max(a)) for a in data)
        ax.set_ylim(0, top_lim * 1.26)
        ax.grid(axis="y", alpha=0.22)

    fig.suptitle(
        "SO SÁNH KHÉP KÍN ĐA SEED TRÊN CAD V3 (140 LƯỢT BAY · ID: 10 CHUYẾN, OOD: 10 CHUYẾN, MLP × 3 SEEDS)",
        fontsize=12.2, fontweight="bold", color="#f2f5fa",
    )
    fig.text(
        0.5, 0.01,
        "Hình thoi trắng = mean · Vạch đen = median · Feedforward lọc thông thấp α=0.25, kẹp ±14 N / ±1.2 N·m · SE3+NE (chỉ F) tắt phản hồi mô-men dω/dt nhiễu",
        ha="center", fontsize=8.3, color="#9ba6b8",
    )
    fig.savefig(OUT_PNG, bbox_inches="tight", facecolor="#11151c")
    plt.close(fig)
    print(f"[SAVED] {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
