"""Shared 6-DoF wrench observers and loader for MET165 Quadrotor Deep Learning.

Model keys (frozen order):
    ("physics", "mlp", "gru", "tcn", "pi_tcn")

Feature vector (16D) at 100 Hz (dt = 0.01 s):
    [imu_acc(3), imu_gyro(3), R[:,0](3), R[:,1](3), thrust_cmd(4)]

Target wrench (6D) relative to dry nominal (m0, J0) at dry CoM:
    [f_dist_W_x, f_dist_W_y, f_dist_W_z, tau_dist_B_x, tau_dist_B_y, tau_dist_B_z]
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from simulation.config import B_ALLOC, DRY_INERTIA_3X3, DRY_MASS_KG, DT_CTRL
except ImportError:
    from Code.simulation.config import B_ALLOC, DRY_INERTIA_3X3, DRY_MASS_KG, DT_CTRL

MODEL_KEYS: Tuple[str, ...] = ("physics", "mlp", "gru", "tcn", "pi_tcn")
LEARNED_MODEL_KEYS: Tuple[str, ...] = ("mlp", "gru", "tcn", "pi_tcn")

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "physics": "Newton-Euler",
    "mlp": "MLP",
    "gru": "GRU",
    "tcn": "Causal TCN",
    "pi_tcn": "Physics-Informed Causal TCN",
}

LOG_STD_MIN: float = -2.6
LOG_STD_MAX: float = 2.5

WINDOW_LEN: int = 16
IN_DIM: int = 16
OUT_DIM: int = 6

_B_TAU_NP: np.ndarray = np.asarray(B_ALLOC[1:4, :], dtype=np.float32)
_J0_NP: np.ndarray = np.asarray(DRY_INERTIA_3X3, dtype=np.float32)
_DRY_MASS_FLOAT: float = float(DRY_MASS_KG)
_DT_FLOAT: float = float(DT_CTRL)


def _bound_log_std(raw_log_std: torch.Tensor) -> torch.Tensor:
    """Smoothly map unconstrained network output into [LOG_STD_MIN, LOG_STD_MAX]."""
    half = 0.5 * (LOG_STD_MAX - LOG_STD_MIN)
    mid = 0.5 * (LOG_STD_MAX + LOG_STD_MIN)
    return mid + half * torch.tanh(raw_log_std / max(half, 1.0))


def heteroscedastic_wrench_loss(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    target: torch.Tensor,
    nll_weight: float = 0.35,
    huber_weight: float = 1.0,
    huber_delta: float = 1.0,
    channel_scales: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Combined heteroscedastic Gaussian NLL + Huber loss across 6-DoF wrench channels."""
    if channel_scales is None:
        scales = torch.tensor(
            [1.0, 1.0, 1.0, 0.12, 0.12, 0.15],
            dtype=mean.dtype,
            device=mean.device,
        )
    else:
        scales = channel_scales.to(dtype=mean.dtype, device=mean.device).clamp(min=1e-4)

    err = (target - mean) / scales
    log_std_scaled = log_std - torch.log(scales)
    std_scaled = torch.exp(log_std_scaled).clamp(min=1e-4)

    nll = 0.5 * (2.0 * log_std_scaled + (err / std_scaled) ** 2)
    huber = F.smooth_l1_loss(
        mean / scales,
        target / scales,
        beta=huber_delta,
        reduction="none",
    )
    return (nll_weight * nll + huber_weight * huber).mean()


def compute_causal_physics(
    x: torch.Tensor,
    dry_mass: Union[float, torch.Tensor],
    j0: torch.Tensor,
    b_tau: torch.Tensor,
    dt: float = _DT_FLOAT,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute causal Newton-Euler disturbance wrench and 4-tap causal smoothed anchor.

    Args:
        x: Proprioceptive window tensor of shape (B, L, 16):
           [acc_b(3), omega_b(3), r1(3), r2(3), thrust(4)].
        dry_mass: Dry nominal mass [kg] (scalar or 0-d tensor).
        j0: Dry nominal inertia tensor of shape (3, 3) [kg*m^2].
        b_tau: Torque allocation submatrix B_ALLOC[1:4, :] of shape (3, 4).
        dt: Control timestep [s].

    Returns:
        (phys, anchor): Both shape (B, L, 6) = [f_dist_W(3), tau_dist_B(3)].
    """
    if x.ndim != 3 or x.shape[-1] != 16:
        raise ValueError(f"Expected input tensor shape (B, L, 16), got {tuple(x.shape)}")

    acc_b = x[..., 0:3]
    omega_b = x[..., 3:6]
    r1 = x[..., 6:9]
    r2 = x[..., 9:12]
    r3 = torch.linalg.cross(r1, r2, dim=-1)

    # Rotate body acceleration to world frame: R @ v_b = r1*vx + r2*vy + r3*vz
    acc_w = r1 * acc_b[..., 0:1] + r2 * acc_b[..., 1:2] + r3 * acc_b[..., 2:3]
    thrust = x[..., 12:16]
    f_nom_z = thrust.sum(dim=-1, keepdim=True)
    f_nom_w = r3 * f_nom_z
    f_phys_w = dry_mass * acc_w - f_nom_w

    # Causal finite-difference angular acceleration (zero at t=0)
    domega = torch.zeros_like(omega_b)
    if omega_b.shape[1] > 1:
        domega[:, 1:, :] = (omega_b[:, 1:, :] - omega_b[:, :-1, :]) / float(dt)

    j0_t = j0.to(dtype=x.dtype, device=x.device).t()
    b_tau_t = b_tau.to(dtype=x.dtype, device=x.device).t()
    j_omega = torch.matmul(omega_b, j0_t)
    j_alpha = torch.matmul(domega, j0_t)
    tau_nom_b = torch.matmul(thrust, b_tau_t)
    tau_phys_b = j_alpha + torch.linalg.cross(omega_b, j_omega, dim=-1) - tau_nom_b

    phys = torch.cat([f_phys_w, tau_phys_b], dim=-1)  # (B, L, 6)

    # Strictly causal 4-tap moving-average anchor (left-only replicate pad of 3 steps)
    phys_t = phys.transpose(1, 2)
    phys_pad = F.pad(phys_t, (3, 0), mode="replicate")
    anchor_t = F.avg_pool1d(phys_pad, kernel_size=4, stride=1)
    return phys, anchor_t.transpose(1, 2)


def _validate_numpy_window(x_window: np.ndarray) -> Tuple[np.ndarray, bool]:
    arr = np.asarray(x_window, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape != (WINDOW_LEN, IN_DIM):
            raise ValueError(
                f"Expected single window shape ({WINDOW_LEN}, {IN_DIM}), got {arr.shape}"
            )
        return arr[None, :, :], True
    if arr.ndim == 3:
        if arr.shape[1] != WINDOW_LEN or arr.shape[2] != IN_DIM:
            raise ValueError(
                f"Expected batched window shape (N, {WINDOW_LEN}, {IN_DIM}), got {arr.shape}"
            )
        return arr, False
    raise ValueError(
        f"Expected input array with 2 or 3 dims (16, 16) or (N, 16, 16), got shape {arr.shape}"
    )


class BaseObserver(nn.Module):
    """Common interface for all physics and learned 6-DoF wrench observers."""

    model_key: str = "base"

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def predict_numpy(self, x_window: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        raise NotImplementedError


class PhysicsNewtonEulerObserver(BaseObserver):
    """Unlearned instantaneous Newton-Euler wrench estimator (0 learned parameters).

    Uses the last timestep of the input window with causal backward finite difference
    for angular acceleration: domega = (omega_b[-1] - omega_b[-2]) / dt.
    """

    model_key: str = "physics"

    def __init__(
        self,
        dry_mass_kg: float = _DRY_MASS_FLOAT,
        dry_inertia_3x3: np.ndarray = _J0_NP,
        b_tau: np.ndarray = _B_TAU_NP,
        dt: float = _DT_FLOAT,
    ) -> None:
        super().__init__()
        self.dt = float(dt)
        self.register_buffer("dry_mass", torch.tensor(float(dry_mass_kg), dtype=torch.float32))
        self.register_buffer("j0", torch.from_numpy(np.asarray(dry_inertia_3x3, dtype=np.float32)))
        self.register_buffer("b_tau", torch.from_numpy(np.asarray(b_tau, dtype=np.float32)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phys, _ = compute_causal_physics(x, self.dry_mass, self.j0, self.b_tau, dt=self.dt)
        return phys[:, -1, :]

    @torch.no_grad()
    def predict_numpy(self, x_window: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        arr, single = _validate_numpy_window(x_window)
        t_in = torch.from_numpy(arr).to(self.dry_mass.device)
        mean = self.forward(t_in).cpu().numpy().astype(np.float32, copy=False)
        if single:
            return mean[0], None
        return mean, None


class _LearnedWrenchObserver(BaseObserver):
    """Shared normalization buffers and heteroscedastic projection for learned observers."""

    def __init__(self, in_dim: int = IN_DIM, out_dim: int = OUT_DIM) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.register_buffer("x_mean", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("x_std", torch.ones(self.in_dim, dtype=torch.float32))
        self.register_buffer("y_mean", torch.zeros(self.out_dim, dtype=torch.float32))
        self.register_buffer("y_std", torch.ones(self.out_dim, dtype=torch.float32))

    def set_normalizer(
        self,
        x_mean: Union[np.ndarray, torch.Tensor],
        x_std: Union[np.ndarray, torch.Tensor],
        y_mean: Union[np.ndarray, torch.Tensor],
        y_std: Union[np.ndarray, torch.Tensor],
    ) -> None:
        """Store training-split feature and wrench statistics inside module buffers."""
        xm = torch.as_tensor(x_mean, dtype=torch.float32, device=self.x_mean.device)
        xs = torch.as_tensor(x_std, dtype=torch.float32, device=self.x_std.device).clamp(min=1e-4)
        ym = torch.as_tensor(y_mean, dtype=torch.float32, device=self.y_mean.device)
        ys = torch.as_tensor(y_std, dtype=torch.float32, device=self.y_std.device).clamp(min=1e-4)
        self.x_mean.copy_(xm)
        self.x_std.copy_(xs)
        self.y_mean.copy_(ym)
        self.y_std.copy_(ys)

    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.x_mean) / self.x_std

    def _split_head(self, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean_norm, raw_log_std = torch.chunk(raw, 2, dim=-1)
        log_std_norm = _bound_log_std(raw_log_std)
        mean = mean_norm * self.y_std + self.y_mean
        log_std = log_std_norm + torch.log(self.y_std)
        return mean, log_std

    @torch.no_grad()
    def predict_numpy(self, x_window: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Single-step or batched NumPy inference returning (mean, std)."""
        was_training = self.training
        self.eval()
        arr, single = _validate_numpy_window(x_window)
        t_in = torch.from_numpy(arr).to(self.x_mean.device)
        mean, log_std = self.forward(t_in)
        std = torch.exp(log_std)
        m_np = mean.cpu().numpy().astype(np.float32, copy=False)
        s_np = std.cpu().numpy().astype(np.float32, copy=False)
        if was_training:
            self.train()
        if single:
            return m_np[0], s_np[0]
        return m_np, s_np


class MLPWrenchObserver(_LearnedWrenchObserver):
    """Flattened-window residual MLP baseline for 6-DoF wrench estimation."""

    model_key: str = "mlp"

    def __init__(
        self,
        in_dim: int = IN_DIM,
        seq_len: int = WINDOW_LEN,
        out_dim: int = OUT_DIM,
        hidden_dim: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        self.seq_len = int(seq_len)
        flat_dim = self.in_dim * self.seq_len
        self.in_proj = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 2 * self.out_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = self._normalize_input(x)
        h = self.in_proj(xn.reshape(xn.shape[0], -1))
        h = F.silu(h + self.block1(h))
        h = F.silu(h + self.block2(h))
        return self._split_head(self.head(h))


class GRUWrenchObserver(_LearnedWrenchObserver):
    """2-layer GRU temporal wrench observer with heteroscedastic output head."""

    model_key: str = "gru"

    def __init__(
        self,
        in_dim: int = IN_DIM,
        out_dim: int = OUT_DIM,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        self.stem = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * self.out_dim),
        )

    def forward_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return strictly causal predictions (mean, log_std) at every timestep (B, L, 6)."""
        xn = self._normalize_input(x)
        s = self.stem(xn)
        seq_out, _ = self.gru(s)
        h = self.out_norm(seq_out + s)
        return self._split_head(self.head(h))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = self._normalize_input(x)
        s = self.stem(xn)
        seq_out, _ = self.gru(s)
        h = self.out_norm(seq_out[:, -1, :] + s[:, -1, :])
        return self._split_head(self.head(h))


class CausalConv1d(nn.Module):
    """Strict causal 1D convolution using left-only zero padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 4,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=0,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class CausalTCNBlock(nn.Module):
    """Single-conv dilated causal 1D-Conv residual block (strictly causal)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 4,
        dilation: int = 1,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.conv = CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.conv(x)))
        return F.silu(x + h)


class PureCausalTCNWrenchObserver(_LearnedWrenchObserver):
    """Pure dilated Causal TCN (NO physics anchor, 16 normalized inputs only).

    Uses the exact same 3-block dilated causal 1D-Conv backbone (channels=36,
    kernel_size=4, dilations=(1, 2, 4), left-only pad, residual connections)
    as PhysicsInformedCausalTCNWrenchObserver for a clean ablation.
    """

    model_key: str = "tcn"

    def __init__(
        self,
        in_dim: int = IN_DIM,
        out_dim: int = OUT_DIM,
        channels: int = 36,
        kernel_size: int = 4,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.08,
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)
        self.in_proj = nn.Conv1d(self.in_dim, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                CausalTCNBlock(
                    channels=channels,
                    kernel_size=self.kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
                for d in self.dilations
            ]
        )
        self.out_norm = nn.LayerNorm(channels)
        self.head = nn.Sequential(
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, 2 * self.out_dim),
        )

    @property
    def receptive_field(self) -> int:
        return 1 + sum((self.kernel_size - 1) * d for d in self.dilations)

    def _encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        xn = self._normalize_input(x)
        h = F.silu(self.in_proj(xn.transpose(1, 2)))
        for block in self.blocks:
            h = block(h)
        return h

    def forward_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._encode_sequence(x)
        raw = self.head(self.out_norm(h.transpose(1, 2)))
        return self._split_head(raw)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._encode_sequence(x)
        raw_last = self.head(self.out_norm(h[:, :, -1]))
        return self._split_head(raw_last)


class PhysicsInformedCausalTCNWrenchObserver(_LearnedWrenchObserver):
    """Physics-Informed 3-block dilated Causal TCN (16 inputs + causal Newton-Euler anchor).

    Concatenates [x_norm(16), phys_norm(6)] -> 22-D into the exact same 3-block dilated
    causal backbone as PureCausalTCNWrenchObserver, predicting residual delta and
    heteroscedastic log_std over the 4-tap causal smoothed physics anchor.
    """

    model_key: str = "pi_tcn"

    def __init__(
        self,
        in_dim: int = IN_DIM,
        out_dim: int = OUT_DIM,
        channels: int = 36,
        kernel_size: int = 4,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.08,
        dry_mass_kg: float = _DRY_MASS_FLOAT,
        dry_inertia_3x3: np.ndarray = _J0_NP,
        b_tau: np.ndarray = _B_TAU_NP,
        dt: float = _DT_FLOAT,
    ) -> None:
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)
        self.dt = float(dt)

        self.register_buffer("dry_mass", torch.tensor(float(dry_mass_kg), dtype=torch.float32))
        self.register_buffer("j0", torch.from_numpy(np.asarray(dry_inertia_3x3, dtype=np.float32)))
        self.register_buffer("b_tau", torch.from_numpy(np.asarray(b_tau, dtype=np.float32)))

        self.in_proj = nn.Conv1d(self.in_dim + self.out_dim, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                CausalTCNBlock(
                    channels=channels,
                    kernel_size=self.kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
                for d in self.dilations
            ]
        )
        self.out_norm = nn.LayerNorm(channels)
        self.head = nn.Sequential(
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, 2 * self.out_dim),
        )

    @property
    def receptive_field(self) -> int:
        return 1 + sum((self.kernel_size - 1) * d for d in self.dilations)

    def _encode_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = self._normalize_input(x)
        phys, anchor = compute_causal_physics(x, self.dry_mass, self.j0, self.b_tau, dt=self.dt)
        phys_norm = (phys - self.y_mean) / self.y_std
        feat = torch.cat([xn, phys_norm], dim=-1)
        h = F.silu(self.in_proj(feat.transpose(1, 2)))
        for block in self.blocks:
            h = block(h)
        return h, anchor

    def forward_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, anchor = self._encode_sequence(x)
        raw = self.head(self.out_norm(h.transpose(1, 2)))
        delta_norm, raw_log_std = torch.chunk(raw, 2, dim=-1)
        log_std_norm = _bound_log_std(raw_log_std)
        mean = anchor + delta_norm * self.y_std
        log_std = log_std_norm + torch.log(self.y_std)
        return mean, log_std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, anchor = self._encode_sequence(x)
        raw_last = self.head(self.out_norm(h[:, :, -1]))
        delta_norm, raw_log_std = torch.chunk(raw_last, 2, dim=-1)
        log_std_norm = _bound_log_std(raw_log_std)
        mean = anchor[:, -1, :] + delta_norm * self.y_std
        log_std = log_std_norm + torch.log(self.y_std)
        return mean, log_std


def build_observer(name: str) -> BaseObserver:
    """Instantiate an untrained observer by canonical model key."""
    if name not in MODEL_KEYS:
        raise ValueError(f"Unknown model key {name!r}; expected one of {MODEL_KEYS}")
    if name == "physics":
        return PhysicsNewtonEulerObserver()
    if name == "mlp":
        return MLPWrenchObserver()
    if name == "gru":
        return GRUWrenchObserver()
    if name == "tcn":
        return PureCausalTCNWrenchObserver()
    if name == "pi_tcn":
        return PhysicsInformedCausalTCNWrenchObserver()
    raise AssertionError(f"Unhandled model key: {name!r}")


def load_observer(
    name: str,
    model_dir: Union[str, Path] = "Model",
    device: str = "cpu",
) -> BaseObserver:
    """Load an observer by canonical key from ``model_dir/{name}.pt``."""
    model = build_observer(name)
    if name == "physics":
        return model.to(device).eval()

    ckpt_path = Path(model_dir) / f"{name}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found for model {name!r}: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()
