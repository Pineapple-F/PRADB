from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import torch


# Official chronological window and grid specifications for the 8 Time-IMM benchmarks (Table 1).
# All model architecture and training hyperparameters are strictly unified across all 8 datasets.
DATASET_SPECS = {
    "CESNET": {"time_unit": "days", "history": 7, "pred_window": 7, "data_stride": 7, "grid_len": 161},
    "ClusterTrace": {"time_unit": "hours", "history": 12, "pred_window": 12, "data_stride": 12, "grid_len": 228},
    "GDELT": {"time_unit": "days", "history": 14, "pred_window": 14, "data_stride": 14, "grid_len": 292},
    "ILINet": {"time_unit": "weeks", "history": 36, "pred_window": 36, "data_stride": 4, "grid_len": 37},
    "RepoHealth": {"time_unit": "days", "history": 31, "pred_window": 31, "data_stride": 31, "grid_len": 31},
    "StudentLife": {"time_unit": "days", "history": 31, "pred_window": 31, "data_stride": 31, "grid_len": 31},
    "FNSPID": {"time_unit": "days", "history": 93, "pred_window": 93, "data_stride": 31, "grid_len": 66},
    "EPA-Air": {"time_unit": "days", "history": 14, "pred_window": 14, "data_stride": 7, "grid_len": 336},
}

ALL_DATASETS = list(DATASET_SPECS.keys())


@dataclass
class PRADBConfig:
    """Unified PRADB configuration (identical architecture and hyperparameters across all 8 benchmarks)."""

    # Runtime & data (populated per dataset from DATASET_SPECS & training split)
    dataset: str = "ILINet"
    data_root: str = "./data"
    seed: int = 1
    device: str = "cpu"
    batch_size: int = 8
    input_len: int = 37
    pred_len: int = 37
    enc_in: int = 11
    history: float = 36.0
    pred_window: float = 36.0

    # Unified PatchUViT reverse denoiser & Brownian bridge schedule (Section 4.4, Eqs. 9-14)
    d_model: int = 64
    e_layers: int = 1
    num_heads: int = 8
    patch_len: int = 16
    patch_stride: int = 8
    dropout: float = 0.1
    skip_dropout: float = 0.1
    head_dropout: float = 0.15
    right_align_hist_patch: bool = True
    revin_min_std: float = 0.20
    diff_steps: int = 8
    bridge_beta: float = 1.0

    # Structural prior (Section 4.2, Eqs. 1-4)
    moving_avg: int = 25
    prior_hidden_dim: int = 32
    prior_trend_kernel: int = 5
    prior_init_gain: float = 0.05
    seasonal_topk: int = 3

    # Lightweight Two-Layer MLP Reliability Estimator (Section 4.3, Eqs. 5-8)
    rel_hidden_dim: int = 64
    rel_tau: float = 1.0
    rel_c_min: float = 0.02
    rel_dropout: float = 0.1

    # Reliability-calibrated endpoint q_c (Section 4.4, Eqs. 9-11)
    endpoint_lambda_min: float = 0.125
    endpoint_lambda_max: float = 8.0
    endpoint_eta: float = 1.5

    # Unified single-stage 3-term objective (Sections 4.4, 4.2, 4.3)
    post_l1_weight: float = 1.5
    prior_weight: float = 1.0
    rel_weight: float = 0.25

    # Single-stage optimization & EMA
    lr: float = 7e-4
    weight_decay: float = 1e-2
    rel_lr_mult: float = 1.5
    rel_weight_decay: float = 1e-3
    ema_decay: float = 0.95
    ema_warmup_steps: int = 5


def resolve_device(device_str: str) -> torch.device:
    s = str(device_str).lower()
    if s == "cpu":
        return torch.device("cpu")
    if s == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device(f"cuda:{s}") if s.isdigit() else torch.device("cuda")
    return torch.device("cpu")


def build_loader_args(dataset: str, data_root: str, batch_size: int, seed: int, device: torch.device):
    """Build the minimal namespace required by lib/parse_datasets.py."""
    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {ALL_DATASETS}.")
    spec = DATASET_SPECS[dataset]
    return SimpleNamespace(
        dataset=dataset,
        data_root=data_root,
        batch_size=batch_size,
        seed=seed,
        device=device,
        split_method="sample",
        n=int(1e8),
        grafiti_fold=0,
        physionet_quantization=0.0,
        enable_text=False,
        use_text_embeddings=False,
        llm_model_fusion=None,
        llm_layers_fusion=None,
        max_length=1024,
        rec_ids=None,
        patch_size=24,
        stride=spec["data_stride"],
        data_stride=spec["data_stride"],
        patch_stride=None,
        npatch=1,
        time_unit=spec["time_unit"],
        history=spec["history"],
        pred_window=spec["pred_window"],
        model="PRADB",
    )


def adjust_patch_params(cfg: PRADBConfig) -> None:
    """Keep patch_len <= min(input_len, pred_len)."""
    min_len = min(cfg.input_len, cfg.pred_len)
    if min_len < cfg.patch_len:
        cfg.patch_len = max(1, min_len)
        cfg.patch_stride = max(1, cfg.patch_len // 2)
