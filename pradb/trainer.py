from __future__ import annotations

import contextlib
import io
import random
import numpy as np
import torch
import torch.optim as optim

from lib.metrics import evaluate_split
from lib.parse_datasets import parse_datasets
from .config import DATASET_SPECS, PRADBConfig, adjust_patch_params, build_loader_args, resolve_device
from .model import PRADB


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_dataset(cfg: PRADBConfig, quiet: bool = True) -> tuple[PRADBConfig, dict]:
    """Load official chronological 60/20/20 splits and populate dataset dimensions from DATASET_SPECS."""
    device = resolve_device(cfg.device)
    loader_args = build_loader_args(cfg.dataset, cfg.data_root, cfg.batch_size, cfg.seed, device)
    set_seed(cfg.seed)
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            data_obj = parse_datasets(loader_args)
    else:
        data_obj = parse_datasets(loader_args)

    spec = DATASET_SPECS[cfg.dataset]
    cfg.enc_in = int(data_obj["input_dim"])
    cfg.history = float(loader_args.history)
    cfg.pred_window = float(loader_args.pred_window)
    cfg.input_len = int(spec["grid_len"])
    cfg.pred_len = int(spec["grid_len"])
    adjust_patch_params(cfg)
    return cfg, data_obj


def build_optimizer(model: PRADB, cfg: PRADBConfig) -> optim.Optimizer:
    rel_params = [p for p in model.reliability_estimator.parameters() if p.requires_grad]
    rel_ids = {id(p) for p in rel_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in rel_ids]
    groups = [{"params": other_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if rel_params:
        groups.append({"params": rel_params, "lr": cfg.lr * cfg.rel_lr_mult, "weight_decay": cfg.rel_weight_decay})
    return optim.Adam(groups, lr=cfg.lr)


def train_model(
    cfg: PRADBConfig,
    epochs: int = 300,
    patience: int = 15,
    quiet_loader: bool = True,
):
    """
    Pure single-stage end-to-end PRADB training with EMA and validation MSE early stopping.
    Validation is used strictly for checkpoint selection; zero post-hoc calibration stages.
    """
    device = resolve_device(cfg.device)
    cfg, data_obj = load_dataset(cfg, quiet=quiet_loader)
    set_seed(cfg.seed)
    model = PRADB(cfg).to(device)

    optimizer = build_optimizer(model, cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    ema_state = (
        {k: v.detach().clone() for k, v in model.state_dict().items()}
        if cfg.ema_decay > 0.0
        else None
    )

    best_val = float("inf")
    best_epoch = -1
    best_state = None
    no_improve = 0
    global_step = 0

    for ep in range(epochs):
        model.train()
        for batch in data_obj["train_dataloader"]:
            optimizer.zero_grad()
            out = model.forward_train(
                tp_to_predict=batch["tp_to_predict"],
                observed_data=batch["observed_data"],
                observed_tp=batch["observed_tp"],
                observed_mask=batch["observed_mask"],
                future_data=batch["data_to_predict"],
                future_mask=batch["mask_predicted_data"],
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            global_step += 1

            if ema_state is not None:
                d_eff = 0.0 if global_step <= cfg.ema_warmup_steps else cfg.ema_decay
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(d_eff).add_(v.detach(), alpha=1.0 - d_eff)
                        else:
                            ema_state[k].copy_(v)

        if ema_state is not None:
            raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state, strict=True)
            val_res = evaluate_split(model, data_obj["val_dataloader"], sample_times=1, compute_crps=False, seed=cfg.seed + 100)
            val_score = val_res["mse"]
            if val_score < best_val - 1e-5:
                best_val, best_epoch = val_score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
                no_improve = 0
            else:
                no_improve += 1
            model.load_state_dict(raw_state, strict=True)
        else:
            val_res = evaluate_split(model, data_obj["val_dataloader"], sample_times=1, compute_crps=False, seed=cfg.seed + 100)
            val_score = val_res["mse"]
            if val_score < best_val - 1e-5:
                best_val, best_epoch = val_score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    model.eval()
    return model, data_obj, best_epoch, best_val
