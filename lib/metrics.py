from __future__ import annotations

import torch


def compute_masked_crps(
    truth: torch.Tensor,
    pred_y: torch.Tensor,
    mask: torch.Tensor,
    samples: torch.Tensor | None = None,
) -> float:
    """
    Official empirical ensemble CRPS:
        CRPS = E|X - y| - 0.5 * E|X - X'|
    averaged over all observed target entries (identical to Table 3 baselines).
    """
    truth = truth.detach().float()
    pred_y = pred_y.detach().float()
    mask = mask.detach().float()

    if samples is None:
        samples = pred_y.unsqueeze(1)
    else:
        samples = samples.detach().float()
        if samples.dim() == 3:
            samples = samples.unsqueeze(1)

    term1 = torch.abs(samples - truth.unsqueeze(1)).mean(dim=1)
    if samples.shape[1] > 1:
        pairwise = torch.abs(samples.unsqueeze(2) - samples.unsqueeze(1)).mean(dim=(1, 2))
        crps = term1 - 0.5 * pairwise
    else:
        crps = term1
    return float((crps * mask).sum().item() / mask.sum().clamp_min(1.0).item())


@torch.no_grad()
def evaluate_split(
    model,
    loader,
    sample_times: int = 1,
    compute_crps: bool = False,
    seed: int = 1234,
) -> dict:
    """Official per-variable macro-average MSE, MAE, and empirical CRPS."""
    model.eval()
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps_state = (
        torch.mps.get_rng_state()
        if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else None
    )
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    se_var, ae_var, cnt_var = None, None, None
    crps_num, crps_den = 0.0, 0.0

    try:
        for batch in loader:
            obs = batch["observed_data"]
            obs_tp = batch["observed_tp"]
            obs_mask = batch["observed_mask"]
            fut_tp = batch["tp_to_predict"]
            fut = batch["data_to_predict"]
            fmask = batch["mask_predicted_data"]

            if compute_crps and sample_times >= 2:
                pred, samples = model.forecasting(
                    fut_tp, obs, obs_tp, obs_mask, sample_times=sample_times, return_samples=True
                )
            else:
                pred = model.forecasting(
                    fut_tp, obs, obs_tp, obs_mask, sample_times=1, return_samples=False
                )
                samples = None

            diff = pred - fut
            b_se = (diff.pow(2) * fmask).sum(dim=(0, 1))
            b_ae = (diff.abs() * fmask).sum(dim=(0, 1))
            b_cnt = fmask.sum(dim=(0, 1))
            se_var = b_se if se_var is None else (se_var + b_se)
            ae_var = b_ae if ae_var is None else (ae_var + b_ae)
            cnt_var = b_cnt if cnt_var is None else (cnt_var + b_cnt)

            if compute_crps and samples is not None:
                m_sum = float(fmask.sum().item())
                if m_sum > 0.0:
                    crps_num += compute_masked_crps(fut, pred, fmask, samples) * m_sum
                    crps_den += m_sum
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)

    n_avai = torch.count_nonzero(cnt_var).clamp_min(1)
    out = {
        "mse": float(((se_var / (cnt_var + 1e-8)).sum() / n_avai).item()),
        "mae": float(((ae_var / (cnt_var + 1e-8)).sum() / n_avai).item()),
    }
    if compute_crps and crps_den > 0.0:
        out["crps"] = float(crps_num / crps_den)
    return out
