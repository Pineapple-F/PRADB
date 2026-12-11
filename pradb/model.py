from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import BrownianBridgeDiffusion, interpolate_dense_grid, scatter_to_grid


# =============================================================================
# 1. Structural Prior Construction (Section 4.2, Eqs. 1-4)
# =============================================================================

def _cummax_1d(x: torch.Tensor, dim: int) -> torch.Tensor:
    if x.device.type == "mps":
        return torch.cummax(x.cpu(), dim=dim).values.to(x.device)
    return torch.cummax(x, dim=dim).values


def _sample_knots_at_query_times(knots: torch.Tensor, tp_to_predict: torch.Tensor, history_cutoff: float) -> torch.Tensor:
    """Continuously sample a physical-time trajectory defined on knots (B, G, C) at exact future timestamps."""
    B, G, C = knots.shape
    fut_rel = ((tp_to_predict - history_cutoff) / max(1.0 - history_cutoff, 1e-8)).clamp(0.0, 1.0)
    pos = fut_rel * float(max(G - 1, 1))
    lo = torch.floor(pos).long().clamp(0, G - 1)
    hi = (lo + 1).clamp(0, G - 1)
    w = (pos - lo.to(pos.dtype)).unsqueeze(-1)
    val = (
        torch.gather(knots, 1, lo.unsqueeze(-1).expand(-1, -1, C)) * (1.0 - w)
        + torch.gather(knots, 1, hi.unsqueeze(-1).expand(-1, -1, C)) * w
    )
    valid_fut = (tp_to_predict >= history_cutoff - 1e-6).to(knots.dtype).unsqueeze(-1)
    return val * valid_fut


class _SeriesDecomp(nn.Module):
    """Moving-average seasonal-trend decomposition."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor):
        pad = (self.kernel_size - 1) // 2
        front = x[:, :1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        trend = self.avg(torch.cat([front, x, end], dim=1).permute(0, 2, 1)).permute(0, 2, 1)
        return x - trend, trend


class IrregularLinearPrior(nn.Module):
    """
    Batch-invariant, physical-time-aligned irregular base prior encoding:
      - observed values (strictly masked at missing/padded positions)
      - learned variable identity embeddings
      - observation masks
      - per-variable inter-observation time intervals (delta_t)
      - continuous future query timestamps (tp_to_predict)
    """

    def __init__(self, input_len: int, pred_len: int, channels: int, history_cutoff: float, moving_avg: int = 25):
        super().__init__()
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.history_cutoff = float(history_cutoff)
        self.decomposition = _SeriesDecomp(moving_avg)

        # Learned variable identity embedding
        self.var_emb = nn.Parameter(torch.zeros(1, 1, self.channels))

        self.linear_seasonal = nn.Linear(self.input_len, self.pred_len)
        self.linear_trend = nn.Linear(self.input_len, self.pred_len)
        self.linear_mask = nn.Linear(self.input_len, self.pred_len)
        self.linear_dt = nn.Linear(self.input_len, self.pred_len)
        for lin in (self.linear_seasonal, self.linear_trend):
            lin.weight = nn.Parameter((1.0 / self.input_len) * torch.ones_like(lin.weight))
            nn.init.zeros_(lin.bias)
        for lin in (self.linear_mask, self.linear_dt):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

        # Continuous future query-time modulation (uses actual tp_to_predict timestamps)
        self.query_proj = nn.Linear(3, self.channels)
        nn.init.zeros_(self.query_proj.weight)
        nn.init.zeros_(self.query_proj.bias)

    def _compute_time_intervals(self, observed_tp: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
        """Compute batch-invariant per-variable elapsed time intervals since the previous valid observation."""
        B, L, C = observed_mask.shape
        span = max(self.history_cutoff, 1e-4)
        tp_exp = observed_tp.unsqueeze(-1).expand(B, L, C)
        prev_valid = torch.where(observed_mask > 0.5, tp_exp, torch.full_like(tp_exp, -1.0))
        last_seen = _cummax_1d(prev_valid, dim=1)
        zeros = torch.zeros_like(tp_exp[:, :1, :])
        prev_seen = torch.cat([zeros, last_seen[:, :-1, :]], dim=1) if L > 1 else zeros
        prev_seen = torch.where(prev_seen >= 0.0, prev_seen, torch.zeros_like(prev_seen))
        return (((tp_exp - prev_seen).clamp_min(0.0) / span).clamp(0.0, 2.0)) * observed_mask

    def forward(self, tp_to_predict, observed_data, observed_tp, observed_mask):
        B, _, C = observed_data.shape
        mask = observed_mask.clamp(0.0, 1.0)
        obs_dt = self._compute_time_intervals(observed_tp, mask)

        # Empirical Bayes (ridge-shrunk) level estimation & sparse-safe standardization over valid observations
        sums = mask.sum(dim=1, keepdim=True)
        means = (observed_data * mask).sum(dim=1, keepdim=True) / (sums + 5.0)
        stdev = torch.sqrt((((observed_data - means) * mask) ** 2).sum(dim=1, keepdim=True) / sums.clamp(min=1.0) + 1e-5).clamp_min(0.20)
        x_std = ((observed_data - means) / stdev) * mask

        # Align valid irregular observations onto physical-time grid [0, history_cutoff]
        # (scatter_to_grid strictly ignores mask == 0, ensuring zero leakage from missing/padded points)
        rel_hist = (observed_tp / max(self.history_cutoff, 1e-8)).clamp(0.0, 1.0 - 1e-8)
        x_grid, m_grid, _ = scatter_to_grid(rel_hist, x_std, mask, self.input_len)
        x_grid = interpolate_dense_grid(x_grid, m_grid)
        has_any = (m_grid.sum(dim=1, keepdim=True) > 0.5).to(x_grid.dtype)
        x_grid = x_grid + self.var_emb * has_any
        dt_grid, _, _ = scatter_to_grid(rel_hist, obs_dt, mask, self.input_len)

        seasonal_init, trend_init = self.decomposition(x_grid)
        bc = B * C
        s_flat = seasonal_init.permute(0, 2, 1).reshape(bc, self.input_len)
        t_flat = trend_init.permute(0, 2, 1).reshape(bc, self.input_len)
        m_flat = m_grid.permute(0, 2, 1).reshape(bc, self.input_len)
        dt_flat = dt_grid.permute(0, 2, 1).reshape(bc, self.input_len)

        knots_norm = (
            self.linear_seasonal(s_flat)
            + self.linear_trend(t_flat)
            + self.linear_mask(m_flat)
            + self.linear_dt(dt_flat)
        ).reshape(B, C, self.pred_len).permute(0, 2, 1)
        knots = knots_norm * stdev + means

        # Sample continuous trajectory at exact future query times + continuous query-time modulation
        valid_fut = (tp_to_predict >= self.history_cutoff - 1e-6).to(knots.dtype).unsqueeze(-1)
        fut_rel = ((tp_to_predict - self.history_cutoff) / max(1.0 - self.history_cutoff, 1e-8)).clamp(0.0, 1.0)
        q_feats = torch.stack(
            [fut_rel, torch.sin(2.0 * math.pi * fut_rel), torch.cos(2.0 * math.pi * fut_rel)], dim=-1
        )
        base_prior = (
            _sample_knots_at_query_times(knots, tp_to_predict, self.history_cutoff)
            + (self.query_proj(q_feats) * stdev) * valid_fut
        )
        return base_prior, knots


class StructuralPrior(nn.Module):
    """Multi-branch structural prior P(X_obs): base + physical-grid trend + physical-time FFT periodic + relational."""

    def __init__(self, cfg):
        super().__init__()
        total_w = max(float(cfg.history) + float(cfg.pred_window), 1e-8)
        self.history_cutoff = float(cfg.history) / total_w
        self.input_len = int(cfg.input_len)
        self.base_prior = IrregularLinearPrior(
            input_len=cfg.input_len,
            pred_len=cfg.pred_len,
            channels=cfg.enc_in,
            history_cutoff=self.history_cutoff,
            moving_avg=cfg.moving_avg,
        )
        self.channels = int(cfg.enc_in)
        self.seasonal_topk = max(1, int(cfg.seasonal_topk))
        kernel = int(cfg.prior_trend_kernel)
        self.trend_kernel = max(1, kernel + (1 - kernel % 2))
        init_gain = float(cfg.prior_init_gain)

        self.branch_gate = nn.Sequential(
            nn.Linear(6, int(cfg.prior_hidden_dim)),
            nn.GELU(),
            nn.Linear(int(cfg.prior_hidden_dim), 3),
        )
        self.base_logit = nn.Parameter(torch.tensor(0.0 if init_gain > 0 else -8.0))
        self.trend_gain = nn.Parameter(torch.full((1, 1, self.channels), init_gain))
        self.seasonal_gain = nn.Parameter(torch.full((1, 1, self.channels), init_gain))
        self.relation_gain = nn.Parameter(torch.full((1, 1, self.channels), init_gain))
        if init_gain > 0:
            nn.init.xavier_uniform_(self.branch_gate[-1].weight, gain=0.1)
            nn.init.constant_(self.branch_gate[-1].bias, -1.0)
        else:
            nn.init.zeros_(self.branch_gate[-1].weight)
            nn.init.constant_(self.branch_gate[-1].bias, -8.0)
        self.last_branch_info = None

    def _smooth_grid(self, x_grid: torch.Tensor) -> torch.Tensor:
        """Moving-average smoothing on uniform physical-time future grid (padding-free)."""
        if x_grid.size(1) <= 2 or self.trend_kernel <= 1:
            return x_grid
        k = min(self.trend_kernel, x_grid.size(1))
        if k % 2 == 0:
            k -= 1
        if k <= 1:
            return x_grid
        y = F.pad(x_grid.permute(0, 2, 1), (k // 2, k // 2), mode="replicate")
        return F.avg_pool1d(y, kernel_size=k, stride=1).permute(0, 2, 1)

    def _to_aligned_history_grid(self, observed_data, observed_tp, observed_mask):
        rel_hist = (observed_tp / max(self.history_cutoff, 1e-8)).clamp(0.0, 1.0 - 1e-8)
        vals, mask, _ = scatter_to_grid(rel_hist, observed_data, observed_mask, self.input_len)
        return interpolate_dense_grid(vals, mask), (mask.sum(dim=1) > 0.5)

    def _seasonal_branch(self, hist_grid, tp_to_predict, prior):
        if self.input_len < 4:
            return torch.zeros_like(prior)
        centered = hist_grid - hist_grid.mean(dim=1, keepdim=True)
        fft = torch.fft.rfft(centered.float(), dim=1)
        if fft.size(1) <= 1:
            return torch.zeros_like(prior)

        mag = fft[:, 1:, :].abs()
        k = min(self.seasonal_topk, mag.size(1))
        top_idx = torch.topk(mag, k=k, dim=1).indices + 1
        dom_real = torch.gather(fft.real, dim=1, index=top_idx)
        dom_imag = torch.gather(fft.imag, dim=1, index=top_idx)
        dom_phase = torch.atan2(dom_imag, dom_real)
        dom_mag = torch.sqrt(dom_real.square() + dom_imag.square() + 1e-12)
        amp = (2.0 * dom_mag / max(float(self.input_len), 1.0)).clamp_max(3.0)

        tau_fut = (tp_to_predict / max(self.history_cutoff, 1e-8)).float().unsqueeze(1).unsqueeze(-1)
        freq = (2.0 * math.pi * top_idx.float()).unsqueeze(2)
        wave = torch.cos(freq * tau_fut + dom_phase.unsqueeze(2))
        valid_fut = (tp_to_predict >= self.history_cutoff - 1e-6).to(prior.dtype).unsqueeze(-1)
        return (((amp.unsqueeze(2) * wave).sum(dim=1) / math.sqrt(float(k))).to(dtype=prior.dtype)) * valid_fut

    @staticmethod
    def _relation_branch(hist_grid, has_obs_ch, prior):
        """Unbiased cross-variable cosine correlation on the physical-time aligned history grid."""
        centered = hist_grid - hist_grid.mean(dim=1, keepdim=True)
        denom = torch.sqrt(centered.square().sum(dim=1) + 1e-6)
        normed = (centered / denom.unsqueeze(1).clamp_min(1e-6)) * has_obs_ch.unsqueeze(1).to(hist_grid.dtype)
        corr = torch.einsum("btc,btd->bcd", normed, normed).softmax(dim=-1)
        return torch.einsum("bcd,btd->btc", corr, prior) - prior

    def _branch_weights(self, observed_data, observed_mask, prior, tp_to_predict):
        """Batch-invariant variable-wise Softmax gate (strictly masked over valid history & future steps)."""
        valid_obs_step = (observed_mask.sum(dim=-1) > 0.5).to(observed_data.dtype)
        l_valid = valid_obs_step.sum(dim=1, keepdim=True).clamp_min(1.0)
        count = observed_mask.sum(dim=1).clamp_min(1.0)
        obs_mean = (observed_data * observed_mask).sum(dim=1) / count
        obs_std = torch.sqrt(
            (((observed_data - obs_mean.unsqueeze(1)) * observed_mask).square()).sum(dim=1) / count + 1e-6
        )
        missing = (1.0 - (observed_mask.sum(dim=1) / l_valid)).clamp(0.0, 1.0)

        valid_fut = (tp_to_predict >= self.history_cutoff - 1e-6).to(prior.dtype)  # (B, H)
        vf = valid_fut.unsqueeze(-1)  # (B, H, 1)
        f_cnt = vf.sum(dim=1).clamp_min(1.0)
        prior_mean = (prior * vf).sum(dim=1) / f_cnt
        prior_std = torch.sqrt((((prior - prior_mean.unsqueeze(1)) * vf).square()).sum(dim=1) / f_cnt + 1e-6)
        if prior.size(1) > 1:
            pair_vf = (valid_fut[:, 1:] * valid_fut[:, :-1]).unsqueeze(-1)
            rough = (prior.diff(dim=1).abs() * pair_vf).sum(dim=1) / pair_vf.sum(dim=1).clamp_min(1.0)
        else:
            rough = prior_std.new_zeros(prior_std.shape)

        features = torch.stack([obs_mean, obs_std, missing, prior_mean, prior_std, rough], dim=-1)
        residual_logits = self.branch_gate(torch.nan_to_num(features))
        base_logits = self.base_logit.expand_as(residual_logits[..., :1])
        return torch.softmax(torch.cat([base_logits, residual_logits], dim=-1), dim=-1)

    def forward(self, tp_to_predict, observed_data, observed_tp, observed_mask):
        base_prior, base_knots = self.base_prior(tp_to_predict, observed_data, observed_tp, observed_mask)
        trend_delta_knots = self._smooth_grid(base_knots) - base_knots
        raw_trend = _sample_knots_at_query_times(trend_delta_knots, tp_to_predict, self.history_cutoff)

        hist_grid, has_obs_ch = self._to_aligned_history_grid(observed_data, observed_tp, observed_mask)
        raw_seasonal = self._seasonal_branch(hist_grid, tp_to_predict, base_prior)
        raw_relation = self._relation_branch(hist_grid, has_obs_ch, base_prior)
        weights = self._branch_weights(observed_data, observed_mask, base_prior, tp_to_predict)

        residual_scale = 4.0 / 3.0
        candidates = torch.stack(
            [
                base_prior,
                base_prior + residual_scale * raw_trend * self.trend_gain,
                base_prior + residual_scale * raw_seasonal * self.seasonal_gain,
                base_prior + residual_scale * raw_relation * self.relation_gain,
            ],
            dim=-1,
        )
        valid_fut = (tp_to_predict >= self.history_cutoff - 1e-6).to(base_prior.dtype).unsqueeze(-1)
        fused = (candidates * weights.unsqueeze(1)).sum(dim=-1) * valid_fut
        # Expose the exact fused candidate branches to the reliability estimator
        self.last_branch_info = {"branches": candidates.detach(), "weights": weights.detach()}
        return fused


# =============================================================================
# 2. Lightweight Two-Layer MLP Prior Reliability Estimator (Section 4.3, Eqs. 5-8)
# =============================================================================

class MLPReliabilityEstimator(nn.Module):
    """
    Batch-invariant lightweight two-layer MLP reliability estimator (1,473 parameters).
    Maps observable historical & structural evidence to variable-position reliability c_{d,h} in [c_min, 1]
    and supervises strictly with exact Eq. (8) micro-averaged masked MSE.
    """

    def __init__(
        self,
        pred_len: int,
        history_cutoff: float = 0.5,
        hidden_dim: int = 64,
        tau: float = 1.0,
        c_min: float = 0.02,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pred_len = int(pred_len)
        self.history_cutoff = float(history_cutoff)
        self.tau = float(tau)
        self.c_min = float(c_min)
        self.mlp = nn.Sequential(
            nn.Linear(19, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.xavier_uniform_(self.mlp[-1].weight, gain=0.5)
        nn.init.zeros_(self.mlp[-1].bias)

    def _build_evidence(self, observed_data, observed_tp, observed_mask, prior, tp_to_predict=None, prior_info=None):
        B, L, D = observed_data.shape
        H = prior.size(1)
        device, dtype = observed_data.device, observed_data.dtype

        mask = observed_mask.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        obs = torch.nan_to_num(observed_data.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)
        prior_c = torch.nan_to_num(prior.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)

        # Padding-safe historical statistics over valid observation steps
        valid_obs_step = (mask.sum(dim=-1) > 0.5)  # (B, L)
        l_valid = valid_obs_step.to(dtype).sum(dim=1, keepdim=True).clamp_min(1.0)  # (B, 1)

        cnt = mask.sum(dim=1).clamp_min(1.0)
        obs_mean = (obs * mask).sum(dim=1) / cnt
        obs_std = torch.sqrt((((obs - obs_mean.unsqueeze(1)) * mask) ** 2).sum(dim=1) / cnt + 1e-4)

        obs_tp = observed_tp.unsqueeze(0).expand(B, -1) if observed_tp.dim() == 1 else observed_tp
        obs_tp = torch.nan_to_num(obs_tp.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)
        t_start = torch.zeros(B, 1, device=device, dtype=dtype)
        t_end = torch.full((B, 1), self.history_cutoff, device=device, dtype=dtype)
        span = torch.full((B, 1), max(self.history_cutoff, 1e-4), device=device, dtype=dtype)

        has_obs = mask.sum(dim=1) > 0.5
        tp_exp = obs_tp.unsqueeze(-1).expand(B, L, D)
        masked_tp = torch.where(mask > 0.5, tp_exp, torch.full_like(tp_exp, -1e9))
        last_idx = masked_tp.argmax(dim=1, keepdim=True)
        last_val = torch.where(has_obs, obs.gather(1, last_idx).squeeze(1), obs_mean)
        last_tp = torch.where(has_obs, tp_exp.gather(1, last_idx).squeeze(1), t_start.expand(B, D))

        obs_rate = (mask.sum(dim=1) / l_valid).clamp(0.0, 1.0)

        # Physical last-quarter historical window (completely independent of batch padding length L)
        recent_step = valid_obs_step & (obs_tp >= (self.history_cutoff - 0.25 * max(self.history_cutoff, 1e-4)))
        recent_step_f = recent_step.to(dtype)
        recent_steps_cnt = recent_step_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        recent_mask = mask * recent_step_f.unsqueeze(-1)
        recent_miss = 1.0 - (recent_mask.sum(dim=1) / recent_steps_cnt).clamp(0.0, 1.0)
        recency_gap = ((t_end - last_tp) / span).clamp(0.0, 2.0)

        r_cnt = recent_mask.sum(dim=1).clamp_min(1.0)
        r_mean = (obs * recent_mask).sum(dim=1) / r_cnt
        r_std = torch.sqrt((((obs - r_mean.unsqueeze(1)) * recent_mask) ** 2).sum(dim=1) / r_cnt + 1e-4)
        vol_ratio = torch.log1p((r_std / obs_std.clamp_min(1e-3)).clamp(0.0, 20.0)) / 3.0

        # Padding-safe future query mask and normalized physical horizon coordinate u_h
        if tp_to_predict is not None:
            fut_tp = tp_to_predict.unsqueeze(0).expand(B, -1) if tp_to_predict.dim() == 1 else tp_to_predict
            fut_tp = torch.nan_to_num(fut_tp.to(device=device, dtype=dtype), nan=0.0)
            valid_fut = (fut_tp >= self.history_cutoff - 1e-6)  # (B, H)
            vf_bdh = valid_fut.unsqueeze(1).expand(B, D, H).to(dtype)
            elapsed = (((fut_tp.unsqueeze(1) - last_tp.unsqueeze(-1)) / span.unsqueeze(-1)).clamp(0.0, 4.0) / 2.0) * vf_bdh
            u_h = (((fut_tp - self.history_cutoff) / max(1.0 - self.history_cutoff, 1e-8)).clamp(0.0, 1.0)).unsqueeze(1).expand(B, D, H) * vf_bdh
        else:
            valid_fut = torch.ones(B, H, device=device, dtype=torch.bool)
            vf_bdh = torch.ones(B, D, H, device=device, dtype=dtype)
            elapsed = torch.linspace(0.0, 1.0, H, device=device, dtype=dtype).view(1, 1, H).expand(B, D, H)
            u_h = elapsed

        prior_bdh = prior_c.permute(0, 2, 1) * vf_bdh
        scale_bd1 = obs_std.clamp_min(0.1).unsqueeze(-1)
        prior_z = (((prior_bdh - obs_mean.unsqueeze(-1)) / scale_bd1).clamp(-6.0, 6.0) / 3.0) * vf_bdh
        jump_last = (((prior_bdh - last_val.unsqueeze(-1)).abs() / scale_bd1).clamp(0.0, 8.0) / 4.0) * vf_bdh

        if H > 1:
            diff_bwd = prior_bdh[:, :, 1:] - prior_bdh[:, :, :-1]
            pair_ok = vf_bdh[:, :, 1:] * vf_bdh[:, :, :-1]
            diff_bwd = diff_bwd * pair_ok
            first_slope = diff_bwd[:, :, :1]
            slope = torch.cat([first_slope, diff_bwd], dim=-1)
            local_slope = ((slope.abs() / scale_bd1).clamp(0.0, 6.0) / 3.0) * vf_bdh
        else:
            local_slope = torch.zeros_like(prior_z)

        if prior_info is not None and "branches" in prior_info:
            bstd = prior_info["branches"].to(device=device, dtype=dtype).std(dim=-1, unbiased=False).permute(0, 2, 1)
            if bstd.size(-1) != H:
                bstd = F.interpolate(bstd, size=H, mode="linear", align_corners=False)
            branch_disagree = ((torch.nan_to_num(bstd) / scale_bd1).clamp(0.0, 6.0) / 3.0) * vf_bdh
        else:
            branch_disagree = torch.zeros_like(prior_z)

        f = torch.stack([
            obs_rate.unsqueeze(-1).expand(B, D, H),
            recent_miss.unsqueeze(-1).expand(B, D, H),
            recency_gap.unsqueeze(-1).expand(B, D, H),
            vol_ratio.unsqueeze(-1).expand(B, D, H),
            prior_z,
            jump_last,
            local_slope,
            branch_disagree,
            elapsed,
        ], dim=-1)

        # Masked horizon context mean strictly over valid future timestamps
        vf_exp = vf_bdh.unsqueeze(-1)
        f_ctx = ((f * vf_exp).sum(dim=2, keepdim=True) / vf_exp.sum(dim=2, keepdim=True).clamp_min(1.0)).expand_as(f)
        return torch.cat([f, f_ctx, u_h.unsqueeze(-1)], dim=-1)

    def forward_evidence(self, observed_data, observed_tp, observed_mask, prior, tp_to_predict=None, prior_info=None):
        x = self._build_evidence(observed_data, observed_tp, observed_mask, prior, tp_to_predict, prior_info)
        return torch.sigmoid(self.mlp(x).squeeze(-1)).clamp(self.c_min, 1.0).permute(0, 2, 1)

    def target_from_prior_error(self, prior, target, mask):
        eps = 1e-6
        m = mask.to(dtype=prior.dtype, device=prior.device).clamp(0.0, 1.0)
        s_d = torch.sqrt((target.pow(2) * m).sum(dim=1, keepdim=True) / (m.sum(dim=1, keepdim=True) + eps) + eps)
        delta = ((prior - target).abs() / (s_d + eps)).detach()
        return torch.exp(-self.tau * delta).clamp(self.c_min, 1.0)

    def loss(self, confidence, prior, target, mask):
        """Exact Eq. (8): ||M^F * (c - c_bar)||_2^2 / ||M^F||_1."""
        target_conf = self.target_from_prior_error(prior, target, mask)
        valid = mask.detach().to(device=confidence.device, dtype=confidence.dtype)
        mse = ((confidence - target_conf).square() * valid).sum() / valid.sum().clamp_min(1.0)
        return mse, {"rel_mse": float(mse.item())}


# =============================================================================
# 3. Reliability-Calibrated Endpoint & Adaptive Gaussian Bridge (Eqs. 9-14)
# =============================================================================

class PriorEndpoint(nn.Module):
    """Bounded reliability-to-precision map lambda(c) (Eq. 9)."""

    def __init__(self, lambda_min: float = 0.125, lambda_max: float = 8.0, eta: float = 1.5):
        super().__init__()
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.eta = float(eta)

    def lambda_from_confidence(self, confidence: torch.Tensor) -> torch.Tensor:
        c = confidence.clamp(0.0, 1.0)
        return self.lambda_min + (self.lambda_max - self.lambda_min) * c.pow(self.eta)


class AdaptiveGaussianBridge(nn.Module):
    """Closed-form reliability-regulated Brownian bridge marginal and posterior (Eqs. 12-14)."""

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = float(beta)

    def marginal(self, y: torch.Tensor, ep_mean: torch.Tensor, ep_var: torch.Tensor, t: torch.Tensor, total_steps: int):
        u = t.to(dtype=torch.float32) / max(float(total_steps), 1.0)
        while u.dim() < y.dim():
            u = u.unsqueeze(-1)
        a_t, b_t = 1.0 - u, u
        sigma2 = (self.beta ** 2) * b_t * (1.0 - b_t)
        return a_t * y + b_t * ep_mean, (sigma2 + b_t.square() * ep_var).clamp_min(1e-8)

    def posterior(self, x_t: torch.Tensor, y: torch.Tensor, ep_mean: torch.Tensor, ep_var: torch.Tensor, t: torch.Tensor, total_steps: int):
        t_prev = (t - 1).clamp_min(0)
        mu_t, s_t = self.marginal(y, ep_mean, ep_var, t, total_steps)
        mu_p, s_p = self.marginal(y, ep_mean, ep_var, t_prev, total_steps)
        u_t = t.to(dtype=torch.float32) / max(float(total_steps), 1.0)
        u_p = t_prev.to(dtype=torch.float32) / max(float(total_steps), 1.0)
        while u_t.dim() < ep_var.dim():
            u_t, u_p = u_t.unsqueeze(-1), u_p.unsqueeze(-1)
        cov = (self.beta ** 2) * (torch.minimum(u_p, u_t) - u_p * u_t) + u_p * u_t * ep_var
        gain = cov / s_t.clamp_min(1e-8)
        return mu_p + gain * (x_t - mu_t), (s_p - gain * cov).clamp_min(1e-8)


# =============================================================================
# 4. PRADB Main Model (Single-Stage Strictly Markov End-to-End Brownian Bridge)
# =============================================================================

class PRADB(nn.Module):
    """
    Prior-Reliability-Adaptive Diffusion Bridge (PRADB, AAAI 2027).

      1. StructuralPrior: four complementary prior branches + variable-wise Softmax gate (Eqs. 1-4)
      2. MLPReliabilityEstimator: shared two-layer MLP estimating c_{d,h} (Eqs. 5-8), strictly
         gradient-isolated from both the structural prior (stop-gradient) and the diffusion loss
      3. PriorEndpoint & AdaptiveGaussianBridge + BrownianBridgeDiffusion: exact closed-form
         Eqs. (9-14) strictly Markov Brownian bridge for point and probabilistic forecasting.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.channels = int(cfg.enc_in)
        self.pred_len = int(cfg.pred_len)
        total_w = max(float(cfg.history) + float(cfg.pred_window), 1e-8)
        history_cutoff = float(cfg.history) / total_w

        self.structural_prior = StructuralPrior(cfg)
        self.reliability_estimator = MLPReliabilityEstimator(
            pred_len=self.pred_len,
            history_cutoff=history_cutoff,
            hidden_dim=cfg.rel_hidden_dim,
            tau=cfg.rel_tau,
            c_min=cfg.rel_c_min,
            dropout=cfg.rel_dropout,
        )
        self.prior_endpoint = PriorEndpoint(
            lambda_min=cfg.endpoint_lambda_min,
            lambda_max=cfg.endpoint_lambda_max,
            eta=cfg.endpoint_eta,
        )
        self.adaptive_bridge = AdaptiveGaussianBridge(beta=cfg.bridge_beta)
        self.diffusion = BrownianBridgeDiffusion(cfg, self.adaptive_bridge)

    def estimate_reliability(self, observed_data, observed_tp, observed_mask, prior, tp_to_predict=None):
        return self.reliability_estimator.forward_evidence(
            observed_data=observed_data,
            observed_tp=observed_tp,
            observed_mask=observed_mask,
            prior=prior,
            tp_to_predict=tp_to_predict,
            prior_info=self.structural_prior.last_branch_info,
        )

    @staticmethod
    def _masked_mean(val: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Per-variable macro-averaged masked mean (exact match to official Time-IMM evaluation)."""
        cnt = mask.sum(dim=(0, 1))
        ok = cnt > 0.5
        if not ok.any():
            return val.new_zeros(())
        return ((val * mask).sum(dim=(0, 1))[ok] / cnt[ok]).mean()

    def forward_train(self, tp_to_predict, observed_data, observed_tp, observed_mask, future_data, future_mask):
        prior = self.structural_prior(tp_to_predict, observed_data, observed_tp, observed_mask)
        # Bidirectional gradient isolation (Eqs. 6-8):
        # 1) prior.detach() ensures rel_loss never updates structural_prior
        # 2) lam_prior.detach() ensures post_loss never updates reliability_estimator
        conf = self.estimate_reliability(observed_data, observed_tp, observed_mask, prior.detach(), tp_to_predict)
        lam_prior = self.prior_endpoint.lambda_from_confidence(conf)

        post_hat_den, post_tgt_den, fut_mask_dense = self.diffusion.forward_train(
            tp_to_predict, observed_data, observed_tp, observed_mask,
            future_data, future_mask, prior, lam_prior.detach(),
        )

        # Strictly 3 conceptual loss terms matching Sections 4.4, 4.2, and 4.3:
        post_loss = (
            self._masked_mean((post_hat_den - post_tgt_den).pow(2), fut_mask_dense)
            + self.cfg.post_l1_weight * self._masked_mean((post_hat_den - post_tgt_den).abs(), fut_mask_dense)
        )
        prior_loss = self._masked_mean((prior - future_data).abs(), future_mask)
        rel_loss, _ = self.reliability_estimator.loss(conf, prior.detach(), future_data, future_mask)

        total_loss = post_loss + self.cfg.prior_weight * prior_loss + self.cfg.rel_weight * rel_loss
        return {
            "loss": total_loss,
            "post_loss": post_loss,
            "prior_loss": prior_loss,
            "rel_loss": rel_loss,
        }

    @torch.no_grad()
    def forecasting(
        self,
        tp_to_predict,
        observed_data,
        observed_tp,
        observed_mask,
        sample_times: int = 1,
        return_samples: bool = False,
    ):
        prior = self.structural_prior(tp_to_predict, observed_data, observed_tp, observed_mask)
        conf = self.estimate_reliability(observed_data, observed_tp, observed_mask, prior, tp_to_predict)
        lam_prior = self.prior_endpoint.lambda_from_confidence(conf)
        pred = self.diffusion.sample_bridge(
            tp_to_predict, observed_data, observed_tp, observed_mask,
            prior, lam_prior, sample_times=1, deterministic=True,
        )
        if not return_samples:
            return pred

        samples = self.diffusion.sample_bridge(
            tp_to_predict, observed_data, observed_tp, observed_mask,
            prior, lam_prior, sample_times=max(int(sample_times), 1), deterministic=False,
        )
        return pred, samples
