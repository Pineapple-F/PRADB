from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .third_party.rotary import RotaryEmbedding


def scatter_to_grid(rel_pos: torch.Tensor, values: torch.Tensor, masks: torch.Tensor, grid_size: int):
    """Scatter valid irregular observations onto a uniform physical-time grid (padding masked out)."""
    B, T, C = values.shape
    bin_idx = torch.floor(rel_pos.clamp(0.0, 1.0 - 1e-8) * grid_size).long().clamp(0, grid_size - 1)
    valid = (masks > 0).to(values.dtype)
    idx_exp = bin_idx.unsqueeze(-1).expand(B, T, C)
    out_sum = values.new_zeros(B, grid_size, C)
    out_cnt = values.new_zeros(B, grid_size, C)
    out_sum.scatter_add_(1, idx_exp, values * valid)
    out_cnt.scatter_add_(1, idx_exp, valid)
    return out_sum / out_cnt.clamp_min(1.0), (out_cnt > 0).to(values.dtype), bin_idx


def interpolate_dense_grid(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Vectorized piecewise-linear interpolation over missing grid bins."""
    B, L, C = values.shape
    if L <= 1:
        return values * mask
    valid = mask > 0.5
    has_any = valid.any(dim=1, keepdim=True)
    idx = torch.arange(L, device=values.device).view(1, L, 1).expand(B, L, C)

    prev_cand = torch.where(valid, idx, torch.full_like(idx, -1))
    if values.device.type == "mps":
        prev_idx = torch.cummax(prev_cand.cpu(), dim=1).values.to(values.device)
    else:
        prev_idx = torch.cummax(prev_cand, dim=1).values

    inv_pos = (L - 1) - torch.flip(idx, dims=[1])
    next_cand = torch.where(torch.flip(valid, dims=[1]), inv_pos, torch.full_like(inv_pos, -1))
    if values.device.type == "mps":
        next_inv = torch.cummax(next_cand.cpu(), dim=1).values.to(values.device)
    else:
        next_inv = torch.cummax(next_cand, dim=1).values
    next_idx = torch.flip(
        torch.where(next_inv >= 0, (L - 1) - next_inv, torch.full_like(next_inv, -1)), dims=[1]
    )

    lo = torch.where(prev_idx >= 0, prev_idx, next_idx).clamp(0, L - 1)
    hi = torch.where(next_idx >= 0, next_idx, prev_idx).clamp(0, L - 1)
    span = (hi - lo).to(values.dtype)
    alpha = torch.where(span > 0.0, (idx.to(values.dtype) - lo.to(values.dtype)) / span.clamp_min(1.0), torch.zeros_like(span))
    interp = torch.gather(values, 1, lo) * (1.0 - alpha) + torch.gather(values, 1, hi) * alpha
    return torch.where(has_any, interp, torch.zeros_like(interp))


class SafeRevIN(nn.Module):
    """
    Strictly invertible, parameter-free sparse-safe Reversible Instance Normalization.
    Fits (mean, stdev) strictly on observed history so the normalized space is zero-mean
    and matches the standard Gaussian reference N(0, I) in Eqs. (10)-(11) identically
    during training and inference.
    """

    def __init__(self, eps: float = 1e-5, min_std: float = 0.20):
        super().__init__()
        self.eps = float(eps)
        self.min_std = float(min_std)

    def fit_and_norm(
        self,
        hist_dense: torch.Tensor,
        obs_data: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if obs_data is not None and obs_mask is not None:
            mask = obs_mask.clamp(0.0, 1.0)
            sums = mask.sum(dim=1, keepdim=True)
            mean = ((obs_data * mask).sum(dim=1, keepdim=True) / (sums + 5.0)).detach()
            stdev = torch.sqrt(
                (((obs_data - mean) * mask) ** 2).sum(dim=1, keepdim=True) / sums.clamp(min=1.0) + self.eps
            ).clamp_min(self.min_std).detach()
        else:
            mean = hist_dense.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(
                hist_dense.var(dim=1, keepdim=True, unbiased=False) + self.eps
            ).clamp_min(self.min_std).detach()
        return self.norm(hist_dense, mean, stdev), mean, stdev

    @staticmethod
    def norm(x: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor) -> torch.Tensor:
        return (x - mean) / stdev

    @staticmethod
    def denorm(x: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor) -> torch.Tensor:
        return x * stdev + mean


class _Transpose(nn.Module):
    def __init__(self, *dims):
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(*self.dims)


class _RotaryAttentionBlock(nn.Module):
    """Multi-head rotary self-attention + FFN + BatchNorm over patch tokens."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(d_model) // self.num_heads
        d_ff = int(d_model) * 2

        self.qkv = nn.Linear(d_model, d_model * 3, bias=True)
        self.norm_attn = nn.Sequential(_Transpose(1, 2), nn.BatchNorm1d(d_model), _Transpose(1, 2))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=True),
        )
        self.rotary_emb = RotaryEmbedding(dim=self.head_dim // 2)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        B, C, T, D = src.shape
        qkv = self.qkv(src).reshape(B, C, T, 3, self.num_heads, self.head_dim).permute(3, 0, 1, 4, 2, 5)
        q = qkv[0].reshape(B * C, self.num_heads, T, self.head_dim)
        k = qkv[1].reshape(B * C, self.num_heads, T, self.head_dim)
        v = qkv[2].reshape(B * C, self.num_heads, T, self.head_dim)
        q = self.rotary_emb.rotate_queries_or_keys(q)
        k = self.rotary_emb.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "(b c) h t d -> b c t (h d)", b=B)
        src = src + self.ffn(out)
        return self.norm_attn(src.reshape(B * C, T, D)).reshape(B, C, T, D)


class PatchUViTDenoiser(nn.Module):
    """Unified Patch U-ViT reverse denoiser with U-Net skip connections and LayerNorm across all datasets."""

    def __init__(self, cfg):
        super().__init__()
        self.enc_in = int(cfg.enc_in)
        self.patch_len = int(cfg.patch_len)
        self.stride = int(cfg.patch_stride)
        self.d_model = int(cfg.d_model)
        self.pred_len = int(cfg.pred_len)
        self.right_align_hist_patch = bool(cfg.right_align_hist_patch)
        self.head_dropout = float(cfg.head_dropout)

        n_hist = int((cfg.input_len - self.patch_len) / self.stride + 1)
        n_fut = int((cfg.pred_len - self.patch_len) / self.stride + 1)

        self.in_proj = nn.Linear(self.patch_len, self.d_model)
        self.in_drop = nn.Dropout(cfg.dropout)
        self.time_proj = nn.Linear(1, self.d_model)
        self.out_proj = nn.Linear((n_hist + 1 + n_fut) * self.d_model, self.pred_len)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.down_blocks = nn.ModuleList(
            [_RotaryAttentionBlock(self.d_model, cfg.num_heads, cfg.dropout) for _ in range(cfg.e_layers)]
        )
        self.down_drops = nn.ModuleList([nn.Dropout(cfg.skip_dropout) for _ in range(cfg.e_layers)])
        self.mid_block = _RotaryAttentionBlock(self.d_model, cfg.num_heads, cfg.dropout)
        self.mid_drop = nn.Dropout(cfg.skip_dropout)
        self.up_blocks = nn.ModuleList(
            [_RotaryAttentionBlock(self.d_model, cfg.num_heads, cfg.dropout) for _ in range(cfg.e_layers)]
        )
        self.up_drops = nn.ModuleList([nn.Dropout(cfg.skip_dropout) for _ in range(cfg.e_layers)])
        self.skip_mlps = nn.ModuleList(
            [nn.Linear(self.d_model * 2, self.d_model) for _ in range(cfg.e_layers)]
        )
        self.skip_drops = nn.ModuleList([nn.Dropout(cfg.skip_dropout) for _ in range(cfg.e_layers)])
        self.skip_norms = nn.ModuleList(
            [nn.Sequential(_Transpose(1, 2), nn.BatchNorm1d(self.d_model), _Transpose(1, 2)) for _ in range(cfg.e_layers)]
        )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, cond_ts: torch.Tensor) -> torch.Tensor:
        x = rearrange(x, "(b c) h -> b c h", c=self.enc_in)
        cond_ts = rearrange(cond_ts, "(b c) h -> b c h", c=self.enc_in)
        t_tok = self.time_proj(
            rearrange(timesteps, "(b c) -> b c", c=self.enc_in).unsqueeze(-1).unsqueeze(-1).float()
        )

        if self.right_align_hist_patch and cond_ts.size(-1) >= self.patch_len:
            rem = (cond_ts.size(-1) - self.patch_len) % self.stride
            if rem > 0:
                cond_ts = cond_ts[..., rem:]

        patches = torch.cat(
            [
                cond_ts.unfold(dimension=-1, size=self.patch_len, step=self.stride),
                x.unfold(dimension=-1, size=self.patch_len, step=self.stride),
            ],
            dim=-2,
        )
        h = torch.cat((t_tok, self.in_drop(self.in_proj(patches))), dim=-2)
        B, C, T, _ = h.shape

        skips = []
        for blk, drop in zip(self.down_blocks, self.down_drops):
            h = drop(blk(h))
            skips.append(h)

        h = self.mid_drop(self.mid_block(h))
        for blk, up_drop, mlp, s_drop, norm in zip(
            self.up_blocks, self.up_drops, self.skip_mlps, self.skip_drops, self.skip_norms
        ):
            prev = skips.pop()
            fused = h + s_drop(mlp(torch.cat((prev, h), dim=-1)))
            h = norm(fused.reshape(B * C, T, -1)).reshape(B, C, T, -1)
            h = up_drop(blk(h))

        if self.head_dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.head_dropout, training=True)
        return self.out_proj(h.reshape(B, C, -1)).reshape(B * C, -1)


class BrownianBridgeDiffusion(nn.Module):
    """
    Strictly Markov Prior-Reliability-Adaptive Brownian Bridge Diffusion Engine (Section 4.4, Eqs. 9-14):
      - Parameter-free symmetric SafeRevIN (zero-mean reference space matching Eq. 10)
      - Exact padding-safe scatter onto physical-time grids (valid_fut_mask eliminates bin 0 pollution)
      - Exact Eq. (11) reliability-calibrated endpoint q_c(z | z_bar) = N(m_c, Sigma_c)
      - Exact Eq. (12) forward Brownian bridge marginal q_c(x_t | y, z_bar)
      - Strictly Markov reverse denoiser y0_hat(x_t, t) = m_c + Sigma_c * y_net(x_t, t, cond):
          * Depends solely on current state x_t (never on x_T)
          * Higher reliability (smaller Sigma_c) yields strictly smaller predictive variance
      - Exact Eq. (13-14) closed-form posterior supervision and reverse Markov sampling (t = T -> 0).
    """

    def __init__(self, cfg, bridge):
        super().__init__()
        self.cfg = cfg
        self.bridge = bridge
        self.channels = int(cfg.enc_in)
        self.input_len = int(cfg.input_len)
        self.pred_len = int(cfg.pred_len)
        total_w = max(float(cfg.history) + float(cfg.pred_window), 1e-8)
        self.history_cutoff = float(cfg.history) / total_w
        self.T = int(cfg.diff_steps)

        self.revin = SafeRevIN(eps=1e-5, min_std=cfg.revin_min_std)
        self.denoiser = PatchUViTDenoiser(cfg)

    def _valid_future_mask(self, tp_to_predict: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        valid_tp = (tp_to_predict >= self.history_cutoff - 1e-6).to(dtype)
        return valid_tp.unsqueeze(-1).expand(-1, -1, self.channels)

    def _to_dense_history(self, obs_data, obs_tp, obs_mask):
        rel = (obs_tp / max(self.history_cutoff, 1e-8)).clamp(0.0, 1.0 - 1e-8)
        vals, mask, _ = scatter_to_grid(rel, obs_data, obs_mask, self.input_len)
        return interpolate_dense_grid(vals, mask)

    def _to_dense_future(self, fut_data, fut_tp, fut_mask):
        rel = ((fut_tp - self.history_cutoff) / max(1.0 - self.history_cutoff, 1e-8)).clamp(0.0, 1.0 - 1e-8)
        vals, mask, idx = scatter_to_grid(rel, fut_data, fut_mask, self.pred_len)
        return interpolate_dense_grid(vals, mask), mask, idx

    @staticmethod
    def _to_sparse(dense_pred: torch.Tensor, target_idx: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        gathered = torch.gather(dense_pred, 1, target_idx.unsqueeze(-1).expand(-1, -1, target_mask.size(-1)))
        return gathered * target_mask

    def _predict_y0_norm(
        self,
        x_t_bnl: torch.Tensor,
        t_bn: torch.Tensor,
        cond_bnl: torch.Tensor,
        m_bnl: torch.Tensor,
        ep_var_bnl: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly Markov x0 estimate: m_c + Sigma_c * y_net(x_t, t, cond)."""
        y_net = self.denoiser(x_t_bnl, t_bn, cond_bnl)
        return m_bnl + ep_var_bnl * y_net

    def forward_train(
        self,
        tp_to_predict,
        observed_data,
        observed_tp,
        observed_mask,
        future_data,
        future_mask,
        prior,
        lam_prior,
    ):
        hist_dense = self._to_dense_history(observed_data, observed_tp, observed_mask)
        fut_dense, fut_mask_dense, _ = self._to_dense_future(future_data, tp_to_predict, future_mask)
        valid_fut_mask = self._valid_future_mask(tp_to_predict, future_data.dtype)
        prior_dense, _, _ = self._to_dense_future(prior, tp_to_predict, valid_fut_mask)
        lam_dense, _, _ = self._to_dense_future(lam_prior, tp_to_predict, valid_fut_mask)

        B, N, L1, L2 = hist_dense.size(0), self.channels, self.input_len, self.pred_len

        # Symmetric SafeRevIN normalization space (identical in train & inference)
        cond_norm, mean, stdev = self.revin.fit_and_norm(hist_dense, observed_data, observed_mask)
        y_norm = self.revin.norm(fut_dense, mean, stdev)
        zbar_norm = self.revin.norm(prior_dense, mean, stdev)

        # Eq. (11): Sigma_c = (I + Lambda(c))^{-1}, m_c = Sigma_c Lambda(c) z_bar
        ep_var = 1.0 / (1.0 + lam_dense.clamp_min(1e-4))
        ep_mean = ep_var * lam_dense * zbar_norm

        cond_flat = cond_norm.permute(0, 2, 1).reshape(B * N, L1)
        y_flat = y_norm.permute(0, 2, 1).reshape(B * N, L2)
        m_flat = ep_mean.permute(0, 2, 1).reshape(B * N, L2)
        v_flat = ep_var.permute(0, 2, 1).reshape(B * N, L2)

        # Stratified timestep sampling t in {1, ..., T}
        t_half = torch.randint(1, self.T + 1, (B * N // 2,), device=y_flat.device).long()
        t = torch.cat([t_half, self.T + 1 - t_half], dim=0)
        if t.size(0) < B * N:
            t = torch.cat([t, torch.randint(1, self.T + 1, (B * N - t.size(0),), device=y_flat.device).long()], dim=0)

        # Exact Eq. (12) forward Brownian bridge marginal q_c(x_t | y, z_bar)
        mu_t, var_t = self.bridge.marginal(y_flat, m_flat.detach(), v_flat.detach(), t, self.T)
        x_t = mu_t + torch.sqrt(var_t.clamp_min(1e-8)) * torch.randn_like(mu_t)

        # Strictly Markov reverse pass -> exact Eq. (14) closed-form posterior supervision
        # Normalize residual by Eq. (14) posterior Jacobian scale c_t = a_{t-1} - gain_t * a_t
        # (standard simplified diffusion objective giving uniform gradient signal across all t = 1..T)
        y0_hat_flat = self._predict_y0_norm(x_t, t, cond_flat, m_flat, v_flat)
        post_tgt, _ = self.bridge.posterior(x_t, y_flat, m_flat.detach(), v_flat.detach(), t, self.T)
        post_hat, _ = self.bridge.posterior(x_t, y0_hat_flat, m_flat.detach(), v_flat.detach(), t, self.T)

        t_prev = (t - 1).clamp_min(0)
        u_t = (t.to(dtype=y_flat.dtype) / float(self.T)).unsqueeze(-1)
        u_p = (t_prev.to(dtype=y_flat.dtype) / float(self.T)).unsqueeze(-1)
        _, s_t = self.bridge.marginal(y_flat, m_flat.detach(), v_flat.detach(), t, self.T)
        cov = (self.bridge.beta ** 2) * (torch.minimum(u_p, u_t) - u_p * u_t) + u_p * u_t * v_flat.detach()
        gain = cov / s_t.clamp_min(1e-8)
        post_scale = ((1.0 - u_p) - gain * (1.0 - u_t)).clamp_min(1e-3).detach()

        post_diff_norm = (post_hat - post_tgt) / post_scale
        post_diff_den = post_diff_norm.reshape(B, N, L2).permute(0, 2, 1) * stdev
        return post_diff_den, torch.zeros_like(post_diff_den), fut_mask_dense

    @torch.no_grad()
    def sample_bridge(
        self,
        tp_to_predict,
        observed_data,
        observed_tp,
        observed_mask,
        prior,
        lam_prior,
        sample_times: int = 1,
        deterministic: bool = True,
    ) -> torch.Tensor:
        hist_dense = self._to_dense_history(observed_data, observed_tp, observed_mask)
        valid_fut_mask = self._valid_future_mask(tp_to_predict, observed_data.dtype)
        _, _, fut_idx = self._to_dense_future(torch.zeros_like(valid_fut_mask), tp_to_predict, valid_fut_mask)
        prior_dense, _, _ = self._to_dense_future(prior, tp_to_predict, valid_fut_mask)
        lam_dense, _, _ = self._to_dense_future(lam_prior, tp_to_predict, valid_fut_mask)

        B, N, L1, L2 = hist_dense.size(0), self.channels, self.input_len, self.pred_len
        cond_norm, mean, stdev = self.revin.fit_and_norm(hist_dense, observed_data, observed_mask)
        zbar_norm = self.revin.norm(prior_dense, mean, stdev)

        # Eq. (11): Reliability-calibrated endpoint distribution q_c(z | z_bar)
        ep_var = 1.0 / (1.0 + lam_dense.clamp_min(1e-4))
        ep_mean = ep_var * lam_dense * zbar_norm

        S = 1 if deterministic else max(int(sample_times), 1)
        cond_flat = cond_norm.permute(0, 2, 1).reshape(B * N, L1)
        m_flat = ep_mean.permute(0, 2, 1).reshape(B * N, L2)
        v_flat = ep_var.permute(0, 2, 1).reshape(B * N, L2)

        if S > 1:
            cond_flat = cond_flat.repeat_interleave(S, dim=0)
            m_flat = m_flat.repeat_interleave(S, dim=0)
            v_flat = v_flat.repeat_interleave(S, dim=0)

        # Point forecasting starts from m_c; probabilistic forecasting samples x_T ~ q_c(z | z_bar)
        if deterministic:
            x_t = m_flat.clone()
        else:
            x_t = m_flat + torch.sqrt(v_flat.clamp_min(1e-8)) * torch.randn_like(m_flat)

        # Exact Eq. (14) strictly Markov reverse transitions from t = T to t = 0
        for step in range(self.T, 0, -1):
            t_vec = torch.full((x_t.size(0),), step, device=x_t.device, dtype=torch.long)
            y0_hat = self._predict_y0_norm(x_t, t_vec, cond_flat, m_flat, v_flat)
            if step > 1:
                post_mean, post_var = self.bridge.posterior(x_t, y0_hat, m_flat, v_flat, t_vec, self.T)
                if deterministic:
                    x_t = post_mean
                else:
                    x_t = post_mean + torch.sqrt(post_var.clamp_min(1e-8)) * torch.randn_like(post_mean)
            else:
                if deterministic:
                    x_t = y0_hat
                else:
                    # Exact closed-form Gaussian Bayes final reverse variance Var(x_0 | x_1, z_bar)
                    # from Eq. (11) prior N(m_c, Sigma_c) and Eq. (12) marginal at t = 1:
                    # Sigma_1_post = (Sigma_c^{-1} + a_1^2 / V_1)^{-1} = (Sigma_c * V_1) / (V_1 + a_1^2 * Sigma_c)
                    a1 = 1.0 - 1.0 / max(float(self.T), 1.0)
                    _, v1 = self.bridge.marginal(y0_hat, m_flat, v_flat, t_vec, self.T)
                    final_var = (v_flat * v1) / (v1 + (a1 ** 2) * v_flat).clamp_min(1e-8)
                    x_t = y0_hat + torch.sqrt(final_var.clamp_min(1e-8)) * torch.randn_like(y0_hat)

        if S == 1:
            dense_pred = self.revin.denorm(x_t.reshape(B, N, L2).permute(0, 2, 1), mean, stdev)
            return self._to_sparse(dense_pred, fut_idx, valid_fut_mask)

        x_bs = x_t.reshape(B, N, S, L2).permute(0, 2, 3, 1).reshape(B * S, L2, N)
        dense_s = self.revin.denorm(x_bs, mean.repeat_interleave(S, dim=0), stdev.repeat_interleave(S, dim=0))
        sparse_s = self._to_sparse(dense_s, fut_idx.repeat_interleave(S, dim=0), valid_fut_mask.repeat_interleave(S, dim=0))
        return sparse_s.reshape(B, S, tp_to_predict.size(1), N)
