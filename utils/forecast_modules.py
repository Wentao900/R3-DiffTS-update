import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.text_control_primitives import build_shape_bases


class SegmentPatternRouter(nn.Module):
    def __init__(self, stats_dim, text_dim, hidden_dim, num_experts, horizons, temperature, *, segment_control=False):
        super().__init__()
        self.horizons = tuple(horizons)
        self.num_experts = num_experts
        self.temperature = temperature
        self.numeric = nn.Sequential(
            nn.Linear(stats_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(horizons) * num_experts),
        )
        self.text = nn.ModuleDict({
            "projection": nn.Linear(text_dim, hidden_dim),
            "queries": nn.Embedding(len(horizons), hidden_dim),
            "experts": nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, num_experts)),
        }) if text_dim else None
        self.register_buffer("text_share", torch.zeros(len(horizons)))
        segment_index = torch.bucketize(torch.arange(1, horizons[-1] + 1), torch.tensor(horizons))
        self.register_buffer("segment_index", segment_index, persistent=False)
        if segment_control:
            starts = (0, *horizons[:-1])
            if len(horizons) != 2 or min(end - start for start, end in zip(starts, horizons)) < 2:
                raise ValueError("Segment text control requires two segments with at least two steps each")
            ramps = torch.zeros(len(horizons), horizons[-1])
            for i, (start, end) in enumerate(zip(starts, horizons)):
                ramps[i, start:end] = torch.linspace(0, 1, end - start)
            self.register_buffer("control_gain", torch.zeros(len(horizons)))
            self.register_buffer("control_ramps", ramps, persistent=False)
            self.register_buffer("control_bases", torch.from_numpy(build_shape_bases(horizons)), persistent=False)

    def control_delta(self, future, controls, text_mask, target_index):
        if controls is None:
            return torch.zeros_like(future)
        if isinstance(controls, dict):
            directions = controls["directions"].to(future)
            intensities = controls.get("intensities")
            shape_weights = controls.get("shape_weights")
            if intensities is not None:
                scale = directions * intensities.to(future) * self.control_gain.to(future)
            else:
                scale = directions * self.control_gain.to(future)
        else:
            scale = controls.to(future) * self.control_gain.to(future)
            shape_weights = None
        if text_mask is not None:
            scale = scale * text_mask.reshape(len(future), -1).gt(0).any(dim=-1, keepdim=True)
        delta = torch.zeros_like(future)
        horizon = future.shape[-1]
        if shape_weights is None:
            delta[:, target_index] = (scale @ self.control_ramps.to(future))[:, :horizon]
        else:
            # Localized multi-shape combination: (B, S, 4) x (S, 4, H) -> (B, S, H), weighted by scale (B, S).
            bases = self.control_bases[:, :, :horizon].to(future)
            sw = shape_weights.to(future)
            shaped = torch.einsum("bsk,skh->bsh", sw, bases)
            delta[:, target_index] = torch.einsum("bs,bsh->bh", scale, shaped)
        return delta

    def forward(self, stats, text_tokens=None, text_mask=None):
        batch_size = stats.shape[0]
        numeric_logits = self.numeric(stats).reshape(batch_size, len(self.horizons), self.num_experts)
        numeric = (numeric_logits / self.temperature).softmax(dim=-1)
        available = torch.zeros(batch_size, device=stats.device, dtype=torch.bool)
        textual = torch.zeros_like(numeric)
        if self.text is not None and text_tokens is not None:
            tokens, token_mask = text_tokens
            token_mask = token_mask.bool()
            available = token_mask.any(dim=-1)
            if text_mask is not None:
                available = available & text_mask.reshape(batch_size, -1).gt(0).any(dim=-1)
            features = self.text["projection"](tokens.to(stats))
            queries = self.text["queries"].weight
            scores = queries @ features.transpose(1, 2) / math.sqrt(features.shape[-1])
            attention = scores.masked_fill(~token_mask[:, None, :], torch.finfo(scores.dtype).min).softmax(dim=-1)
            context = attention @ features + queries
            textual = (self.text["experts"](context) / self.temperature).softmax(dim=-1)
            textual = torch.where(available[:, None, None], textual, 0.0)
        share = self.text_share[None, :, None] * available[:, None, None]
        numeric_weight = (1 - share) * numeric
        text_weight = share * textual
        return {
            "pi_numeric": numeric,
            "pi_text": textual,
            "numeric_weight": numeric_weight,
            "text_weight": text_weight,
            "pi": numeric_weight + text_weight,
            "guidance_scale": share.squeeze(-1),
            "text_available": available,
        }

    def mix(self, weights, expert_futures):
        by_step = weights.index_select(1, self.segment_index[:expert_futures.shape[-1]])
        return (by_step.transpose(1, 2).unsqueeze(2) * expert_futures).sum(dim=1)


class ForecastProjectionHead(nn.Module):
    def __init__(self, lookback_len, output_len, cond_dim=0, hidden_dim=128, dropout=0.0):
        super().__init__()
        self.lookback_len = int(lookback_len)
        self.output_len = int(output_len)
        self.cond_dim = int(cond_dim)
        self.hist_proj = nn.Sequential(
            nn.Linear(self.lookback_len, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.cond_proj = nn.Linear(self.cond_dim, hidden_dim) if self.cond_dim > 0 else None
        self.output_proj = nn.Linear(hidden_dim, self.output_len)

    def forward(self, history, cond_vec=None):
        batch_size, feature_dim, _ = history.shape
        hidden = self.hist_proj(history.reshape(batch_size * feature_dim, self.lookback_len))
        if self.cond_proj is not None and cond_vec is not None:
            cond_hidden = self.cond_proj(cond_vec).unsqueeze(1).expand(-1, feature_dim, -1)
            hidden = hidden + cond_hidden.reshape(batch_size * feature_dim, -1)
        forecast = self.output_proj(hidden).reshape(batch_size, feature_dim, self.output_len)
        return forecast


class CoarseForecastHead(nn.Module):
    def __init__(self, lookback_len, pred_len, cond_dim=0, hidden_dim=128, coarse_factor=4, dropout=0.0):
        super().__init__()
        self.pred_len = int(pred_len)
        self.coarse_factor = max(int(coarse_factor), 1)
        self.coarse_len = max(int(math.ceil(self.pred_len / self.coarse_factor)), 1)
        self.core = ForecastProjectionHead(
            lookback_len=lookback_len,
            output_len=self.coarse_len,
            cond_dim=cond_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, history, cond_vec=None):
        coarse = self.core(history, cond_vec=cond_vec)
        batch_size, feature_dim, coarse_len = coarse.shape
        upsampled = F.interpolate(
            coarse.reshape(batch_size * feature_dim, 1, coarse_len),
            size=self.pred_len,
            mode='linear',
            align_corners=False,
        )
        return upsampled.reshape(batch_size, feature_dim, self.pred_len)


class UncertaintyHead(nn.Module):
    def __init__(self, lookback_len, pred_len, cond_dim=0, hidden_dim=128, dropout=0.0):
        super().__init__()
        self.loc_head = ForecastProjectionHead(
            lookback_len=lookback_len,
            output_len=pred_len,
            cond_dim=cond_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.logvar_head = ForecastProjectionHead(
            lookback_len=lookback_len,
            output_len=pred_len,
            cond_dim=cond_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, history, cond_vec=None):
        loc = self.loc_head(history, cond_vec=cond_vec)
        logvar = self.logvar_head(history, cond_vec=cond_vec).clamp(min=-6.0, max=4.0)
        return loc, logvar


def mean_pool_context(context):
    if context is None:
        return None
    if context.dim() != 3:
        raise ValueError(f'context must have shape (B, C, T), got {tuple(context.shape)}')
    return context.mean(dim=-1)
