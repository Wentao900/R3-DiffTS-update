import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from linear_attention_transformer import LinearAttentionTransformer
from utils.SelfAttention_Family import FullAttention, TV_AttentionLayer, TV_AttentionEncoderLayer, AttentionLayer, AttentionEncoderLayer

def get_torch_trans(heads=8, layers=1, channels=64):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=channels, nhead=heads, dim_feedforward=64, activation="gelu"
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=layers)

def get_linear_trans(heads=8,layers=1,channels=64,localheads=0,localwindow=0):

  return LinearAttentionTransformer(
        dim = channels,
        depth = layers,
        heads = heads,
        max_seq_len = 256,
        n_local_attn_heads = 0, 
        local_attn_window_size = 0,
    )

def get_custom_tv_trans(heads=8, layers=1, channels=64, dropout=0.0, pre_norm=False):
    encoder_layer = TV_AttentionLayer(
        FullAttention(mask_flag=False),
        d_t=channels//4,
        d_v=channels,
        n_heads=heads
        )
    return TV_AttentionEncoderLayer(encoder_layer, d_t=channels//4, d_v=channels, d_ff=64, activation="gelu", dropout=dropout, pre_norm=pre_norm)

def get_cross_trans(heads=8, layers=1, channels=64, dropout=0.0, pre_norm=False):
    encoder_layer = AttentionLayer(
        FullAttention(mask_flag=False),
        d_model=channels,
        n_heads=heads
    )
    return AttentionEncoderLayer(encoder_layer, d_model=channels, d_ff=64, activation="gelu", dropout=dropout, pre_norm=pre_norm)

def Conv1d_with_init(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer


class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps, embedding_dim=128, projection_dim=None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim / 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step):
        x = self.embedding[diffusion_step]
        x = self.projection1(x) 
        x = F.silu(x)
        x = self.projection2(x) 
        x = F.silu(x)
        return x

    def _build_embedding(self, num_steps, dim=64):
        steps = torch.arange(num_steps).unsqueeze(1) 
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0) 
        table = steps * frequencies 
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)  
        return table


class ResidualBlock(nn.Module):
    def __init__(self, side_dim, channels, diffusion_embedding_dim, nheads, is_linear=False, with_text=False, context_dim=None, dropout=0., attn_drop=0., pre_norm=False, pred_len=-1, use_tv=False, control_cond_dim=0, control_num_segments=1, control_num_bases=0, single_feature=False, skip_only=False):
        super().__init__()
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels)
        self.cond_projection = Conv1d_with_init(side_dim, 2 * channels, 1)
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.skip_only = skip_only
        if skip_only:
            # Initialize in the original order, then keep only the skip half for the final block.
            proj = self.output_projection
            proj.out_channels = channels
            proj.weight = nn.Parameter(proj.weight[channels:].detach().clone())
            proj.bias = nn.Parameter(proj.bias[channels:].detach().clone())
        self.dropout = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(attn_drop)

        self.is_linear = is_linear
        self.with_text = with_text
        if is_linear:
            self.time_layer = get_linear_trans(heads=nheads,layers=1,channels=channels)
            self.feature_layer = get_linear_trans(heads=nheads,layers=1,channels=channels)
        else:
            if use_tv:
                self.time_layer = get_custom_tv_trans(heads=nheads, layers=1, channels=channels, dropout=dropout, pre_norm=pre_norm)
            else:
                self.time_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)
            self.feature_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)
        if single_feature:
            # K=1 always bypasses feature attention. Construct it to preserve seeded initialization.
            self._legacy_feature_keys = tuple(self.feature_layer.state_dict())
            del self.feature_layer
        if with_text:
            self.channel_proj = nn.Linear(context_dim, channels)
            self.cross_modal_layer = get_cross_trans(heads=nheads, layers=1, channels=channels, dropout=dropout, pre_norm=pre_norm)
        self.control_film = None
        self.control_film_shared = None
        self.control_num_segments = int(control_num_segments)
        self.control_num_bases = int(control_num_bases)
        self.control_slots = self.control_num_bases if self.control_num_bases > 0 else self.control_num_segments
        if control_cond_dim > 0:
            # Zero-initialized, bias-free FiLM guarantees exact null-condition identity when control_emb == 0.
            self.control_film = nn.Linear(diffusion_embedding_dim, 2 * channels * self.control_slots, bias=False)
            nn.init.zeros_(self.control_film.weight)
            if self.control_slots > 1:
                # Shared future-horizon FiLM component: provides strong inductive bias when near/far move coherently.
                self.control_film_shared = nn.Linear(diffusion_embedding_dim, 2 * channels, bias=False)
                nn.init.zeros_(self.control_film_shared.weight)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        for key in getattr(self, "_legacy_feature_keys", ()):
            state_dict.pop(f"{prefix}feature_layer.{key}", None)
        if self.skip_only:
            for name, param in self.output_projection.named_parameters():
                key = f"{prefix}output_projection.{name}"
                value = state_dict.get(key)
                legacy_shape = (2 * param.shape[0], *param.shape[1:])
                if isinstance(value, torch.Tensor) and value.shape == legacy_shape:
                    state_dict[key] = value[param.shape[0]:].clone()
        super()._load_from_state_dict(state_dict, prefix, *args)

    # fusing information along L
    def forward_time(self, y, base_shape):
        B, channel, K, L = base_shape
        if L == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 2, 1, 3).reshape(B * K, channel, L)

        if self.is_linear:
            y = self.time_layer(y.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            y = self.time_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, K, channel, L).permute(0, 2, 1, 3).reshape(B, channel, K * L)
        return y


    # fusing information along K
    def forward_feature(self, y, base_shape):
        B, channel, K, L = base_shape
        if K == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 3, 1, 2).reshape(B * L, channel, K)
        if self.is_linear:
            y = self.feature_layer(y.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            y = self.feature_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, L, channel, K).permute(0, 2, 3, 1).reshape(B, channel, K * L)
        return y
    
    def forward_time_TV(self, yt, yv, base_shape):
        B, channel, K, L = base_shape
        if L == 1:
            return yt, yv
        yt = yt.reshape(B, -1, K, L).permute(0, 2, 1, 3).reshape(B * K, -1, L)
        yv = yv.reshape(B, -1, K, L).permute(0, 2, 1, 3).reshape(B * K, -1, L)

        yt, yv, attn = self.time_layer(yt, yv)

        yt = yt.reshape(B, K, -1, L).permute(0, 2, 1, 3).reshape(B, -1, K * L)
        yv = yv.reshape(B, K, -1, L).permute(0, 2, 1, 3).reshape(B, -1, K * L)
        return yt, yv, attn

    def forward_time_TV_nosep(self, yt, yv, base_shape):
        B, channel, K, L = base_shape
        if L == 1:
            return yt, yv
        yt = yt.reshape(B, -1, K, L).permute(0, 2, 1, 3).reshape(B * K, -1, L)
        yv = yv.reshape(B, -1, K, L).permute(0, 2, 1, 3).reshape(B * K, -1, L)

        y = torch.cat([yt, yv], dim=1)

        if self.is_linear:
            y = self.time_layer(y.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            y = self.time_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, K, channel, L).permute(0, 2, 1, 3).reshape(B, channel, K * L)
        return y

    def forward(self, x, cond_info, diffusion_emb, timesteps_emb=None, context=None, control_emb=None, control_time_mask=None):
        B, channel, K, L = x.shape
        base_shape = x.shape
        x = x.reshape(B, channel, K * L)

        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1) 
        y = x + diffusion_emb 

        atten_series_timestamp = None
        if self.is_linear:
            y = self.forward_time(y, base_shape) 
        elif timesteps_emb is not None:
            timesteps_emb, y, atten_series_timestamp = self.forward_time_TV(timesteps_emb, y, base_shape)
        else:
            y = self.forward_time(y, base_shape) 
        y = self.forward_feature(y, base_shape) 
        
        attn_series_text = None
        if self.with_text and context is not None:
            context = self.channel_proj(context.permute(0,2,1)).permute(0,2,1) 
            y, attn_series_text = self.cross_modal_layer(y, context) 

        y = self.attn_drop(y)

        if self.control_film is not None and control_emb is not None:
            film_raw = self.control_film(control_emb)
            if self.control_slots > 1 and control_time_mask is not None:
                # Hierarchical Shared + Segment/Basis-Residual FiLM: (B, S, C) x (B, S, K*L) -> (B, C, K*L).
                S = self.control_slots
                film_seg = film_raw.reshape(B, S, 2, channel)
                gammas = film_seg[:, :, 0, :]
                betas = film_seg[:, :, 1, :]
                if self.control_film_shared is not None:
                    g_sh, b_sh = torch.chunk(self.control_film_shared(control_emb), 2, dim=-1)
                    gammas = gammas + g_sh.unsqueeze(1)
                    betas = betas + b_sh.unsqueeze(1)
                masks = control_time_mask.reshape(B, S, K * L).to(y)
                gamma_t = torch.einsum("bsc,bsn->bcn", gammas, masks)
                beta_t = torch.einsum("bsc,bsn->bcn", betas, masks)
                y = y + y * gamma_t + beta_t
            else:
                gamma, beta = torch.chunk(film_raw.unsqueeze(-1), 2, dim=1)
                if control_time_mask is not None:
                    m = control_time_mask.reshape(B, 1, K * L).to(y)
                    y = y + m * (y * gamma + beta)
                else:
                    y = y * (1.0 + gamma) + beta

        y = self.mid_projection(y)
        y = self.dropout(y)

        _, cond_dim, _, _ = cond_info.shape
        cond_info = cond_info.reshape(B, cond_dim, K * L)
        cond_info = self.cond_projection(cond_info)
        y = y + cond_info 

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)  
        y = self.output_projection(y)
        if self.skip_only:
            if self.training and self.dropout.p:
                # Preserve the skip channels' positions in the original seeded dropout mask.
                y = self.dropout(F.pad(y, (0, 0, channel, 0)))[:, channel:]
            return None, y.reshape(base_shape), timesteps_emb, atten_series_timestamp, attn_series_text
        y = self.dropout(y)

        residual, skip = torch.chunk(y, 2, dim=1) 
        x = x.reshape(base_shape) 
        residual = residual.reshape(base_shape) 
        skip = skip.reshape(base_shape) 
        return (x + residual) / math.sqrt(2.0), skip, timesteps_emb, atten_series_timestamp, attn_series_text 

class diff_CSDI(nn.Module):
    def __init__(self, config, inputdim=2, mode_num=0, *, single_feature=False):
        super().__init__()
        self.channels = config["channels"]
        self.mode_num = mode_num
        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )
        self.lookback_len = config["lookback_len"]
        self.pred_len = config["pred_len"]
        self.with_timestep = config["with_timestep"]
        dropout = config["dropout"]
        attn_drop = config["attn_drop"]
        self.pre_norm = config["pre_norm"]
        self.time_weight= config["time_weight"]
        self.save_attn = config["save_attn"]

        self.input_projection = Conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = Conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = Conv1d_with_init(self.channels, 1, 1)
        nn.init.zeros_(self.output_projection2.weight)

        self.dropout = nn.Dropout(dropout)
        self.control_cond_dim = int(config.get("control_cond_dim", 0))
        self.control_antisymmetric = bool(config.get("control_antisymmetric", False))
        self.control_future_only = bool(config.get("control_future_only", False))
        self.control_num_segments = max(int(config.get("control_num_segments", 1)), 1)
        self.control_horizon_bases = bool(config.get("control_horizon_bases", False))
        self.control_timestep_gate = bool(config.get("control_timestep_gate", False))
        self.control_output_skip = bool(config.get("control_output_skip", False))
        self.control_num_bases = 3 if self.control_horizon_bases else 0
        self.control_encoder = None
        if self.control_cond_dim > 0:
            if self.control_antisymmetric:
                # Odd, bias-free MLP: f(-c) = -f(c), f(0) = 0 -> mathematically prevents era/intercept memorization!
                self.control_encoder = nn.Sequential(
                    nn.Linear(self.control_cond_dim, config["diffusion_embedding_dim"], bias=False),
                    nn.Tanh(),
                    nn.Linear(config["diffusion_embedding_dim"], config["diffusion_embedding_dim"], bias=False),
                    nn.Tanh(),
                )
            else:
                self.control_encoder = nn.Sequential(
                    nn.Linear(self.control_cond_dim, config["diffusion_embedding_dim"]),
                    nn.SiLU(),
                    nn.Linear(config["diffusion_embedding_dim"], config["diffusion_embedding_dim"]),
                    nn.SiLU(),
                )

        self.control_time_gate = None
        self.control_out_skip = None
        if self.control_cond_dim > 0 and self.control_timestep_gate:
            # Scalar positive diffusion-step envelope g(t) in (0, 1); preserves oddness f(t, -c) = -f(t, c).
            self.control_time_gate = nn.Linear(config["diffusion_embedding_dim"], 1)
        if self.control_cond_dim > 0 and self.control_output_skip:
            skip_bases = self.control_num_bases if self.control_num_bases > 0 else self.control_num_segments
            self.control_out_skip = nn.Linear(config["diffusion_embedding_dim"], skip_bases, bias=False)
            nn.init.zeros_(self.control_out_skip.weight)
        if self.control_horizon_bases and self.pred_len > 0:
            # Smooth 3-basis horizon kernel on future steps [lookback_len : L], zero on lookback:
            # phi_0 = 1 - h (near), phi_1 = h (far/accumulation), phi_2 = 4*h*(1-h) (mid/inflection/impulse).
            h = torch.linspace(0.0, 1.0, self.pred_len) if self.pred_len > 1 else torch.ones(1)
            phi = torch.zeros(3, self.lookback_len + self.pred_len)
            phi[0, self.lookback_len:] = 1.0 - h
            phi[1, self.lookback_len:] = h
            phi[2, self.lookback_len:] = 4.0 * h * (1.0 - h)
            self.register_buffer("horizon_basis_kernel", phi, persistent=False)

        if self.with_timestep:
            self.timestep_projection1 = Conv1d_with_init(self.channels//4, self.channels//4, 1)
            self.timestep_projection2 = Conv1d_with_init(self.channels//4, 1, 1)
            nn.init.zeros_(self.timestep_projection2.weight)
            self.weight_mlp = nn.Sequential(
                nn.Linear(self.lookback_len, 16),
                nn.GELU(),
                nn.Linear(16, 2),
                nn.Softmax(dim=-1)
            )   

        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(
                    side_dim=config["side_dim"],
                    channels=self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                    is_linear=config["is_linear"],
                    with_text=config["with_texts"],
                    context_dim=config["context_dim"],
                    dropout=dropout,
                    attn_drop=attn_drop,
                    pre_norm=self.pre_norm,
                    pred_len=self.pred_len,
                    use_tv=config.get("with_timestep", False),
                    control_cond_dim=self.control_cond_dim,
                    control_num_segments=self.control_num_segments,
                    control_num_bases=self.control_num_bases,
                    single_feature=single_feature,
                    skip_only=single_feature and index == config["layers"] - 1,
                )
                for index in range(config["layers"])
            ]
        )

    @torch.no_grad()
    def fold_segment_film(self):
        """Replace each frozen segment projection W_s by W_s + W_shared for inference."""
        if self.training or any(p.requires_grad for p in self.parameters()):
            raise RuntimeError("FiLM folding requires a frozen model in evaluation mode")
        if hasattr(self, "_folded_segment_film"):
            return
        if not self.residual_layers or any(layer.control_film_shared is None for layer in self.residual_layers):
            raise ValueError("FiLM folding requires shared and segment projections in every residual block")
        for layer in self.residual_layers:
            weight = layer.control_film.weight
            weight.view(layer.control_slots, -1, weight.shape[1]).add_(layer.control_film_shared.weight)
            # Deregister the old module so strict loading rejects stray shared weights.
            del layer.control_film_shared
            layer.control_film_shared = None
        # An explicit format marker distinguishes a folded checkpoint from an incomplete training one.
        self.register_buffer("_folded_segment_film", weight.new_empty(0))

    def forward(self, x, cond_info, diffusion_step, cfg_mask, timestep_emb=None, size_emb=None, context=None, control_cond=None):
        B, inputdim, K, L = x.shape
        obs = x[:, 0, :, :self.lookback_len]
        x = x.reshape(B, inputdim, K * L)
        x = self.input_projection(x) 
        x = self.dropout(x)
        x = F.relu(x)
        if timestep_emb is not None:
            timestep_emb = timestep_emb.reshape(B, -1, K*L)
        if size_emb is not None:
            size_emb = size_emb.reshape(B, -1, K*L)
            x = torch.cat([x,  size_emb], dim=1)
        if context is not None and cfg_mask is not None:
            cfg_mask = cfg_mask[:, None, None].repeat(1, context.shape[1], context.shape[2])
            context = context * cfg_mask
        x = x.reshape(B, self.channels, K, L)

        diffusion_emb = self.diffusion_embedding(diffusion_step) 
        control_emb = None
        if self.control_encoder is not None and control_cond is not None:
            cond_vec = control_cond.to(x)
            if cfg_mask is not None:
                cond_vec = cond_vec * cfg_mask.to(x).reshape(-1, 1)
            active = (cond_vec.abs().sum(dim=-1, keepdim=True) > 0).to(x.dtype)
            control_emb = self.control_encoder(cond_vec) * active
            if self.control_time_gate is not None:
                t_gate = torch.sigmoid(self.control_time_gate(diffusion_emb))
                control_emb = control_emb * t_gate

        skip = []
        timestep_emb_ls = []
        attn = []
        control_time_mask = None
        if control_emb is not None:
            if self.control_horizon_bases:
                phi = self.horizon_basis_kernel[:, :L].to(x)  # (3, L)
                control_time_mask = phi.unsqueeze(0).unsqueeze(2).expand(B, -1, K, -1)
            elif self.control_num_segments > 1:
                # Partition future horizon [lookback_len : L] into equal contiguous segments (zero on lookback!).
                control_time_mask = x.new_zeros((B, self.control_num_segments, K, L))
                fut_len = L - self.lookback_len
                edges = [int(round(self.lookback_len + fut_len * s / self.control_num_segments)) for s in range(self.control_num_segments + 1)]
                for s_idx in range(self.control_num_segments):
                    control_time_mask[:, s_idx, :, edges[s_idx]:edges[s_idx + 1]] = 1.0
            elif self.control_future_only:
                control_time_mask = x.new_zeros((B, 1, K, L))
                control_time_mask[:, :, :, self.lookback_len:] = 1.0
        for layer in self.residual_layers: 
            x, skip_connection, timestep_emb, attn_time, attn_text = layer(x, cond_info, diffusion_emb, timestep_emb, context, control_emb=control_emb, control_time_mask=control_time_mask) 
            skip.append(skip_connection)
            timestep_emb_ls.append(timestep_emb)
            attn.append((attn_time, attn_text))

        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = x.reshape(B, self.channels, K * L) 
        x = self.output_projection1(x)
        x = self.dropout(x)
        x = F.relu(x)
        x = self.output_projection2(x)
        x = x.reshape(B, K, L)
        if self.control_out_skip is not None and control_emb is not None and control_time_mask is not None:
            # Antisymmetric zero-init output skip along the exact same horizon basis (only 96 params!).
            skip_coeff = self.control_out_skip(control_emb)  # (B, S)
            skip_curve = torch.einsum("bs,bskl->bkl", skip_coeff, control_time_mask)
            x = x + skip_curve

        if timestep_emb is not None:
            timestep_pred = torch.sum(torch.stack(timestep_emb_ls), dim=0) / math.sqrt(len(self.residual_layers)) 
            timestep_pred = timestep_pred.reshape(B, self.channels//4, K * L)
            timestep_pred = self.timestep_projection1(timestep_pred)
            timestep_pred = F.relu(timestep_pred)
            timestep_pred = self.timestep_projection2(timestep_pred)
            timestep_pred = timestep_pred.reshape(B, K, L)

            error = timestep_pred[:, :, :self.lookback_len] - obs
            conb_w = self.weight_mlp(error).unsqueeze(2) 
            x = torch.stack([x, timestep_pred], dim=-1) 
            x = torch.sum(x * conb_w, dim=-1) 
        if self.save_attn:
            return x, attn 
        else:
            return x
