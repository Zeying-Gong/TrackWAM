"""Self-contained PyTorch inference architecture for TrackWAM-v1 (Baseline Preview).

Implements the exact v1 inference graph:
  1. Frozen DINOv2 ViT-S/14 visual patch encoder (224x224 -> 256x384).
  2. GoalMetaQueryAdapter: Read-Write-Read fusion over causal 4-frame history,
     first-frame target appearance template, and optional polar UWB cues.
  3. 16-block Layerwise Rectified-Flow Action Expert (predicting 7x4 planar
     SE(2) trajectory [x, y, sin(yaw), cos(yaw)] over 0.7s).
  4. Auxiliary Target Geometry Head predicting [log(r), cos(theta), sin(theta)].
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TrackWAMv1Config:
    """Architecture hyperparameters for the TrackWAM-v1 baseline checkpoint."""

    visual_dim: int = 384
    backbone_dim: int = 2560
    query_count: int = 64
    fusion_layers: int = 3
    fusion_heads: int = 6
    conditioning_slots: int = 16
    action_dim: int = 4
    horizon: int = 7
    model_dim: int = 1024
    num_blocks: int = 16
    num_heads: int = 32
    ff_multiplier: int = 4
    sampling_steps: int = 4
    tap_offset: int = 12


def polar_features(
    polar: torch.Tensor,
    valid: torch.Tensor,
    age_s: torch.Tensor,
    *,
    range_scale: float = 10.0,
    max_age_s: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode robot-frame polar UWB measurements [r (m), theta (rad)]."""
    if polar.ndim != 2 or polar.shape[-1] != 2 or not polar.is_floating_point():
        raise ValueError("polar must be floating [B, 2] = [range_m, bearing_rad]")
    if valid.dtype != torch.bool or valid.shape != polar.shape[:1] or age_s.shape != valid.shape:
        raise ValueError("valid bool[B] and age_s[B] required")
    if not torch.isfinite(age_s[valid]).all() or (age_s[valid] < 0).any():
        raise ValueError("valid UWB measurement requires finite nonnegative age")
    usable = valid & (age_s <= max_age_s)
    if not torch.isfinite(polar[usable]).all() or (polar[usable, 0] < 0).any():
        raise ValueError("usable UWB requires finite r >= 0 and theta")
    p = torch.where(usable[:, None], polar, torch.zeros_like(polar))
    age = torch.where(usable, age_s, torch.zeros_like(age_s))
    features = torch.stack(
        [
            p[:, 0] / range_scale,
            p[:, 1].sin(),
            p[:, 1].cos(),
            age / max_age_s,
            usable.to(p.dtype),
        ],
        dim=-1,
    )
    return features * usable[:, None], usable


class MetaQueryTokens(nn.Module):
    """Learned query embeddings conditioned via goal-visual fusion."""

    def __init__(self, hidden_size: int = 2560, count: int = 64) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.count = count
        self.embeddings = nn.Parameter(torch.empty(count, hidden_size))
        nn.init.normal_(self.embeddings, std=0.02)

    def forward(self) -> torch.Tensor:
        return self.embeddings


class ReadWriteRead(nn.Module):
    """Bidirectional read-write-reread cross-modal fusion block."""

    def __init__(self, dim: int = 384, heads: int = 6) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.read = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.write = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.reread = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(4))

    def forward(
        self,
        query: torch.Tensor,
        prompt: torch.Tensor,
        prompt_valid: torch.Tensor,
        visual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u = torch.cat([query, prompt], dim=1)
        mask = torch.cat(
            [
                torch.zeros(query.shape[:2], dtype=torch.bool, device=query.device),
                ~prompt_valid,
            ],
            dim=1,
        )
        u = self.norms[0](u + self.self_attn(u, u, u, key_padding_mask=mask, need_weights=False)[0])
        u = self.norms[1](u + self.read(u, visual, visual, need_weights=False)[0])
        z = self.norms[2](visual + self.write(visual, u, u, key_padding_mask=mask, need_weights=False)[0])
        u = self.norms[3](u + self.reread(u, z, z, need_weights=False)[0])
        return u[:, : query.shape[1]], z


class GoalMetaQueryAdapter(nn.Module):
    """Fuses causal DINOv2 frame history, target crop template, and optional UWB."""

    def __init__(
        self,
        dim: int = 384,
        backbone_dim: int = 2560,
        query_count: int = 64,
        fusion_layers: int = 3,
        fusion_heads: int = 6,
        slots: int = 16,
    ) -> None:
        super().__init__()
        self.metaquery = MetaQueryTokens(hidden_size=backbone_dim, count=query_count)
        self.query_in = nn.Linear(backbone_dim, dim)
        self.polar_encoder = nn.Sequential(nn.Linear(5, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_encoder = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.kind = nn.Parameter(torch.randn(2, dim) * 0.02)
        self.fusion = nn.ModuleList(ReadWriteRead(dim, fusion_heads) for _ in range(fusion_layers))
        self.slot_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(slots))
        self.to_wla = nn.Linear(dim, backbone_dim)
        self.mapping = tuple(i * (fusion_layers - 1) // (slots - 1) for i in range(slots))

    def forward(
        self,
        visual: torch.Tensor,
        template: torch.Tensor,
        template_valid: torch.Tensor,
        polar: torch.Tensor,
        uwb_valid: torch.Tensor,
        age_s: torch.Tensor,
        times: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        if visual.ndim != 4 or visual.shape[2] != 256 or visual.shape[3] != 384:
            raise ValueError("visual must have shape [B, T, 256, 384]")
        b, t, _, d = visual.shape
        if (
            times.shape != (b, t)
            or not torch.isfinite(times).all()
            or (times > 0).any()
            or (times[:, 1:] < times[:, :-1]).any()
            or (times[:, -1] != 0).any()
        ):
            raise ValueError("times must be ordered causal offsets ending at zero")
        if template.shape != (b, 256, d) or template_valid.shape != (b,) or template_valid.dtype != torch.bool:
            raise ValueError("template [B, 256, 384] and template_valid bool[B] required")

        pf, usable = polar_features(polar, uwb_valid, age_s)
        if not (template_valid | usable).all():
            raise ValueError("At least one valid goal modality (RGB template or fresh UWB) is required")

        safe_template = torch.where(template_valid[:, None, None], template, torch.zeros_like(template))
        crop = (
            F.adaptive_avg_pool2d(safe_template.transpose(1, 2).reshape(b, d, 16, 16), (4, 4))
            .flatten(2)
            .transpose(1, 2)
        )
        prompt = torch.cat([crop + self.kind[0], self.polar_encoder(pf)[:, None] + self.kind[1]], dim=1)
        prompt_valid = torch.cat([template_valid[:, None].expand(-1, 16), usable[:, None]], dim=1)

        z = (visual + self.time_encoder(times[:, :, None])[:, :, None]).flatten(1, 2)
        q = self.query_in(self.metaquery())[None].expand(b, -1, -1)

        states: list[torch.Tensor] = []
        for block in self.fusion:
            q, z = block(q, prompt, prompt_valid, z)
            states.append(q)

        slots = [self.to_wla(norm(states[idx])) for norm, idx in zip(self.slot_norm, self.mapping)]
        taps = tuple([slots[0]] * 12 + slots)
        return taps, q


def _sinusoidal_time_embedding(t: torch.Tensor, dimension: int) -> torch.Tensor:
    half = dimension // 2
    exponent = -math.log(10_000) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1)
    angles = t.float().unsqueeze(1) * 1_000 * exponent.exp().unsqueeze(0)
    return torch.cat((angles.sin(), angles.cos()), dim=1)


class _TimestepEncoder(nn.Module):
    def __init__(self, model_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(256, model_dim)
        self.linear_2 = nn.Linear(model_dim, model_dim)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half = 128
        exponent = -math.log(10_000) * torch.arange(half, device=timestep.device, dtype=torch.float32) / (half - 1)
        angles = timestep.float().unsqueeze(1) * exponent.exp().unsqueeze(0)
        features = torch.cat((angles.cos(), angles.sin()), dim=1).to(dtype=self.linear_1.weight.dtype)
        return self.linear_2(F.silu(self.linear_1(features)))


class _ResidualActionEncoder(nn.Module):
    def __init__(self, model_dim: int) -> None:
        super().__init__()
        self.w2 = nn.Linear(model_dim * 2, model_dim)
        self.w3 = nn.Linear(model_dim, model_dim)

    def forward(self, action_features: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        batch_size, horizon, dim = action_features.shape
        half = dim // 2
        exponent = -math.log(10_000) * torch.arange(half, device=action_features.device, dtype=torch.float32) / half
        angles = timestep.float().view(batch_size, 1, 1) * exponent.exp().view(1, 1, -1)
        timestep_features = (
            torch.cat((angles.sin(), angles.cos()), dim=-1)
            .expand(-1, horizon, -1)
            .to(dtype=action_features.dtype)
        )
        encoded = self.w3(F.silu(self.w2(torch.cat((action_features, timestep_features), dim=-1))))
        return action_features + encoded


def _qk_normalized_attention(
    attention: nn.MultiheadAttention,
    query: torch.Tensor,
    key_value: torch.Tensor,
) -> torch.Tensor:
    batch_size, query_length, model_dim = query.shape
    key_length = key_value.shape[1]
    head_dim = model_dim // attention.num_heads
    weight = attention.in_proj_weight
    bias = attention.in_proj_bias

    q = F.linear(query, weight[:model_dim], bias[:model_dim])
    k = F.linear(key_value, weight[model_dim : 2 * model_dim], bias[model_dim : 2 * model_dim])
    v = F.linear(key_value, weight[2 * model_dim :], bias[2 * model_dim :])

    q = q.reshape(batch_size, query_length, attention.num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, key_length, attention.num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, key_length, attention.num_heads, head_dim).transpose(1, 2)

    q = (q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dtype=q.dtype)
    k = (k * torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dtype=k.dtype)

    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    weights = F.softmax(logits, dim=-1, dtype=torch.float32).to(dtype=query.dtype)
    output = torch.matmul(weights, v).transpose(1, 2).reshape(batch_size, query_length, model_dim)
    return F.linear(output, attention.out_proj.weight, attention.out_proj.bias)


class ActionExpertBlock(nn.Module):
    """Alternating cross-/self-attention DiT block with gated AdaLN-Zero time modulation."""

    def __init__(
        self,
        *,
        uses_cross_attention: bool,
        model_dim: int = 1024,
        backbone_dim: int = 2560,
        num_heads: int = 32,
        ff_multiplier: int = 4,
    ) -> None:
        super().__init__()
        self.uses_cross_attention = uses_cross_attention
        self.attention_norm = nn.LayerNorm(model_dim)
        self.time_modulation = nn.Linear(model_dim, model_dim * 6)
        self.context_projection = nn.Linear(backbone_dim, model_dim) if uses_cross_attention else None
        self.attention = nn.MultiheadAttention(model_dim, num_heads, dropout=0.0, batch_first=True)
        self.ff_norm = nn.LayerNorm(model_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, model_dim * ff_multiplier),
            nn.SiLU(),
            nn.Dropout(0.0),
            nn.Linear(model_dim * ff_multiplier, model_dim),
        )
        self.residual_dropout = nn.Dropout(0.0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context: torch.Tensor | None,
        time_embedding: torch.Tensor,
    ) -> torch.Tensor:
        (
            shift_attn,
            scale_attn,
            gate_attn_delta,
            shift_ff,
            scale_ff,
            gate_ff_delta,
        ) = self.time_modulation(F.silu(time_embedding)).chunk(6, dim=-1)

        normalized = self.attention_norm(hidden_states)
        normalized = normalized * (1.0 + torch.tanh(scale_attn)[:, None]) + torch.tanh(shift_attn)[:, None]
        gate_attn = torch.tanh(gate_attn_delta)
        gate_ff = torch.tanh(gate_ff_delta)

        if self.uses_cross_attention:
            assert context is not None and self.context_projection is not None
            key_value = self.context_projection(context.to(dtype=self.context_projection.weight.dtype))
        else:
            key_value = normalized

        attn_out = _qk_normalized_attention(self.attention, normalized, key_value)
        hidden_states = hidden_states + attn_out * gate_attn[:, None]

        ff_in = self.ff_norm(hidden_states)
        ff_in = ff_in * (1.0 + torch.tanh(scale_ff)[:, None]) + torch.tanh(shift_ff)[:, None]
        ff_out = self.feed_forward(ff_in)
        return hidden_states + ff_out * gate_ff[:, None]


class LayerwiseActionExpert(nn.Module):
    """Rectified-flow velocity field network conditioned on layerwise adapter taps."""

    def __init__(self, config: TrackWAMv1Config) -> None:
        super().__init__()
        self.config = config
        self.tap_indices = tuple(range(config.tap_offset, config.tap_offset + config.num_blocks))
        self.action_in = nn.Linear(config.action_dim, config.model_dim)
        self.action_encoder = _ResidualActionEncoder(config.model_dim)
        self.position_embedding = nn.Parameter(torch.empty(1, config.horizon, config.model_dim))
        self.timestep_encoder = _TimestepEncoder(config.model_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(config.model_dim, config.model_dim * 2),
            nn.SiLU(),
            nn.Linear(config.model_dim * 2, config.model_dim),
        )
        self.blocks = nn.ModuleList(
            ActionExpertBlock(
                uses_cross_attention=(idx % 2 == 0),
                model_dim=config.model_dim,
                backbone_dim=config.backbone_dim,
                num_heads=config.num_heads,
                ff_multiplier=config.ff_multiplier,
            )
            for idx in range(config.num_blocks)
        )
        self.output_norm = nn.LayerNorm(config.model_dim)
        self.output_time_affine = nn.Linear(config.model_dim, config.model_dim * 2)
        self.action_out = nn.Linear(config.model_dim, config.action_dim)

    def forward(
        self,
        taps: Sequence[torch.Tensor],
        noisy_actions: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        param_dtype = self.action_in.weight.dtype
        timestep = (t.to(device=noisy_actions.device) * 1_000).long()

        x = self.action_in(noisy_actions.to(dtype=param_dtype))
        x = self.action_encoder(x, timestep)
        x = x + self.position_embedding.to(device=x.device, dtype=x.dtype)

        sin_time = _sinusoidal_time_embedding(t.to(device=x.device), self.config.model_dim).to(dtype=param_dtype)
        time_emb = self.time_mlp(sin_time) + self.timestep_encoder(timestep).to(dtype=param_dtype)

        for idx, block in enumerate(self.blocks):
            context = taps[self.tap_indices[idx]] if block.uses_cross_attention else None
            x = block(x, context, time_emb)

        x = self.output_norm(x)
        shift, scale = self.output_time_affine(F.silu(time_emb)).chunk(2, dim=-1)
        x = x * (1.0 + scale[:, None]) + shift[:, None]
        return self.action_out(x).float()


def euler_sample(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    noise: torch.Tensor,
    steps: int = 4,
) -> torch.Tensor:
    """Integrate rectified-flow ODE from noise (t=0) to trajectory (t=1)."""
    sample = noise.clone()
    dt = 1.0 / steps
    for step_idx in range(steps):
        t = torch.full((sample.shape[0],), step_idx * dt, dtype=sample.dtype, device=sample.device)
        sample = sample + dt * velocity_fn(sample, t)
    return sample


DINOV2_VITS14_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"


class _DINOv2PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 384) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _DINOv2Attention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class _DINOv2LayerScale(nn.Module):
    def __init__(self, dim: int = 384) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DINOv2Mlp(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DINOv2Block(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DINOv2Attention(dim=dim, num_heads=num_heads)
        self.ls1 = _DINOv2LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DINOv2Mlp(dim=dim, hidden_dim=dim * 4)
        self.ls2 = _DINOv2LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DINOv2ViTS14(nn.Module):
    """Self-contained pure-PyTorch Meta DINOv2 ViT-S/14 (no torch.hub repo or xFormers required)."""

    def __init__(
        self,
        *,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.patch_embed = _DINOv2PatchEmbed(patch_size=patch_size, embed_dim=embed_dim)
        self.blocks = nn.ModuleList(_DINOv2Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth))
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        n_orig = self.pos_embed.shape[1] - 1
        if npatch == n_orig and w == h:
            return self.pos_embed
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        m = int(math.sqrt(n_orig))
        sx = float(w0 + 0.1) / m
        sy = float(h0 + 0.1) / m
        patch_pos_embed = F.interpolate(
            patch_pos_embed.reshape(1, m, m, dim).permute(0, 3, 1, 2),
            mode="bicubic",
            antialias=False,
            scale_factor=(sx, sy),
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, w, h = x.shape
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(b, -1, -1), x), dim=1)
        x = x + self.interpolate_pos_encoding(x, w, h)
        for blk in self.blocks:
            x = blk(x)
        x_norm = self.norm(x)
        return {
            "x_norm_clstoken": x_norm[:, 0],
            "x_norm_patchtokens": x_norm[:, 1:],
        }


def load_dinov2_vits14(
    *,
    dinov2_repo: str | Path | None = None,
    dinov2_weights: str | Path | None = None,
) -> nn.Module:
    """Load the frozen Meta DINOv2 ViT-S/14 visual backbone (pure PyTorch by default)."""
    if dinov2_repo is not None:
        model = torch.hub.load(
            str(dinov2_repo),
            "dinov2_vits14",
            source="local",
            pretrained=(dinov2_weights is None),
        )
        if dinov2_weights is not None:
            raw = torch.load(str(dinov2_weights), map_location="cpu", weights_only=True)
            model.load_state_dict({k.removeprefix("module."): v for k, v in raw.items()}, strict=True)
        return model.eval().requires_grad_(False)

    model = DINOv2ViTS14()
    if dinov2_weights is not None:
        raw = torch.load(str(dinov2_weights), map_location="cpu", weights_only=True)
    else:
        raw = torch.hub.load_state_dict_from_url(DINOV2_VITS14_URL, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v for k, v in raw.items()}, strict=True)
    return model.eval().requires_grad_(False)


class TrackWAMv1Model(nn.Module):
    """Complete TrackWAM-v1 inference policy supporting RGB-only and RGB+UWB."""

    def __init__(
        self,
        encoder: nn.Module,
        config: TrackWAMv1Config | None = None,
    ) -> None:
        super().__init__()
        self.config = config or TrackWAMv1Config()
        self.encoder = encoder.eval().requires_grad_(False)
        self.adapter = GoalMetaQueryAdapter(
            dim=self.config.visual_dim,
            backbone_dim=self.config.backbone_dim,
            query_count=self.config.query_count,
            fusion_layers=self.config.fusion_layers,
            fusion_heads=self.config.fusion_heads,
            slots=self.config.conditioning_slots,
        )
        self.action_expert = LayerwiseActionExpert(self.config)
        self.target_head = nn.Sequential(
            nn.LayerNorm(self.config.backbone_dim),
            nn.Linear(self.config.backbone_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 3),
        )

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        shape = images.shape[:-3]
        flat = images.reshape(-1, *images.shape[-3:])
        parts: list[torch.Tensor] = []
        if flat.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for chunk in flat.split(4):
                    parts.append(self.encoder.forward_features(chunk)["x_norm_patchtokens"].float())
        else:
            for chunk in flat.split(4):
                parts.append(self.encoder.forward_features(chunk)["x_norm_patchtokens"].float())
        return torch.cat(parts, dim=0).reshape(*shape, 256, self.config.visual_dim)

    @torch.no_grad()
    def predict(
        self,
        *,
        rgb: torch.Tensor,
        template: torch.Tensor,
        template_valid: torch.Tensor,
        polar: torch.Tensor,
        uwb_valid: torch.Tensor,
        uwb_age_s: torch.Tensor,
        times: torch.Tensor,
        noise: torch.Tensor,
        steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one forward inference step.

        Returns:
            pose: [B, 7, 4] predicted planar SE(2) waypoints [x, y, sin(yaw), cos(yaw)].
            target_geometry: [B, 3] predicted target polar state [log(r), cos(theta), sin(theta)].
        """
        visual = self.encode(rgb)
        tmpl_feat = self.encode(template)
        return self.predict_from_features(
            visual=visual,
            tmpl_feat=tmpl_feat,
            template_valid=template_valid,
            polar=polar,
            uwb_valid=uwb_valid,
            uwb_age_s=uwb_age_s,
            times=times,
            noise=noise,
            steps=steps,
        )

    @torch.no_grad()
    def predict_from_features(
        self,
        *,
        visual: torch.Tensor,
        tmpl_feat: torch.Tensor,
        template_valid: torch.Tensor,
        polar: torch.Tensor,
        uwb_valid: torch.Tensor,
        uwb_age_s: torch.Tensor,
        times: torch.Tensor,
        noise: torch.Tensor,
        steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one forward inference step from pre-encoded DINOv2 patch tokens."""
        taps, _ = self.adapter(
            visual=visual,
            template=tmpl_feat,
            template_valid=template_valid,
            polar=polar,
            uwb_valid=uwb_valid,
            age_s=uwb_age_s,
            times=times,
        )
        pose = euler_sample(
            lambda x, t: self.action_expert(taps, x, t),
            noise=noise,
            steps=steps or self.config.sampling_steps,
        )
        target_geometry = self.target_head(taps[-1].float().mean(dim=1))
        return pose, target_geometry


def _normalize_state_dict(raw_state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Accept either slim TrackWAM-v1 state dicts or legacy nested policy.* keys."""
    prefixes = ("adapter.", "action_expert.", "target_head.")
    out: dict[str, torch.Tensor] = {}
    for key, value in raw_state.items():
        clean = key.removeprefix("policy.")
        if clean.startswith(prefixes):
            out[clean] = value
    return out


def load_trackwam_v1(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cuda",
    dinov2_repo: str | Path | None = None,
    dinov2_weights: str | Path | None = None,
) -> TrackWAMv1Model:
    """Instantiate TrackWAM-v1 and strictly load slim inference weights."""
    encoder = load_dinov2_vits14(dinov2_repo=dinov2_repo, dinov2_weights=dinov2_weights)
    model = TrackWAMv1Model(encoder=encoder)

    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    raw_state = payload["model"] if isinstance(payload, Mapping) and "model" in payload else payload
    state = _normalize_state_dict(raw_state)

    expected = {k for k in model.state_dict() if not k.startswith("encoder.")}
    if set(state) != expected:
        missing = sorted(expected - set(state))[:5]
        extra = sorted(set(state) - expected)[:5]
        raise ValueError(
            f"Checkpoint key mismatch: missing={missing}, unexpected={extra} "
            f"(expected {len(expected)} inference tensors, got {len(state)})"
        )

    incompatible = model.load_state_dict(state, strict=False)
    encoder_keys = {k for k in model.state_dict() if k.startswith("encoder.")}
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != encoder_keys:
        raise ValueError(f"Partial weight load detected: {incompatible}")

    return model.to(device=device).eval().requires_grad_(False)
