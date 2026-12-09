import math
from typing import Any, Dict, Tuple, Optional

import torch
import torch.nn as nn
from einops import rearrange

from ..protocol import BLOCK_PROTOCOL_STANDARD
from ...helpers.gradient import gradient_checkpoint_forward
from ...component.attention import (
    AttentionSegment,
    KeyPaddingMask,
    StructuredAttentionMask,
    build_structured_attention_mask,
    elide_fully_valid_attention_mask,
    require_attention_backend,
    run_attention,
)

from easywam.model.helpers.rope import apply_prepared_rope, prepare_rope, rope_apply
from easywam.model.helpers.static_cache import cache_static_method
from easywam.utils.logging_config import get_logger

logger = get_logger(__name__)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(
                dim // 2
            ),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def create_group_causal_attn_mask(
    num_temporal_groups: int,
    num_query_per_group: int,
    num_key_per_group: int,
    mode: str = "causal",
) -> torch.Tensor:
    assert mode in [
        "causal",
        "group_diagonal",
    ], f"Mode {mode} must be 'causal' or 'group_diagonal'"

    total_num_query_tokens = num_temporal_groups * num_query_per_group
    total_num_key_tokens = num_temporal_groups * num_key_per_group

    query_time_indices = torch.arange(num_temporal_groups).repeat_interleave(
        num_query_per_group
    )
    key_time_indices = torch.arange(num_temporal_groups).repeat_interleave(
        num_key_per_group
    )

    query_time_indices = query_time_indices.unsqueeze(1)
    key_time_indices = key_time_indices.unsqueeze(0)

    if mode == "causal":
        attn_mask = query_time_indices >= key_time_indices
    else:
        attn_mask = query_time_indices == key_time_indices

    assert attn_mask.shape == (
        total_num_query_tokens,
        total_num_key_tokens,
    ), "Attention mask shape mismatch"
    return attn_mask


class WanAttentionModule(nn.Module):
    def __init__(self, num_heads, attention_backend: str = "sdpa"):
        super().__init__()
        self.num_heads = num_heads
        self.attention_backend = require_attention_backend(attention_backend)

    def forward(self, q, k, v, ctx_mask=None):
        return run_attention(
            q=q,
            k=k,
            v=v,
            num_heads=self.num_heads,
            attention_mask=ctx_mask,
            backend=self.attention_backend,
        )


class WanSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        attn_head_dim: int,
        num_heads: int,
        eps: float = 1e-6,
        attention_backend: str = "sdpa",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.attn_hidden_dim = self.num_heads * self.attn_head_dim

        self.q = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.k = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.v = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.o = nn.Linear(self.attn_hidden_dim, hidden_dim)
        self.norm_q = nn.RMSNorm(self.attn_hidden_dim, eps=eps)
        self.norm_k = nn.RMSNorm(self.attn_hidden_dim, eps=eps)
        self.attention_backend = require_attention_backend(attention_backend)

    def forward(
        self,
        x,
        freqs,
        self_attn_mask: Optional[torch.Tensor | StructuredAttentionMask] = None,
    ):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        rope = prepare_rope(freqs, q.device, q.dtype)
        q = apply_prepared_rope(q, rope, self.num_heads)
        k = apply_prepared_rope(k, rope, self.num_heads)
        x = run_attention(
            q=q,
            k=k,
            v=v,
            num_heads=self.num_heads,
            attention_mask=self_attn_mask,
            backend=self.attention_backend,
        )
        return self.o(x)


class WanCrossAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        attn_head_dim: int,
        num_heads: int,
        eps: float = 1e-6,
        attention_backend: str = "sdpa",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.attn_hidden_dim = self.num_heads * self.attn_head_dim

        self.q = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.k = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.v = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.o = nn.Linear(self.attn_hidden_dim, hidden_dim)
        self.norm_q = nn.RMSNorm(self.attn_hidden_dim, eps=eps)
        self.norm_k = nn.RMSNorm(self.attn_hidden_dim, eps=eps)
        self.attention_backend = require_attention_backend(attention_backend)

    def project_kv(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.norm_k(self.k(ctx)), self.v(ctx)

    def forward_with_projected_kv(
        self,
        x: torch.Tensor,
        projected_kv: tuple[torch.Tensor, torch.Tensor],
        ctx_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.norm_q(self.q(x))
        k, v = projected_kv
        x = run_attention(
            q=q,
            k=k,
            v=v,
            num_heads=self.num_heads,
            attention_mask=ctx_mask,
            backend=self.attention_backend,
        )
        return self.o(x)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        ctx_mask: Optional[torch.Tensor] = None,
        projected_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        if projected_kv is None:
            projected_kv = self.project_kv(ctx)
        return self.forward_with_projected_kv(x, projected_kv, ctx_mask)


class WanGateModule(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual


class WanDiTBlock(nn.Module):
    uses_mixed_attention_api = False

    def __init__(
        self,
        hidden_dim: int,
        attn_head_dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        attention_backend: str = "sdpa",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attn_head_dim = attn_head_dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = WanSelfAttention(
            hidden_dim,
            attn_head_dim,
            num_heads,
            eps,
            attention_backend=attention_backend,
        )
        self.cross_attn = WanCrossAttention(
            hidden_dim,
            attn_head_dim,
            num_heads,
            eps,
            attention_backend=attention_backend,
        )
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(hidden_dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, hidden_dim) / hidden_dim**0.5)
        self.gate = WanGateModule()

    def forward(
        self,
        x,
        context,
        t_mod,
        freqs,
        context_mask=None,
        self_attn_mask: Optional[torch.Tensor | StructuredAttentionMask] = None,
        context_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).unbind(dim=2)
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = self.gate(
            x, gate_msa, self.self_attn(input_x, freqs, self_attn_mask=self_attn_mask)
        )
        x = x + self.cross_attn(
            self.norm3(x), context, ctx_mask=context_mask, projected_kv=context_kv
        )
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


class WanMLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class WanHead(nn.Module):
    def __init__(
        self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float
    ):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def condition_tokens(self, x: torch.Tensor, t_mod: torch.Tensor) -> torch.Tensor:
        shift, scale = (
            self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device)
            + t_mod.unsqueeze(2)
        ).unbind(dim=2)
        return self.norm(x) * (1 + scale) + shift

    def forward(self, x, t_mod):
        return self.head(self.condition_tokens(x, t_mod))


class WanVideoDiT(torch.nn.Module):
    scheduler_family = "continuous_flow"

    block_protocol = BLOCK_PROTOCOL_STANDARD
    backbone_name = "wan22"

    def __init__(
        self,
        hidden_dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        has_ref_conv: bool = False,
        add_control_adapter: bool = False,
        in_dim_control_adapter: int = 24,
        seperated_timestep: bool = False,
        require_vae_embedding: bool = False,
        require_clip_embedding: bool = False,
        fuse_vae_embedding_in_latents: bool = True,
        video_attention_mask_mode: str = "bidirectional",
        use_gradient_checkpointing: bool = False,
        attention_backend: str = "sdpa",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.context_dim = hidden_dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents
        self.video_attention_mask_mode = str(video_attention_mask_mode)
        self.attention_backend = require_attention_backend(attention_backend)

        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(
                f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}"
            )

        assert has_image_input == False
        assert require_clip_embedding == False
        assert (
            require_vae_embedding == False and fuse_vae_embedding_in_latents == True
        ), "Only support fusing vae embedding in latents"

        self.patch_embedding = nn.Conv3d(
            in_dim, hidden_dim, kernel_size=patch_size, stride=patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6)
        )
        self.blocks = nn.ModuleList(
            [
                WanDiTBlock(
                    hidden_dim,
                    attn_head_dim,
                    num_heads,
                    ffn_dim,
                    eps,
                    attention_backend=self.attention_backend,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = WanHead(hidden_dim, out_dim, patch_size, eps)
        self.freqs = precompute_freqs_cis_3d(attn_head_dim)
        self.freqs_aux = precompute_freqs_cis(attn_head_dim, end=4096)
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, hidden_dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        self.control_adapter = None

        self.use_gradient_checkpointing = use_gradient_checkpointing
        if self.use_gradient_checkpointing:
            logger.info(
                "Using gradient checkpointing for DiT blocks. This will save memory but use more computation."
            )

    def project_context(self, context: torch.Tensor) -> torch.Tensor:
        return self.text_embedding(context)

    def build_cross_attention_kv_cache(
        self, projected_context: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        return tuple(
            block.cross_attn.project_kv(projected_context) for block in self.blocks
        )

    def patchify(
        self,
        x: torch.Tensor,
        control_camera_latents_input: Optional[torch.Tensor] = None,
    ):
        x = self.patch_embedding(x)
        if (
            self.control_adapter is not None
            and control_camera_latents_input is not None
        ):
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0],
            h=grid_size[1],
            w=grid_size[2],
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

    def _validate_forward_inputs(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if x.ndim != 5:
            raise ValueError(
                f"`latents` must be 5D [B, C, T, H, W], got shape {tuple(x.shape)}"
            )
        num_latent_frames = x.shape[2]
        if context.ndim != 3:
            raise ValueError(
                f"`context` must be 3D [B, L, D], got shape {tuple(context.shape)}"
            )
        if timestep.ndim != 1:
            raise ValueError(
                f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}"
            )
        if context_mask is not None:
            if context_mask.ndim != 2:
                raise ValueError(
                    f"`context_mask` must be 2D [B, L], got shape {tuple(context_mask.shape)}"
                )
            if (
                context_mask.shape[0] != context.shape[0]
                or context_mask.shape[1] != context.shape[1]
            ):
                raise ValueError(
                    f"`context_mask` shape must match `context` shape [B, L], got {tuple(context_mask.shape)} vs {tuple(context.shape)}"
                )

        batch_size = x.shape[0]
        if batch_size != context.shape[0]:
            if not self.training and batch_size == 1:
                x = x.expand(context.shape[0], -1, -1, -1, -1)
                batch_size = context.shape[0]
            else:
                raise ValueError(
                    f"Batch mismatch between latents and context: {batch_size} vs {context.shape[0]}."
                )

        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            assert (
                not self.training
            ), "During training, timestep length must match batch_size."
            timestep = timestep.expand(batch_size)
        return x, timestep, context_mask

    @cache_static_method("video_attention_mask_mode")
    def build_video_to_video_mask(
        self,
        video_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        if video_seq_len <= 0:
            raise ValueError(f"`video_seq_len` must be positive, got {video_seq_len}")
        if video_tokens_per_frame <= 0:
            raise ValueError(
                f"`video_tokens_per_frame` must be positive, got {video_tokens_per_frame}"
            )

        if self.video_attention_mask_mode == "bidirectional":
            return torch.ones(
                (video_seq_len, video_seq_len), dtype=torch.bool, device=device
            )

        if self.video_attention_mask_mode == "per_frame_causal":
            if video_seq_len % video_tokens_per_frame != 0:
                raise ValueError(
                    "`video_seq_len` must be divisible by `video_tokens_per_frame` in `per_frame_causal` mode, "
                    f"got {video_seq_len} and {video_tokens_per_frame}"
                )
            num_video_frames = video_seq_len // video_tokens_per_frame
            frame_causal = torch.tril(
                torch.ones(
                    (num_video_frames, num_video_frames),
                    dtype=torch.bool,
                    device=device,
                )
            )
            return frame_causal.repeat_interleave(
                video_tokens_per_frame, dim=0
            ).repeat_interleave(video_tokens_per_frame, dim=1)

        if self.video_attention_mask_mode == "first_frame_causal":
            video_mask = torch.ones(
                (video_seq_len, video_seq_len), dtype=torch.bool, device=device
            )
            first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
            video_mask[:first_frame_tokens, first_frame_tokens:] = False
            return video_mask

        raise ValueError(
            f"Unsupported video attention mask mode: {self.video_attention_mask_mode}"
        )

    @cache_static_method("video_attention_mask_mode")
    def build_structured_video_attention_mask(
        self,
        video_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> StructuredAttentionMask:
        if video_seq_len <= 0 or video_tokens_per_frame <= 0:
            raise ValueError("Video sequence and frame token lengths must be positive.")
        mode = self.video_attention_mask_mode
        segments = []
        if mode == "bidirectional":
            segments.append(AttentionSegment(0, video_seq_len, ((0, video_seq_len),)))
        elif mode == "first_frame_causal":
            first_frame_end = min(video_tokens_per_frame, video_seq_len)
            segments.append(
                AttentionSegment(0, first_frame_end, ((0, first_frame_end),))
            )
            if first_frame_end < video_seq_len:
                segments.append(
                    AttentionSegment(
                        first_frame_end, video_seq_len, ((0, video_seq_len),)
                    )
                )
        elif mode == "per_frame_causal":
            if video_seq_len % video_tokens_per_frame != 0:
                raise ValueError(
                    "`video_seq_len` must be divisible by `video_tokens_per_frame` in per_frame_causal mode."
                )
            for frame_start in range(0, video_seq_len, video_tokens_per_frame):
                frame_end = frame_start + video_tokens_per_frame
                segments.append(
                    AttentionSegment(frame_start, frame_end, ((0, frame_end),))
                )
        else:
            raise ValueError(f"Unsupported video attention mask mode: {mode}")
        return build_structured_attention_mask(
            query_len=video_seq_len,
            key_len=video_seq_len,
            segments=segments,
            device=device,
        )

    @cache_static_method("freqs")
    def _video_freqs(self, f, h, w, device):
        return (
            torch.cat(
                [
                    self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(f * h * w, 1, -1)
            .to(device)
        )

    @cache_static_method("freqs")
    def _prepare_video_rope(self, f, h, w, device, dtype):
        freqs = self._video_freqs(f, h, w, device)
        return freqs, prepare_rope(freqs, device, dtype)

    def pre_dit(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        fuse_vae_embedding_in_latents: bool = False,
        control_camera_latents_input: Optional[torch.Tensor] = None,
        context_is_projected: bool = False,
        cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        freqs_override: Optional[torch.Tensor] = None,
        prepare_rotary_factors: bool = True,
    ) -> Dict[str, Any]:
        x, timestep, context_mask = self._validate_forward_inputs(
            x=x,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        context_mask = elide_fully_valid_attention_mask(context_mask)
        if isinstance(context_mask, torch.Tensor):
            context_mask = KeyPaddingMask.from_tensor(context_mask)

        batch_size = x.shape[0]
        patch_h = int(self.patch_size[1])
        patch_w = int(self.patch_size[2])
        if x.shape[3] % patch_h != 0 or x.shape[4] % patch_w != 0:
            raise ValueError(
                "Latent spatial shape must be divisible by DiT patch size, "
                f"got HxW=({x.shape[3]}, {x.shape[4]}), patch=({patch_h}, {patch_w})"
            )
        tokens_per_frame = (x.shape[3] // patch_h) * (x.shape[4] // patch_w)

        if self.seperated_timestep and fuse_vae_embedding_in_latents:
            token_timesteps = torch.ones(
                (batch_size, x.shape[2], tokens_per_frame),
                dtype=timestep.dtype,
                device=timestep.device,
            ) * timestep.view(batch_size, 1, 1)
            token_timesteps[:, 0, :] = 0
            token_timesteps = token_timesteps.reshape(batch_size, -1)
            token_t_emb = sinusoidal_embedding_1d(
                self.freq_dim, token_timesteps.reshape(-1)
            )
            t = self.time_embedding(token_t_emb).reshape(
                batch_size, -1, self.hidden_dim
            )
            t_mod = self.time_projection(t).unflatten(2, (6, self.hidden_dim))
        else:
            raise NotImplementedError(
                "Only support seperated_timestep with fuse_vae_embedding_in_latents for now."
            )
        x = self.patchify(x, control_camera_latents_input=control_camera_latents_input)
        f, h, w = x.shape[2:]

        context = context if context_is_projected else self.project_context(context)
        x_tokens = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

        freqs = freqs_override
        if freqs is None:
            if prepare_rotary_factors:
                freqs, rope = self._prepare_video_rope(
                    f, h, w, x_tokens.device, x_tokens.dtype
                )
            else:
                freqs = self._video_freqs(f, h, w, x_tokens.device)
        elif prepare_rotary_factors:
            rope = prepare_rope(freqs, x_tokens.device, x_tokens.dtype)

        pre_state = {
            "tokens": x_tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context,
            "context_mask": context_mask,
            "cross_kv_cache": cross_kv_cache,
            "meta": {
                "grid_size": (f, h, w),
                "tokens_per_frame": tokens_per_frame,
                "batch_size": batch_size,
            },
        }
        if prepare_rotary_factors:
            pre_state["rope"] = rope
        return pre_state

    def post_dit(
        self, x_tokens: torch.Tensor, pre_state: Dict[str, Any]
    ) -> torch.Tensor:
        f, h, w = pre_state["meta"]["grid_size"]
        x = self.head(x_tokens, pre_state["t"])
        x = self.unpatchify(x, (f, h, w))
        return x

    def _combine_unified_rope(self, video_freqs, action_len, state_len, device, dtype):
        parts = [
            video_freqs,
            self.freqs_aux[:action_len].view(action_len, 1, -1).to(device),
        ]
        if state_len:
            parts.append(self.freqs_aux[:state_len].view(state_len, 1, -1).to(device))
        freqs = torch.cat(parts, dim=0)
        return freqs, prepare_rope(freqs, device, dtype)

    @cache_static_method("freqs", "freqs_aux")
    def _prepare_unified_rope(self, f, h, w, action_len, state_len, device, dtype):
        freqs = self._video_freqs(f, h, w, device)
        return self._combine_unified_rope(freqs, action_len, state_len, device, dtype)

    def pre_unified_dit(
        self,
        x: torch.Tensor,
        timestep_video: torch.Tensor,
        action_tokens: torch.Tensor,
        timestep_action: torch.Tensor,
        state_tokens: torch.Tensor,
        timestep_state: torch.Tensor,
        state_position: str,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        context_is_projected: bool = False,
        cross_kv_cache: Optional[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = None,
        freqs_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        video = self.pre_dit(
            x=x,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=True,
            context_is_projected=context_is_projected,
            cross_kv_cache=cross_kv_cache,
            freqs_override=freqs_override,
            prepare_rotary_factors=False,
        )
        video_len = video["tokens"].shape[1]
        action_len = action_tokens.shape[1]
        state_len = state_tokens.shape[1]
        max_aux_len = max(
            action_len,
            state_len if state_position == "sequence" else 0,
        )
        if max_aux_len > self.freqs_aux.shape[0]:
            raise ValueError(
                "Unified auxiliary token length exceeds Wan RoPE cache: "
                f"action={action_len}, state={state_len}, cache={self.freqs_aux.shape[0]}."
            )

        def _aux_time(
            timestep: torch.Tensor, length: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            embedding = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, timestep)
            )
            modulation = self.time_projection(embedding).unflatten(
                1, (6, self.hidden_dim)
            )
            return (
                embedding[:, None, :].expand(-1, length, -1),
                modulation[:, None, :, :].expand(-1, length, -1, -1),
            )

        action_t, action_t_mod = _aux_time(timestep_action, action_len)
        token_parts = [video["tokens"], action_tokens]
        time_parts = [video["t"], action_t]
        modulation_parts = [video["t_mod"], action_t_mod]

        if state_position == "sequence":
            state_t, state_t_mod = _aux_time(timestep_state, state_len)
            token_parts.append(state_tokens)
            time_parts.append(state_t)
            modulation_parts.append(state_t_mod)

        tokens = torch.cat(token_parts, dim=1)
        video["tokens"] = tokens
        video["t"] = torch.cat(time_parts, dim=1)
        video["t_mod"] = torch.cat(modulation_parts, dim=1)
        rope_state_len = state_len if state_position == "sequence" else 0
        if freqs_override is None:
            video["freqs"], video["rope"] = self._prepare_unified_rope(
                *video["meta"]["grid_size"],
                action_len,
                rope_state_len,
                tokens.device,
                tokens.dtype,
            )
        else:
            video["freqs"], video["rope"] = self._combine_unified_rope(
                video["freqs"], action_len, rope_state_len, tokens.device, tokens.dtype
            )

        if state_position == "context":
            video["context"] = torch.cat([video["context"], state_tokens], dim=1)
            if video["context_mask"] is not None:
                state_mask = torch.ones(
                    state_tokens.shape[:2], dtype=torch.bool, device=state_tokens.device
                )
                video["context_mask"] = KeyPaddingMask.from_tensor(
                    torch.cat([video["context_mask"].valid, state_mask], dim=1)
                )
            if video["cross_kv_cache"] is not None:
                if len(video["cross_kv_cache"]) != len(self.blocks):
                    raise ValueError(
                        "Cross-attention KV cache does not cover every transformer layer."
                    )
                state_kv_cache = tuple(
                    block.cross_attn.project_kv(state_tokens) for block in self.blocks
                )
                video["cross_kv_cache"] = tuple(
                    (
                        torch.cat([text_k, state_k], dim=1),
                        torch.cat([text_v, state_v], dim=1),
                    )
                    for (text_k, text_v), (state_k, state_v) in zip(
                        video["cross_kv_cache"], state_kv_cache
                    )
                )

        video["meta"].update(
            {
                "video_len": video_len,
                "action_len": action_len,
                "state_len": state_len if state_position == "sequence" else 0,
            }
        )
        return video

    def post_unified_dit(
        self, tokens: torch.Tensor, pre_state: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        video_len = int(pre_state["meta"]["video_len"])
        action_len = int(pre_state["meta"]["action_len"])
        action_slice = slice(video_len, video_len + action_len)
        video_pre_state = dict(pre_state)
        video_pre_state["t"] = pre_state["t"][:, :video_len]
        return {
            "video": self.post_dit(tokens[:, :video_len], video_pre_state),
            "action_tokens": self.head.condition_tokens(
                tokens[:, action_slice], pre_state["t"][:, action_slice]
            ),
        }

    def forward_block(
        self,
        layer_index: int,
        tokens: torch.Tensor,
        pre_state: Dict[str, Any],
        self_attn_mask: Optional[torch.Tensor | StructuredAttentionMask] = None,
    ) -> torch.Tensor:
        return self.blocks[layer_index](
            tokens,
            pre_state["context"],
            pre_state["t_mod"],
            pre_state.get("rope", pre_state["freqs"]),
            context_mask=pre_state["context_mask"],
            self_attn_mask=self_attn_mask,
            context_kv=(
                None
                if pre_state.get("cross_kv_cache") is None
                else pre_state["cross_kv_cache"][layer_index]
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        fuse_vae_embedding_in_latents: bool = False,
    ):
        pre_state = self.pre_dit(
            x=x,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        x_tokens = pre_state["tokens"]
        context_emb = pre_state["context"]
        t_mod = pre_state["t_mod"]
        freqs = pre_state.get("rope", pre_state["freqs"])
        context_attn_mask = pre_state["context_mask"]
        self_attn_mask = (
            self.build_structured_video_attention_mask(
                video_seq_len=x_tokens.shape[1],
                video_tokens_per_frame=int(pre_state["meta"]["tokens_per_frame"]),
                device=x_tokens.device,
            )
            if self.video_attention_mask_mode != "bidirectional"
            else None
        )

        for block in self.blocks:
            if self.use_gradient_checkpointing:
                x_tokens = gradient_checkpoint_forward(
                    block,
                    self.use_gradient_checkpointing,
                    x_tokens,
                    context_emb,
                    t_mod,
                    freqs,
                    context_mask=context_attn_mask,
                    self_attn_mask=self_attn_mask,
                )
            else:
                x_tokens = block(
                    x_tokens,
                    context_emb,
                    t_mod,
                    freqs,
                    context_mask=context_attn_mask,
                    self_attn_mask=self_attn_mask,
                )

        return self.post_dit(x_tokens, pre_state)

    @staticmethod
    def merge_prepared_conditioning(first, second):
        return {
            "freqs": torch.cat([first["freqs"], second["freqs"]], dim=0),
            "t_mod": torch.cat([first["t_mod"], second["t_mod"]], dim=1),
        }


def wan_video_dit_from_diffusers(state_dict):
    rename_dict = {
        "blocks.0.attn1.norm_k.weight": "blocks.0.self_attn.norm_k.weight",
        "blocks.0.attn1.norm_q.weight": "blocks.0.self_attn.norm_q.weight",
        "blocks.0.attn1.to_k.bias": "blocks.0.self_attn.k.bias",
        "blocks.0.attn1.to_k.weight": "blocks.0.self_attn.k.weight",
        "blocks.0.attn1.to_out.0.bias": "blocks.0.self_attn.o.bias",
        "blocks.0.attn1.to_out.0.weight": "blocks.0.self_attn.o.weight",
        "blocks.0.attn1.to_q.bias": "blocks.0.self_attn.q.bias",
        "blocks.0.attn1.to_q.weight": "blocks.0.self_attn.q.weight",
        "blocks.0.attn1.to_v.bias": "blocks.0.self_attn.v.bias",
        "blocks.0.attn1.to_v.weight": "blocks.0.self_attn.v.weight",
        "blocks.0.attn2.norm_k.weight": "blocks.0.cross_attn.norm_k.weight",
        "blocks.0.attn2.norm_q.weight": "blocks.0.cross_attn.norm_q.weight",
        "blocks.0.attn2.to_k.bias": "blocks.0.cross_attn.k.bias",
        "blocks.0.attn2.to_k.weight": "blocks.0.cross_attn.k.weight",
        "blocks.0.attn2.to_out.0.bias": "blocks.0.cross_attn.o.bias",
        "blocks.0.attn2.to_out.0.weight": "blocks.0.cross_attn.o.weight",
        "blocks.0.attn2.to_q.bias": "blocks.0.cross_attn.q.bias",
        "blocks.0.attn2.to_q.weight": "blocks.0.cross_attn.q.weight",
        "blocks.0.attn2.to_v.bias": "blocks.0.cross_attn.v.bias",
        "blocks.0.attn2.to_v.weight": "blocks.0.cross_attn.v.weight",
        "blocks.0.attn2.add_k_proj.bias": "blocks.0.cross_attn.k_img.bias",
        "blocks.0.attn2.add_k_proj.weight": "blocks.0.cross_attn.k_img.weight",
        "blocks.0.attn2.add_v_proj.bias": "blocks.0.cross_attn.v_img.bias",
        "blocks.0.attn2.add_v_proj.weight": "blocks.0.cross_attn.v_img.weight",
        "blocks.0.attn2.norm_added_k.weight": "blocks.0.cross_attn.norm_k_img.weight",
        "blocks.0.ffn.net.0.proj.bias": "blocks.0.ffn.0.bias",
        "blocks.0.ffn.net.0.proj.weight": "blocks.0.ffn.0.weight",
        "blocks.0.ffn.net.2.bias": "blocks.0.ffn.2.bias",
        "blocks.0.ffn.net.2.weight": "blocks.0.ffn.2.weight",
        "blocks.0.norm2.bias": "blocks.0.norm3.bias",
        "blocks.0.norm2.weight": "blocks.0.norm3.weight",
        "blocks.0.scale_shift_table": "blocks.0.modulation",
        "condition_embedder.text_embedder.linear_1.bias": "text_embedding.0.bias",
        "condition_embedder.text_embedder.linear_1.weight": "text_embedding.0.weight",
        "condition_embedder.text_embedder.linear_2.bias": "text_embedding.2.bias",
        "condition_embedder.text_embedder.linear_2.weight": "text_embedding.2.weight",
        "condition_embedder.time_embedder.linear_1.bias": "time_embedding.0.bias",
        "condition_embedder.time_embedder.linear_1.weight": "time_embedding.0.weight",
        "condition_embedder.time_embedder.linear_2.bias": "time_embedding.2.bias",
        "condition_embedder.time_embedder.linear_2.weight": "time_embedding.2.weight",
        "condition_embedder.time_proj.bias": "time_projection.1.bias",
        "condition_embedder.time_proj.weight": "time_projection.1.weight",
        "condition_embedder.image_embedder.ff.net.0.proj.bias": "img_emb.proj.1.bias",
        "condition_embedder.image_embedder.ff.net.0.proj.weight": "img_emb.proj.1.weight",
        "condition_embedder.image_embedder.ff.net.2.bias": "img_emb.proj.3.bias",
        "condition_embedder.image_embedder.ff.net.2.weight": "img_emb.proj.3.weight",
        "condition_embedder.image_embedder.norm1.bias": "img_emb.proj.0.bias",
        "condition_embedder.image_embedder.norm1.weight": "img_emb.proj.0.weight",
        "condition_embedder.image_embedder.norm2.bias": "img_emb.proj.4.bias",
        "condition_embedder.image_embedder.norm2.weight": "img_emb.proj.4.weight",
        "patch_embedding.bias": "patch_embedding.bias",
        "patch_embedding.weight": "patch_embedding.weight",
        "scale_shift_table": "head.modulation",
        "proj_out.bias": "head.head.bias",
        "proj_out.weight": "head.head.weight",
    }
    converted = {}
    for name, value in state_dict.items():
        if name in rename_dict:
            converted[rename_dict[name]] = value
        else:
            probe_name = ".".join(name.split(".")[:1] + ["0"] + name.split(".")[2:])
            if probe_name in rename_dict:
                mapped = rename_dict[probe_name]
                mapped = ".".join(
                    mapped.split(".")[:1] + [name.split(".")[1]] + mapped.split(".")[2:]
                )
                converted[mapped] = value
    return converted


def wan_video_dit_state_dict_converter(state_dict):
    converted = {}
    for name, value in state_dict.items():
        if name.startswith("vace"):
            continue
        if name.split(".")[0] in [
            "pose_patch_embedding",
            "face_adapter",
            "face_encoder",
            "motion_encoder",
        ]:
            continue
        key = name[6:] if name.startswith("model.") else name
        converted[key] = value
    return converted
