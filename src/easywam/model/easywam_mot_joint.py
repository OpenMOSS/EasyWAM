from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from .component.attention import AttentionSegment, StructuredAttentionMask, build_structured_attention_mask
from .easywam_mot import EasyWAMMoT
from .helpers import endpoint
from .helpers.batching import (
    ActionBatchResult,
    ActionInferenceResult,
    JointBatchResult,
    JointInferenceResult,
)
from .helpers.static_cache import cache_static_method


class EasyWAMMoTJoint(EasyWAMMoT):

    model_variant = "mot_joint"

    @torch.no_grad()
    @cache_static_method("video_expert.video_attention_mask_mode")
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> StructuredAttentionMask:
        total_seq_len = video_seq_len + action_seq_len
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mode = self.video_expert.video_attention_mask_mode
        segments: list[AttentionSegment] = []

        if mode == "bidirectional":
            segments.append(AttentionSegment(0, video_seq_len, ((0, video_seq_len),)))
        elif mode == "first_frame_causal":
            segments.append(AttentionSegment(0, first_frame_tokens, ((0, first_frame_tokens),)))
            if first_frame_tokens < video_seq_len:
                segments.append(
                    AttentionSegment(first_frame_tokens, video_seq_len, ((0, video_seq_len),))
                )
        elif mode == "per_frame_causal":
            if video_seq_len % video_tokens_per_frame != 0:
                raise ValueError(
                    "`video_seq_len` must be divisible by `video_tokens_per_frame` "
                    "in per_frame_causal mode."
                )
            for frame_start in range(0, video_seq_len, video_tokens_per_frame):
                frame_end = frame_start + video_tokens_per_frame
                segments.append(AttentionSegment(frame_start, frame_end, ((0, frame_end),)))
        else:
            raise ValueError(f"Unsupported video attention mask mode: {mode}")

        if action_seq_len > 0:
            segments.append(
                AttentionSegment(
                    video_seq_len,
                    total_seq_len,
                    ((0, video_seq_len), (video_seq_len, total_seq_len)),
                )
            )

        return build_structured_attention_mask(
            query_len=total_seq_len,
            key_len=total_seq_len,
            segments=segments,
            device=device,
        )

    @torch.inference_mode()
    def infer_action_batch(
        self,
        prompt: Optional[Sequence[str]],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int = 5,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[Union[int, Sequence[Optional[int]]]] = None,
        rand_device: str = "cpu",
    ) -> ActionBatchResult:
        if endpoint.enabled(self):
            return endpoint.infer(self, action_only=True, **{k: v for k, v in locals().items() if k != "self"})
        out = self.infer_joint_batch(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            decode_video=False,
        )
        return {"action": out["action"]}

    @torch.inference_mode()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int = 5,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
    ) -> ActionInferenceResult:
        out = self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            decode_video=False,
        )
        return {"action": out["action"]}
