"""Load complete EasyWAM policy checkpoints before training or evaluation."""

from collections.abc import Mapping

import torch

from ..component.action_dit import (
    require_policy_action_config,
    validate_checkpoint_state_position,
    validate_policy_action_config,
)
from ..component.lora import (
    LORA_ADAPTER_NAME,
    _find_lora_roots,
    has_lora,
    is_lora_checkpoint,
    iter_lora_layers,
    load_lora_model_checkpoint_state,
    load_standard_state_dict,
)
from . import endpoint


def _check_state(expected, actual, label):
    if not isinstance(actual, Mapping):
        raise ValueError(f"Invalid checkpoint: expected complete {label} weights")
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    mismatched = sorted(key for key in set(expected) & set(actual)
                        if not isinstance(actual[key], torch.Tensor)
                        or actual[key].shape != expected[key].shape)
    if missing or unexpected or mismatched:
        raise ValueError(f"Invalid checkpoint {label}: missing={missing[:5]}, "
                         f"unexpected={unexpected[:5]}, shape_mismatches={mismatched[:5]}")


def _standard_state(module):
    """Match full checkpoints even when the selected model has LoRA wrappers."""
    layers = [name for name, _ in iter_lora_layers(module)]
    expected = {}
    for key, tensor in module.state_dict().items():
        if any(key.startswith(name + ".lora_") for name in layers):
            continue
        for name in layers:
            prefix = name + ".base_layer."
            if key.startswith(prefix):
                key = name + "." + key[len(prefix):]
                break
        expected[key] = tensor
    return expected


def _lora_state(model):
    # Same trainable coverage as Trainer's DiT-only policy: all non-video DiT
    # parameters, active video adapters, and the state encoder. VAE/text/frozen
    # video-base weights come from the pretrained model, not the adapter file.
    video = model.video_dit
    trained = {id(parameter) for parameter in model.dit.parameters()}
    trained.difference_update(id(parameter) for parameter in video.parameters())
    for _, layer in iter_lora_layers(video):
        for name in layer.adapter_layer_names:
            adapters = getattr(layer, name)
            if LORA_ADAPTER_NAME in adapters:
                trained.update(id(parameter) for parameter in adapters[LORA_ADAPTER_NAME].parameters())
    state_encoder = getattr(model, "state_encoder", None)
    if state_encoder is not None:
        trained.update(id(parameter) for parameter in state_encoder.parameters())
    return {key: parameter for key, parameter in model.named_parameters() if id(parameter) in trained}


def validate_policy_checkpoint(model, payload, weights_key):
    if not isinstance(payload, Mapping):
        raise ValueError("Invalid checkpoint: expected an EasyWAM policy mapping.")
    if "backbone_name" not in payload or payload["backbone_name"] != model.backbone_name:
        raise ValueError(
            f"Checkpoint backbone {payload.get('backbone_name')!r} does not match "
            f"model backbone {model.backbone_name!r}."
        )
    lora = is_lora_checkpoint(payload)
    if lora or weights_key == "mot":
        if payload.get("model_variant") != model.model_variant:
            raise ValueError(
                f"Checkpoint model variant {payload.get('model_variant')!r} does not match "
                f"current model variant {model.model_variant!r}."
            )
    if payload.get("format") is not None and not lora:
        raise ValueError(f"Invalid checkpoint format: {payload['format']!r}.")
    validate_checkpoint_state_position(payload, model.state_position)
    validate_policy_action_config(model, payload)
    if endpoint.enabled(model):
        endpoint.validate_structure(model, payload)
    if lora:
        if not has_lora(model.video_dit):
            raise RuntimeError("LoRA checkpoint requires the matching LoRA task config.")
        roots = _find_lora_roots(model)
        saved_roots = payload.get("lora_roots")
        if (
            not isinstance(saved_roots, list)
            or not all(isinstance(name, str) for name in saved_roots)
            or len(saved_roots) != len(roots)
            or set(saved_roots) != set(roots)
        ):
            raise ValueError("Invalid checkpoint: expected matching complete LoRA roots.")
        _check_state(_lora_state(model), payload.get("trainable_state"), "trainable_state")
    else:
        _check_state(_standard_state(model.dit), payload.get(weights_key), weights_key)
        if weights_key == "mot":
            if model.state_encoder is not None:
                _check_state(model.state_encoder.state_dict(), payload.get("state_encoder"), "state_encoder")
            elif "state_encoder" in payload:
                raise ValueError("Invalid checkpoint: the configured policy has no state encoder.")


def check_policy_checkpoint_metadata(path):
    """Check required metadata without materializing checkpoint tensors."""
    payload = torch.load(path, map_location="meta", mmap=True, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Invalid checkpoint: expected an EasyWAM policy mapping.")
    try:
        require_policy_action_config(payload)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def load_policy_checkpoint(model, path, *, weights_key, optimizer=None, merge_lora=False):
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    validate_policy_checkpoint(model, payload, weights_key)
    if optimizer is not None and "optimizer" not in payload:
        raise ValueError("Invalid checkpoint: missing requested optimizer state.")
    if is_lora_checkpoint(payload):
        load_lora_model_checkpoint_state(model, payload, merge_after_load=merge_lora)
    else:
        load_standard_state_dict(model.dit, payload[weights_key], strict=True)
        if weights_key == "mot" and model.state_encoder is not None:
            model.state_encoder.load_state_dict(payload["state_encoder"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
