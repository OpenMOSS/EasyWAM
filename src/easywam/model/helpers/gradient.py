import torch


def gradient_checkpoint_forward(
    model,
    use_gradient_checkpointing,
    *args,
    **kwargs,
):
    if use_gradient_checkpointing and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(
            model,
            *args,
            **kwargs,
            use_reentrant=False,
        )
    return model(*args, **kwargs)
