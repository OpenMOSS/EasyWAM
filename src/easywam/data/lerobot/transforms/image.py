import torch
import torch.nn as nn


class ToTensor(nn.Module):
    def forward(self, x: torch.Tensor):
        assert x.dtype == torch.uint8
        return x.to(torch.float32) / 255.0
