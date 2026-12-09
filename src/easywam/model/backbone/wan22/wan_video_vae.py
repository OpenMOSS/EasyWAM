import torch
import torch.nn as nn

from .wan_vae_arch import WanVideoVAE38_


class WanVideoVAE38(nn.Module):

    def __init__(self, z_dim=48, dim=160):
        super().__init__()

        mean = [
            -0.2289,
            -0.0052,
            -0.1323,
            -0.2339,
            -0.2799,
            0.0174,
            0.1838,
            0.1557,
            -0.1382,
            0.0542,
            0.2813,
            0.0891,
            0.1570,
            -0.0098,
            0.0375,
            -0.1825,
            -0.2246,
            -0.1207,
            -0.0698,
            0.5109,
            0.2665,
            -0.2108,
            -0.2158,
            0.2502,
            -0.2055,
            -0.0322,
            0.1109,
            0.1567,
            -0.0729,
            0.0899,
            -0.2799,
            -0.1230,
            -0.0313,
            -0.1649,
            0.0117,
            0.0723,
            -0.2839,
            -0.2083,
            -0.0520,
            0.3748,
            0.0152,
            0.1957,
            0.1433,
            -0.2944,
            0.3573,
            -0.0548,
            -0.1681,
            -0.0667,
        ]
        std = [
            0.4765,
            1.0364,
            0.4514,
            1.1677,
            0.5313,
            0.4990,
            0.4818,
            0.5013,
            0.8158,
            1.0344,
            0.5894,
            1.0901,
            0.6885,
            0.6165,
            0.8454,
            0.4978,
            0.5759,
            0.3523,
            0.7135,
            0.6804,
            0.5833,
            1.4146,
            0.8986,
            0.5659,
            0.7069,
            0.5338,
            0.4889,
            0.4917,
            0.4069,
            0.4999,
            0.6866,
            0.4093,
            0.5709,
            0.6065,
            0.6415,
            0.4944,
            0.5726,
            1.2042,
            0.5458,
            1.6887,
            0.3971,
            1.0600,
            0.3943,
            0.5537,
            0.5444,
            0.4089,
            0.7468,
            0.7744,
        ]
        self.mean = torch.tensor(mean)
        self.std = torch.tensor(std)
        self.scale = [self.mean, 1.0 / self.std]

        self.model = WanVideoVAE38_(z_dim=z_dim, dim=dim).eval().requires_grad_(False)
        self.upsampling_factor = 16
        self.temporal_downsample_factor = 4
        self.z_dim = z_dim
        self.micro_batch_size: int | None = 1

    def set_micro_batch_size(self, value: int | None) -> None:
        if value is not None and (isinstance(value, bool) or int(value) <= 0):
            raise ValueError("VAE micro batch size must be a positive integer or None.")
        self.micro_batch_size = None if value is None else int(value)

    def _chunk_size(self, batch_size: int) -> int:
        return (
            batch_size
            if self.micro_batch_size is None
            else min(self.micro_batch_size, batch_size)
        )

    def single_encode(self, video, device):
        video = video.to(device)
        return self.model.encode(video, self.scale)

    def single_decode(self, hidden_state, device):
        hidden_state = hidden_state.to(device)
        return self.model.decode(hidden_state, self.scale).clamp_(-1, 1)

    def encode(self, videos: torch.Tensor, device):
        if not isinstance(videos, torch.Tensor) or videos.ndim != 5:
            raise ValueError("Expected a five-dimensional batch Tensor.")
        chunk_size = self._chunk_size(int(videos.shape[0]))
        outputs = [
            self.single_encode(videos[start : start + chunk_size], device)
            for start in range(0, videos.shape[0], chunk_size)
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    def decode(self, hidden_states: torch.Tensor, device):
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 5:
            raise ValueError("Expected a five-dimensional batch Tensor.")
        chunk_size = self._chunk_size(int(hidden_states.shape[0]))
        outputs = [
            self.single_decode(hidden_states[start : start + chunk_size], device)
            for start in range(0, hidden_states.shape[0], chunk_size)
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def wan_video_vae_state_dict_converter(state_dict):
    converted = {}
    if "model_state" in state_dict:
        state_dict = state_dict["model_state"]
    for name, value in state_dict.items():
        converted[f"model.{name}"] = value
    return converted
