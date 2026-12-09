
from typing import Optional

import torch
import torchvision.transforms.functional as transforms_F


class ResizeSmallestSideAspectPreserving:
    def __init__(self, args: Optional[dict] = None) -> None:
        self.args = args

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        assert self.args is not None, "Please specify args in augmentations"

        img_w, img_h = self.args["img_w"], self.args["img_h"]
        orig_h, orig_w = video.size()[-2:]
        scaling_ratio = max(img_w / orig_w, img_h / orig_h)
        target_size = (int(scaling_ratio * orig_h + 0.5), int(scaling_ratio * orig_w + 0.5))

        assert target_size[0] >= img_h and target_size[1] >= img_w, (
            f"Resize error. orig {(orig_w, orig_h)} desire {(img_w, img_h)} compute {target_size}"
        )

        return transforms_F.resize(
            video,
            size=target_size,
            interpolation=self.args.get("interpolation", transforms_F.InterpolationMode.BICUBIC),
            antialias=True,
        )


class CenterCrop:
    def __init__(self, args: Optional[dict] = None) -> None:
        self.args = args

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        assert self.args is not None and "img_w" in self.args and "img_h" in self.args, (
            "Please specify size in args"
        )
        return transforms_F.center_crop(video, [self.args["img_h"], self.args["img_w"]])


class Normalize:
    def __init__(self, args: Optional[dict] = None) -> None:
        self.args = args

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        assert self.args is not None, "Please specify args"
        data = video.to(dtype=torch.get_default_dtype())
        return transforms_F.normalize(tensor=data, mean=self.args["mean"], std=self.args["std"])
