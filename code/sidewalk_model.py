"""Run 10 waypoints guided by sidewalk probabilities from the current RGB frame.

The frozen segmenter is NVIDIA's Cityscapes SegFormer-B0 checkpoint:
https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024
License: https://github.com/NVlabs/SegFormer/blob/master/LICENSE
"""

import torch
from torch.nn import functional as F

from sidewalk_planner import SidewalkPlanner
from vint import Waypoints, load_model


MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
REVISION = "21b3847fae21ddee674abd31129307b6a1235bd9"
SIDEWALK_ID = 1


class SidewalkNavigation(Waypoints):
    def __init__(self, model, segmenter):
        super().__init__(model)
        self.segmenter = segmenter
        self.planner = SidewalkPlanner()
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def sidewalk_probability(self, rgb):
        # Preserve the full 16:9 camera view, including the pavement near the robot.
        pixels = rgb.permute(0, 3, 1, 2).float() / 255.0
        scaled = F.interpolate(pixels, size=(180, 320), mode="bilinear", align_corners=False)
        normalized = (scaled - self.rgb_mean) / self.rgb_std
        logits = self.segmenter(pixel_values=normalized, return_dict=False)[0]
        logits = F.interpolate(logits, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
        return logits.softmax(dim=1)[:, SIDEWALK_ID:SIDEWALK_ID + 1]

    def forward(self, images, goal_image, goal):
        base = super().forward(images, goal_image, goal)
        mask = self.sidewalk_probability(images[:, -1])
        return self.planner(mask, base)


def build_model(checkpoint):
    """Load the Run 10 spatial checkpoint and the pinned public segmentation weights."""
    from transformers import SegformerForSemanticSegmentation

    model = load_model(checkpoint)
    if model.spatial_head is None or model.early_spatial_head is not None:
        raise ValueError("Expected the Run 10 spatial checkpoint (decoder_head_goalxy_spatial/best.pt).")
    segmenter = SegformerForSemanticSegmentation.from_pretrained(
        MODEL_ID, revision=REVISION, use_safetensors=False, weights_only=True,
    )
    if segmenter.config.id2label.get(SIDEWALK_ID) != "sidewalk":
        raise ValueError("The segmentation checkpoint must label class 1 as sidewalk.")
    return SidewalkNavigation(model, segmenter)
