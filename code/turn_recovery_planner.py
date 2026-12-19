"""Steer into a visible paved turn when the goal is well to one side."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class TurnRecoveryPlanner(nn.Module):
    def __init__(self):
        super().__init__()
        curves = torch.tensor([-0.76, -0.64, -0.52, 0.52, 0.64, 0.76])
        lengths = torch.tensor([1.12, 1.35, 1.60, 1.85, 2.10])
        offsets = torch.tensor([-0.31, -0.15, 0.0, 0.15, 0.31])
        # Simulate the center of the bicycle at steady steering. Offset each
        # sample across the robot's width in its orientation at that point.
        slip = torch.atan(0.5 * 0.456 * curves[:, None])
        curvature = curves[:, None] * slip.cos()
        yaw = curvature * lengths
        forward = ((yaw + slip).sin() - slip.sin()) / curvature
        left = (slip.cos() - (yaw + slip).cos()) / curvature
        forward = forward[..., None] - yaw.sin()[..., None] * offsets
        left = left[..., None] + yaw.cos()[..., None] * offsets
        grid = torch.stack((-left / forward, 0.55 * (224 / 126) / forward), dim=-1)
        # Only use samples inside pixel centers so interpolation never reads padding.
        visible = (grid[..., 0].abs() <= 1 - 1 / 224) & (grid[..., 1].abs() <= 1 - 1 / 126)
        self.register_buffer("grid", grid.reshape(1, len(curves), -1, 2))
        self.register_buffer("visible", visible.reshape(1, len(curves), -1))
        self.register_buffer("curves", curves)
        self.register_buffer("times", torch.tensor([0.30, 0.625, 0.875, 1.05, 1.25]))

    def forward(self, surface, base, goal):
        samples = F.grid_sample(surface, self.grid.expand(surface.shape[0], -1, -1, -1),
                                mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
        mean = (samples * self.visible).sum(dim=-1) / self.visible.sum(dim=-1)
        lowest = torch.where(self.visible, samples, torch.ones_like(samples)).amin(dim=-1)
        # Require a paved footprint. Among supported turns, prefer tighter turns
        # unless their visible pavement evidence is materially weaker.
        side = torch.sign(goal[:, 1:2])
        eligible = (side * self.curves > 0) & (mean >= 0.75) & (lowest >= 0.22)
        merit = 0.75 * mean + 0.25 * lowest + 0.35 * self.curves.abs()
        index = torch.where(eligible, merit, torch.full_like(merit, -10)).argmax(dim=1, keepdim=True)
        curve = self.curves[index]

        distance = torch.sqrt(goal.square().sum(dim=1, keepdim=True))
        cos_bearing = goal[:, 0:1] / distance.clamp_min(1e-5)
        # Beyond this sector a goal nearly straight behind has an ambiguous turn side.
        off_axis = (cos_bearing < math.cos(math.radians(48))) & (cos_bearing > math.cos(math.radians(150)))
        target_speed = 0.80
        target_yaw = target_speed * curve
        parent_speed = (base[:, 1, 0:1] / 0.625).clamp(0, 1.5)
        tip = base[:, -1]
        parent_yaw = torch.sign(tip[:, 0:1]) * torch.atan(tip[:, 1:2] / tip[:, 0:1].abs().clamp_min(1e-6))
        parent_yaw = (parent_yaw / 0.625).clamp(-0.65, 0.65)
        # Keep a parent's command if it already turns promptly at a comparable radius.
        turning = (side * parent_yaw >= target_yaw.abs() - 0.04)
        turning = turning & (side * parent_yaw >= (curve.abs() - 0.06) * parent_speed)
        change = eligible.any(dim=1, keepdim=True) & off_axis & (distance > 1.0) & ~turning

        # WP2 forward encodes speed. WP5's chord bearing over the full
        # 1.25-second horizon encodes yaw rate in the shared PD controller.
        forward = (target_speed * self.times).expand_as(base[..., 0])
        left = forward * torch.tan(0.5 * target_yaw * self.times)
        return torch.where(change[..., None], torch.stack((forward, left), dim=-1), base)
