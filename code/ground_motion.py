"""Estimate short camera motion by matching textured ground in two RGB frames."""
import torch
from torch import nn
from torch.nn import functional as F


def travel_to_pose(travel, yaw):
    """Current camera (forward, left) in the earlier frame after a constant-curvature turn."""
    # At the simulator's bicycle center, sin(slip) = (wheelbase / 2) * d(yaw)/ds.
    # The translation is the chord of the center's arc, directed at half-yaw plus slip.
    half = 0.5 * yaw
    scale = torch.where(half.abs() > 1e-5, half, torch.ones_like(half))
    chord = travel * torch.where(half.abs() > 1e-5, half.sin() / scale, torch.ones_like(half))
    slip = torch.asin((0.228 * yaw / travel.clamp_min(1e-5)).clamp(-0.18, 0.18))
    return chord * (half + slip).cos(), chord * (half + slip).sin()


class GroundMotion(nn.Module):
    """Return travel in meters, yaw in radians (left positive), and matching confidence, each [B,1]."""

    def __init__(self):
        super().__init__()
        # Fixed camera: focal length 112 px, camera height 0.55 m, level optical axis.
        forward, column = torch.meshgrid(
            torch.tensor([1.20, 1.40, 1.65, 1.95, 2.30, 2.75, 3.40]),
            torch.linspace(-0.68, 0.68, 15), indexing="ij")
        x = forward.flatten()
        y = -column.flatten() * x
        vertical_scale = 0.55 * 224 / 126
        current_grid = torch.stack((-y / x, vertical_scale / x), dim=-1)
        # Include four nearby pixels for a local texture estimate in horizontal and vertical directions.
        deltas = torch.tensor([[0., 0.], [-4 / 224, 0.], [4 / 224, 0.],
                               [0., -4 / 126], [0., 4 / 126]])
        self.register_buffer("current_grid", (current_grid[None] + deltas[:, None])[None])

        distance, angle = torch.meshgrid(torch.arange(13) * 0.10, torch.arange(-14, 15) * 0.04,
                                         indexing="ij")
        # Over three control intervals: max speed 1.5 m/s, min turning radius about 1.25 m.
        feasible = angle.abs() <= 0.8 * distance + 0.021
        distance, angle = distance[feasible], angle[feasible]
        dx, dy = travel_to_pose(distance, angle)
        c, s = angle.cos()[:, None], angle.sin()[:, None]
        old_x = dx[:, None] + c * x - s * y
        old_y = dy[:, None] + s * x + c * y
        previous_grid = torch.stack((-old_y / old_x, vertical_scale / old_x), dim=-1)
        visible = (old_x > 0) & (previous_grid[..., 0].abs() < 1 - 1 / 224)
        visible = visible & (previous_grid[..., 1].abs() < 1 - 1 / 126)
        self.register_buffer("previous_grid", previous_grid[None])
        self.register_buffer("visible", visible.float()[None])
        self.register_buffer("distance", distance)
        self.register_buffer("angle", angle)

    def forward(self, images):
        # The simulator supplies RGB frames at 4 Hz, oldest first. Light smoothing
        # limits subpixel aliasing when the two views have different apparent scale.
        current = images[:, -1].permute(0, 3, 1, 2).float() / 255.
        previous = images[:, -4].permute(0, 3, 1, 2).float() / 255.
        current = F.avg_pool2d(current, 3, stride=1, padding=1)
        previous = F.avg_pool2d(previous, 3, stride=1, padding=1)
        recent = F.grid_sample(current, self.current_grid.expand(current.shape[0], -1, -1, -1),
                               align_corners=False)
        earlier = F.grid_sample(previous, self.previous_grid.expand(previous.shape[0], -1, -1, -1),
                                align_corners=False)
        gradient = (recent[:, :, 2] - recent[:, :, 1]).abs() + (recent[:, :, 4] - recent[:, :, 3]).abs()
        texture = (gradient.mean(dim=1, keepdim=True) / 0.10).clamp(0.0, 1.0)
        weights = texture * self.visible
        coverage = weights.sum(dim=-1) / texture.sum(dim=-1).clamp_min(1e-5)
        # Truncate per-point RGB error because edges, obstacles and shadows need
        # not follow the flat-ground projection.
        error = (earlier - recent[:, :, 0:1]).abs().mean(dim=1).clamp(max=0.18)
        score = (error * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1e-5)
        score = score + 0.012 * (1.0 - coverage)
        choice = score.argmin(dim=1, keepdim=True)
        distance, angle = self.distance[choice], self.angle[choice]
        best = score.gather(1, choice)

        # Repetitive patterns have multiple equally plausible matches. Contrast
        # the selected motion with alternatives outside its local neighborhood.
        distinct = ((self.distance - distance).abs() > 0.22) | ((self.angle - angle).abs() > 0.10)
        runner_up = torch.where(distinct, score, torch.ones_like(score)).amin(dim=1, keepdim=True)
        separation = ((runner_up - best) / (0.015 + 0.30 * best)).clamp(0.0, 1.0)
        fit = ((0.10 - best) / 0.065).clamp(0.0, 1.0)
        detail = ((texture.mean(dim=-1) - 0.06) / 0.20).clamp(0.0, 1.0)
        return distance, angle, separation * fit * detail
