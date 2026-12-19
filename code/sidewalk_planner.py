"""Use a sidewalk probability image to check short, forward-driving paths."""
import torch
from torch import nn
from torch.nn import functional as F


class SidewalkPlanner(nn.Module):
    """Map a simulator-aligned sidewalk mask [B, 1, H, W] and parent waypoints [B, 5, 2] to waypoints in meters."""

    def __init__(self):
        super().__init__()
        # Sample the swept width of the 0.61 m robot and a small clearance margin along each path.
        curvature = torch.linspace(-0.72, 0.72, 37)  # inverse meters, positive left
        distance = torch.tensor([1.4, 1.65, 1.9, 2.2, 2.55, 2.9, 3.3])
        offsets = torch.tensor([-0.55, -0.31, 0.0, 0.31, 0.55])
        k = curvature[:, None]
        nonzero = k.abs() > 1e-5
        divisor = torch.where(nonzero, k, torch.ones_like(k))
        # Complete at most a 55-degree turn, then inspect the visible sidewalk along that heading.
        turn_length = torch.minimum(distance, 0.96 / k.abs().clamp_min(1e-5))
        yaw = k * turn_length
        straight = distance - turn_length
        x = torch.where(nonzero, yaw.sin() / divisor, turn_length) + straight * yaw.cos()
        y = torch.where(nonzero, (1 - yaw.cos()) / divisor, torch.zeros_like(yaw)) + straight * yaw.sin()
        x = x[..., None] - yaw.sin()[..., None] * offsets
        y = y[..., None] + yaw.cos()[..., None] * offsets

        # Project flat ground into the level 224 x 126 camera with a 90-degree horizontal FOV at 0.55 m.
        # grid_sample coordinates span [-1, 1]; vehicle left points towards decreasing image columns.
        grid = torch.stack((-y / x, (224.0 / 126.0) * 0.55 / x), dim=-1)
        self.register_buffer("grid", grid.reshape(1, len(curvature), -1, 2))
        self.register_buffer("visible", (grid.abs() <= 1.0).all(dim=-1))
        self.register_buffer("curvature", curvature)
        self.register_buffer("horizon_fraction", torch.arange(1, 6) / 5.0)

    def forward(self, sidewalk_probability, base_waypoints):
        # Favor arcs with sustained sidewalk support across the footprint at several distances.
        grid = self.grid.expand(sidewalk_probability.shape[0], -1, -1, -1)
        samples = F.grid_sample(sidewalk_probability, grid, mode="bilinear",
                                padding_mode="border", align_corners=False)
        samples = samples[:, 0].reshape(-1, self.curvature.numel(), 7, 5)
        # Treat off-screen footprint points as unknown and prefer equally clear, fully observed paths.
        samples = torch.where(self.visible, samples, samples[..., 2:3])
        wheels = torch.minimum(samples[..., 1], samples[..., 3])
        margin = torch.minimum(samples[..., 0], samples[..., 4])
        cross_section = 0.40 * samples[..., 2] + 0.40 * wheels + 0.20 * margin
        support = 0.75 * cross_section.mean(dim=-1) + 0.25 * cross_section.amin(dim=-1)

        # Compare against the arc requested by the parent's official PD controller.
        raw_speed = base_waypoints[:, 1, 0] / 0.625
        speed = raw_speed.clamp(0.0, 1.5)
        tip = base_waypoints[:, -1]
        bearing = torch.atan(tip[:, 1] / tip[:, 0].clamp_min(1e-5))
        parent_curvature = (bearing / 0.625).clamp(-0.65, 0.65) / speed.clamp_min(0.1)
        parent_curvature = parent_curvature.clamp(-0.72, 0.72)
        difference = (self.curvature - parent_curvature[:, None]).abs()
        parent_support = support.gather(1, difference.argmin(dim=1, keepdim=True))
        unknown_fraction = (~self.visible).float().mean(dim=(-1, -2))
        score = support - 0.12 * (difference + unknown_fraction)
        choice = score.argmax(dim=1, keepdim=True)
        best_support = support.gather(1, choice)
        chosen = self.curvature[choice[:, 0]]

        # A weak mask or equivalent support on all arcs keeps the parent's exact route.
        evidence = ((best_support - 0.45) / 0.25).clamp(0.0, 1.0)
        advantage = ((best_support - parent_support - 0.03) / 0.17).clamp(0.0, 1.0)
        blend = evidence * advantage * ((speed > 0.1) & (tip[:, 0] > 0.1))[:, None]

        # WP2 controls speed and the WP5 bearing controls yaw rate. Slow tight turns so they are executable.
        planned_speed = torch.minimum(speed, 0.65 / chosen.abs().clamp_min(1e-5))
        forward = base_waypoints[..., 0] * (planned_speed / raw_speed.clamp_min(0.1))[:, None]
        final_bearing = 0.625 * planned_speed * chosen
        left = forward * torch.tan(final_bearing[:, None] * self.horizon_fraction)
        candidate = torch.stack((forward, left), dim=-1)
        return base_waypoints + blend[..., None] * (candidate - base_waypoints)
