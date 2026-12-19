"""Apply Run 16 steering only for a visible upright obstacle in Run 15's path."""
import torch
from torch import nn
from torch.nn import functional as F


class SelectivePlanner(nn.Module):
    def __init__(self):
        super().__init__()
        # Evaluate two commands across the same physical bumper at each distance.
        self.register_buffer("lengths", torch.linspace(0.25, 2.25, 17))
        self.register_buffer("offsets", torch.linspace(-0.36, 0.36, 9))

    def forward(self, current_obstacle, run15, run16):
        paths = torch.stack((run15, run16), dim=1)
        speed = (paths[:, :, 1, 0:1] / 0.625).clamp(0, 1.5)
        tip = paths[:, :, -1]
        bearing = torch.sign(tip[..., 0:1]) * torch.atan(tip[..., 1:2] / tip[..., 0:1].abs().clamp_min(1e-6))
        rate = (bearing / 0.625).clamp(-0.65, 0.65)
        wheel_curve = (rate / speed.clamp_min(0.1)).clamp(-0.8, 0.8)
        slip = torch.atan(0.228 * wheel_curve)
        k = wheel_curve * slip.cos()
        yaw = k * self.lengths
        # Stable circular-arc chord, including the straight limit. The half
        # angle stays below 0.9 rad over this horizon.
        half = 0.5 * yaw
        divisor = torch.where(half.abs() > 1e-3, half, torch.ones_like(half))
        chord = self.lengths * torch.where(half.abs() > 1e-3, half.sin() / divisor, torch.ones_like(half))
        x = chord * (slip + half).cos() + 0.38 * yaw.cos()
        y = chord * (slip + half).sin() + 0.38 * yaw.sin()
        x = x[..., None] - self.offsets * yaw.sin()[..., None]
        y = y[..., None] + self.offsets * yaw.cos()[..., None]
        depth = x.clamp_min(0.05)
        u = -y / depth
        # Look for the object near its base and 25 cm higher in the same column.
        lower = (224 / 126) * (0.55 - 0.08) / depth
        upper = (224 / 126) * (0.55 - 0.33) / depth
        visible = (x > 0) & (u.abs() <= 1 - 1/224) & (lower <= 1 - 1/126)
        grid = torch.stack((torch.cat((u, u), dim=-1), torch.cat((lower, upper), dim=-1)), dim=-1)
        samples = F.grid_sample(current_obstacle, grid.flatten(2, 3), align_corners=False)
        samples = samples[:, 0].reshape_as(grid[..., 0])
        bottom, top = samples.chunk(2, dim=-1)
        evidence = torch.minimum(bottom, top)
        # Compare equal travel distances. Slowing down by itself does not
        # show that the alternative passes the obstacle.
        near = self.lengths <= (1.5 * speed[:, :1]).clamp(0.9, 2.25)
        risk = torch.where(visible & near[..., None], evidence, torch.zeros_like(evidence)).amax(dim=(-2, -1))
        # Both a positive obstacle sighting and a reduction in exposure are
        # required. Uniformly blocked or uninformative views keep the baseline.
        use_clearance = (risk[:, 0] >= 0.55) & (risk[:, 1] < risk[:, 0] - 0.10)
        return torch.where(use_clearance[:, None, None], run16, run15)
