"""Use the numeric goal to choose among similarly well-paved forward paths."""
import torch
from torch.nn import functional as F

from sidewalk_planner import SidewalkPlanner


class GoalPavementPlanner(SidewalkPlanner):
    def _support(self, surface):
        # Use Run 13's projection, vehicle width, and near-to-far footprint weighting.
        grid = self.grid.expand(surface.shape[0], -1, -1, -1)
        probabilities = F.grid_sample(surface, grid, mode="bilinear",
                                      padding_mode="border", align_corners=False)
        p = probabilities[:, 0].reshape(-1, self.curvature.numel(), 7, 5)
        p = torch.where(self.visible, p, p[..., 2:3])
        wheels = torch.minimum(p[..., 1], p[..., 3])
        margins = torch.minimum(p[..., 0], p[..., 4])
        footprint = 0.4 * p[..., 2] + 0.4 * wheels + 0.2 * margins
        return 0.75 * footprint.mean(dim=-1) + 0.25 * footprint.amin(dim=-1)

    def _goal_distances(self, goal, distance):
        # Follow the same circular turn and straight continuation sampled in the mask.
        # Compare at equal path length, shortening the lookahead near the destination.
        k = self.curvature
        length = distance.clamp(max=2.55)
        turn_length = torch.minimum(length, 0.96 / k.abs().clamp_min(1e-5))
        yaw = k * turn_length
        remaining = length - turn_length
        turning = k.abs() > 1e-5
        divisor = torch.where(turning, k, torch.ones_like(k))
        x = torch.where(turning, yaw.sin() / divisor, turn_length) + remaining * yaw.cos()
        y = torch.where(turning, (1 - yaw.cos()) / divisor, torch.zeros_like(yaw)) + remaining * yaw.sin()
        return torch.sqrt((goal[:, 0:1] - x).square() + (goal[:, 1:2] - y).square())

    def forward(self, surface_probability, run13_waypoints, goal):
        support = self._support(surface_probability)
        raw_speed = run13_waypoints[:, 1, 0:1] / 0.625
        speed = raw_speed.clamp(0.0, 1.5)
        tip = run13_waypoints[:, -1]
        bearing = torch.atan(tip[:, 1:2] / tip[:, 0:1].clamp_min(1e-5))
        parent_k = (bearing / 0.625).clamp(-0.65, 0.65) / speed.clamp_min(0.1)
        difference = (self.curvature - parent_k).abs()
        parent_index = difference.argmin(dim=1, keepdim=True)
        parent_support = support.gather(1, parent_index)

        distance = torch.sqrt(goal.square().sum(dim=1, keepdim=True))
        distances = self._goal_distances(goal, distance)
        gain = distances.gather(1, parent_index) - distances
        # Limit the tie-break to well-supported arcs in the top band of pavement scores.
        comparable = (support >= 0.75) & (support >= parent_support - 0.04)
        comparable = comparable & (support >= support.amax(dim=1, keepdim=True) - 0.08)
        unknown = (~self.visible).float().mean(dim=(-2, -1))
        merit = gain - 0.18 * difference - 0.18 * unknown
        merit = torch.where(comparable, merit, torch.full_like(merit, -1e4))
        choice = merit.argmax(dim=1, keepdim=True)
        best = merit.gather(1, choice)
        selected = self.curvature[choice]

        # Equally beneficial opposite turns (for example, a goal directly behind the
        # robot) have no directional evidence. Do not choose one by array-index order.
        opposite = self.curvature * selected < -1e-5
        opposite_best = torch.where(opposite, merit, torch.full_like(merit, -1e4)).amax(dim=1, keepdim=True)
        change = (best > 0.16) & (best - opposite_best > 0.04) & (parent_support >= 0.65)
        change = change & (speed > 0.1) & (tip[:, 0:1] > 0.1) & (distance > 1.0)

        # Encode the selected, supported command for the official PD controller.
        planned_speed = torch.minimum(speed, 0.65 / selected.abs().clamp_min(1e-5))
        forward = run13_waypoints[..., 0] * (planned_speed / raw_speed.clamp_min(0.1))
        final_bearing = 0.625 * planned_speed * selected
        left = forward * torch.tan(final_bearing * self.horizon_fraction)
        planned = torch.stack((forward, left), dim=-1)
        return torch.where(change[..., None], planned, run13_waypoints)
