"""Use the visible swept bumper to check and, if necessary, adjust Run 15's command."""
import torch
from torch.nn import functional as F

from ground_motion import GroundMotion, travel_to_pose
from turn_recovery_planner import TurnRecoveryPlanner


class ClearancePlanner(TurnRecoveryPlanner):
    def __init__(self):
        super().__init__()
        self.motion = GroundMotion()
        curves = torch.tensor([-0.76, -0.64, -0.52, -0.39, -0.26, -0.13, 0.0,
                                0.13, 0.26, 0.39, 0.52, 0.64, 0.76])
        lengths = torch.linspace(0.25, 2.5, 19)
        # Add 10 cm of clearance to the front and sides of the 0.76 x 0.61 m body.
        nose = 0.38 + 0.10
        # Allow 0.10 m of lateral drift per metre of lookahead.
        offsets = (0.405 + 0.10 * lengths[:, None]) * torch.linspace(-1., 1., 11)
        curve = curves[:, None]
        slip = torch.atan(0.5 * 0.456 * curve)
        curvature = curve * slip.cos()
        yaw = curvature * lengths
        divisor = torch.where(curve == 0, torch.ones_like(curve), curvature)
        x = torch.where(curve == 0, lengths, ((yaw + slip).sin() - slip.sin()) / divisor)
        y = (slip.cos() - (yaw + slip).cos()) / divisor
        x = (x + nose * yaw.cos())[..., None] - offsets * yaw.sin()[..., None]
        y = (y + nose * yaw.sin())[..., None] + offsets * yaw.cos()[..., None]
        grid = torch.stack((-y / x, (224 / 126) * 0.55 / x), dim=-1)
        seen = (x > 0) & (grid[..., 0].abs() <= 1 - 1 / 224) & (grid[..., 1].abs() <= 1 - 1 / 126)
        self.register_buffer("bumper_grid", grid.reshape(1, len(curves), -1, 2))
        self.register_buffer("bumper_visible", seen)
        self.register_buffer("bumper_x", x)
        self.register_buffer("bumper_y", y)
        self.register_buffer("lengths", lengths)
        self.register_buffer("steering", curves)

    def _clearance(self, surface, prior_surface, travel, yaw, confidence):
        p = F.grid_sample(surface, self.bumper_grid.expand(surface.shape[0], -1, -1, -1),
                          mode="bilinear", padding_mode="zeros", align_corners=False)
        p = p[:, 0].reshape(-1, *self.bumper_visible.shape)
        # Transform the same physical footprint back into the earlier camera.
        # Use its evidence only where the current camera no longer sees the ground.
        dx, dy = travel_to_pose(travel, yaw)
        dx, dy = dx[..., None, None], dy[..., None, None]
        angle = yaw[..., None, None]
        old_x = dx + angle.cos() * self.bumper_x - angle.sin() * self.bumper_y
        old_y = dy + angle.sin() * self.bumper_x + angle.cos() * self.bumper_y
        depth = old_x.clamp_min(0.05)
        u, v = -old_y / depth, (224 / 126) * 0.55 / depth
        prior_grid = torch.stack((u, v), dim=-1).flatten(2, 3)
        earlier = F.grid_sample(prior_surface, prior_grid, mode="bilinear",
                                padding_mode="zeros", align_corners=False)[:, 0].reshape_as(p)
        history_seen = (u.abs() <= 1 - 1/224) & (v <= 1 - 1/126) & (old_x > 0)
        history_seen = history_seen & (confidence[..., None, None] >= 0.5)
        seen = self.bumper_visible | history_seen
        p = torch.where(self.bumper_visible, p, earlier)
        # Require a second observation across the bumper or along the direction
        # of travel before treating a low pavement probability as an obstruction.
        low = seen & (p < 0.50)
        strong = seen & (p < 0.25)
        across = (strong[..., 1:] & low[..., :-1]) | (low[..., 1:] & strong[..., :-1])
        along = (strong[:, :, 1:] & low[:, :, :-1]) | (low[:, :, 1:] & strong[:, :, :-1])
        blocked = across.any(-1) | F.pad(along.any(-1).float(), (0, 1)).bool()
        # End the comparison when less than half the bumper is visible. This avoids
        # rewarding a tight arc merely for going off camera sooner.
        observed = seen.sum(-1) >= (seen.shape[-1] // 2 + 1)
        extent = torch.where(observed, self.lengths, torch.zeros_like(self.lengths)).amax(-1)
        first = torch.where(blocked, self.lengths, torch.full_like(self.lengths, 3.0)).amin(-1)
        support = (p * seen).sum((-2, -1)) / seen.sum((-2, -1)).clamp_min(1)
        return first, torch.minimum(first, extent), support

    def forward(self, surface, base, goal, prior_surface, images):
        return self.plan(surface, base, goal, prior_surface, *self.motion(images))

    def plan(self, surface, base, goal, prior_surface, travel, net_yaw, confidence):
        original = super().forward(surface, base, goal)
        speed = (original[:, 1, 0:1] / 0.625).clamp(0, 1.5)
        tip = original[:, -1]
        yaw = torch.sign(tip[:, 0:1]) * torch.atan(tip[:, 1:2] / tip[:, 0:1].abs().clamp_min(1e-6))
        command = (yaw / 0.625).clamp(-0.65, 0.65)
        curvature = (command / speed.clamp_min(0.1)).clamp(-0.76, 0.76)
        deviation = (self.steering - curvature).abs()
        current = deviation.argmin(dim=1, keepdim=True)
        obstruction, clear, support = self._clearance(surface, prior_surface, travel, net_yaw, confidence)
        first = obstruction.gather(1, current)
        # Change direction only when the current command has positive evidence of
        # a hazard and another arc has more visibly clear travel before contact.
        # Replan at 4 Hz. Once an arc is clear through the 1.25-second
        # waypoint horizon plus one decision interval, extra visible straight
        # pavement is no reason to miss a needed bend.
        horizon = (1.5 * speed).clamp(0.9, 2.25)
        eligible = (first <= horizon) & (clear >= first + 0.25) & (support >= 0.70)
        goal_side = goal[:, 1:2] / goal.norm(dim=1, keepdim=True).clamp_min(1e-5)
        merit = torch.minimum(clear, horizon + 0.25) - 0.70 * deviation + 0.10 * goal_side * self.steering
        merit = torch.where(eligible, merit, torch.full_like(merit, -10.0))
        choice = merit.argmax(dim=1, keepdim=True)
        chosen = self.steering[choice]
        # With equal opposite alternatives keep the current command until there
        # is directional evidence from the image, goal or original steering.
        opposite = chosen * self.steering < 0
        opposite_merit = torch.where(opposite, merit, torch.full_like(merit, -10.0)).amax(dim=1, keepdim=True)
        unique = merit.gather(1, choice) > opposite_merit + 1e-4
        change = eligible.any(1, keepdim=True) & unique & (speed > 0.1)
        # Steering curvature is commanded at a reduced approach speed. WP2
        # encodes speed and the final waypoint encodes yaw for the shared PD.
        planned_speed = speed.clamp(max=0.85)
        planned_yaw = planned_speed * chosen
        forward = planned_speed * self.times
        left = forward * torch.tan(0.5 * planned_yaw * self.times)
        return torch.where(change[..., None], torch.stack((forward, left), dim=-1), original)
