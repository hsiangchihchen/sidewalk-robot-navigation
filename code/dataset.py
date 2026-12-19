"""One training sample, and the train / validation / test split.

A sample is what the model sees and should predict at one moment of one clip:
    obs      the last six camera frames (0.25 s apart)
    goal     a later camera frame of the same clip: the picture of the place the robot is heading for
    target   where the robot really was 0.25, 0.5, ... 1.25 s later, in the robot's frame

Waypoint targets use model units, STEP meters each (see vint.py). Optional goal coordinates use meters.
"""
import hashlib
import json

import cv2
import numpy as np
import torch

from vint import CONTEXT, CX, CY, FX, FY, MEAN, STD, STEP, WAYPOINTS

MIN_MOVE = 0.15         # meters the robot must move in 1.25 s for a moment to be used (not standing still)
TURN_DEG = 10.0         # absolute WP5 bearing above which a training moment counts as a turn


def split_of(recording, val=0.1, test=0.1):
    """Which split a recording belongs to: "train", "val" or "test".

    The choice depends only on the recording's name, so all of its clips land in the same split. Splitting by clip or by frame
    would put near-identical frames into both training and validation.
    """
    h = int(hashlib.md5(recording.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else "val" if h < test + val else "train"


def world_to_robot(points, pose):
    """Express world positions in their reference pose(s): x forward, y left."""
    pose = np.asarray(pose)
    d = points[..., :2] - pose[..., :2]
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def bearing_deg(points):
    """Signed angle of (forward, left) endpoints relative to the robot, positive to the left."""
    x, y = np.asarray(points, dtype=np.float64).T
    defined = np.isfinite(x) & np.isfinite(y) & ((x != 0) | (y != 0))
    return np.where(defined, np.degrees(np.arctan2(y, x)), np.nan)


def is_turn(truth):
    """Use the same true WP5 threshold for sampling, counting and diagnosis."""
    if not np.isfinite(truth).all():
        raise ValueError("A true WP5 has an undefined bearing.")
    return np.abs(truth) > TURN_DEG


def is_offset_goal(angle_deg):
    """Goals 30 to 60 degrees to either side; an undefined bearing is outside the band."""
    magnitude = np.abs(angle_deg)
    return (magnitude >= 30) & (magnitude <= 60)


def label_bearings(dataset):
    """Read the original endpoint of every eligible moment once, without loading training images."""
    points = np.empty((len(dataset.items), 2), dtype=np.float32)
    for i, (clip_index, t) in enumerate(dataset.items):
        start = dataset.clips[clip_index]["start"] + t
        points[i] = world_to_robot(dataset.poses[start + WAYPOINTS], dataset.poses[start]) / STEP
    return bearing_deg(points)


def normalize(frame):
    """uint8 [64, 85, 3] -> float32 [3, 64, 85], with the ImageNet statistics ViNT expects."""
    return ((frame.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def yaw_observations(frames, yaw):
    """Rotate the six observation cameras left by yaw radians about their own optical centers."""
    # The aligned image has black padding around a 90-degree horizontal, 16:9 pinhole view.
    # Warp its valid rectangle, keeping the padding fixed and extending edge pixels into unseen areas.
    cx, cy = CX - 0.5, CY - 0.5
    left, right = int(np.ceil(cx - FX)), int(np.floor(cx + FX)) + 1
    top, bottom = int(np.ceil(cy - FY * 9 / 16)), int(np.floor(cy + FY * 9 / 16)) + 1
    camera = np.array([[FX, 0, cx - left], [0, FY, cy - top], [0, 0, 1]])
    c, s = np.cos(yaw), np.sin(yaw)
    new_ray_to_old = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    mapping = camera @ new_ray_to_old @ np.linalg.inv(camera)
    rotated = frames.copy()
    for src, dst in zip(frames, rotated):
        dst[top:bottom, left:right] = cv2.warpPerspective(
            src[top:bottom, left:right], mapping, (right - left, bottom - top),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return rotated


class ClipDataset(torch.utils.data.Dataset):
    """Yields (obs [18, 64, 85], goal [3, 64, 85], target [5, 2]) for the clips of one split.

    root         the folder written by prepare_data.py
    split        "train", "val" or "test"
    goal_steps   (min, max): the goal picture is the frame this many steps (0.25 s each) after the current one, capped at the end of the
                 clip. Training draws a random number from this range for every sample; validation always uses the middle of it.
    augment      True for training: random samples, left-right mirroring, brightness changes.
                 False for validation: every valid moment once, in order.
    return_goal_xy   Append the goal image position as float32 [forward, left] in meters.
    """

    def __init__(self, root, split, goal_steps=(3, 14), augment=True, epoch_len=60000, return_goal_xy=False):
        self.root = root
        self._frames = None                                 # opened on first use, so workers started with "spawn" (macOS) don't copy it
        self.poses = np.load(f"{root}/poses.npy")           # [total frames, 3]: x, y, yaw
        self.clips = [c for c in json.load(open(f"{root}/index.json")) if split_of(c["recording"]) == split]
        self.goal_steps, self.augment, self.epoch_len = goal_steps, augment, epoch_len
        self.turn_fraction = None
        self.straight_offset_fraction = None
        self.recovery_yaw_deg = 0.0
        self.return_goal_xy = return_goal_xy

        # the usable moments: (clip, frame) pairs from which the robot moves, with room for the goal picture
        self.items = []
        for ci, clip in enumerate(self.clips):
            p = self.poses[clip["start"]:clip["start"] + clip["n"], :2]
            for t in range(CONTEXT - 1, clip["n"] - max(goal_steps[0], WAYPOINTS) - 1):
                if np.linalg.norm(p[t + WAYPOINTS] - p[t]) >= MIN_MOVE:
                    self.items.append((ci, t))

    @property
    def frames(self):
        """All frames of the dataset [total frames, 64, 85, 3], memory-mapped from frames.npy."""
        if self._frames is None:
            self._frames = np.load(f"{self.root}/frames.npy", mmap_mode="r")
        return self._frames

    def __len__(self):
        return self.epoch_len if self.augment else len(self.items)

    def set_turn_fraction(self, fraction, straight_offset_fraction=None):
        """Set fractions of all draws for turns and, optionally, straight WP5s with offset goals."""
        if not self.augment or not 0 <= fraction <= 1:
            raise ValueError("Turn sampling needs an augmented dataset and a fraction in [0, 1].")
        if straight_offset_fraction is not None and not (0 <= straight_offset_fraction <= 1
                                                        and fraction + straight_offset_fraction <= 1):
            raise ValueError("The straight-offset quota must fit within the straight quota.")
        turns = is_turn(label_bearings(self))
        turn_indices = np.flatnonzero(turns)
        straight_indices = np.flatnonzero(~turns)
        if fraction > 0 and not turn_indices.size:
            raise ValueError("No eligible turns for the requested turn fraction.")
        if fraction < 1 and not straight_indices.size:
            raise ValueError("No eligible straight moments for the requested turn fraction.")
        if straight_offset_fraction is not None and fraction < 1:
            self._index_straight_goals(straight_indices, fraction, straight_offset_fraction)
        self.turn_indices, self.straight_indices = turn_indices, straight_indices
        self.turn_fraction = fraction
        self.straight_offset_fraction = straight_offset_fraction

    def _index_straight_goals(self, indices, turn_fraction, offset_fraction):
        # Index valid future frames from poses alone; the selected step will also select the image.
        clips, times = np.asarray(self.items)[indices].T
        starts = np.array([clip["start"] for clip in self.clips])[clips] + times
        remaining = np.array([clip["n"] for clip in self.clips])[clips] - 1 - times
        low, high = self.goal_steps
        counts = np.minimum(high, remaining) - low + 1
        offset_mask = np.zeros((len(indices), counts.max()), dtype=bool)
        for j in range(offset_mask.shape[1]):
            valid = counts > j
            now = starts[valid]
            xy = world_to_robot(self.poses[now + low + j], self.poses[now])
            offset_mask[valid, j] = is_offset_goal(bearing_deg(xy.astype(np.float32)))

        # Weight a moment by the fraction of its valid goal frames in the requested group.
        # Then choosing a matching frame uniformly preserves the original within-group distribution.
        rates = offset_mask.sum(axis=1) / counts
        regular_cdf, offset_cdf = np.cumsum(1 - rates), np.cumsum(rates)
        if offset_fraction > 0 and offset_cdf[-1] == 0:
            raise ValueError("No straight WP5 has an eligible offset goal frame.")
        if turn_fraction + offset_fraction < 1 and regular_cdf[-1] == 0:
            raise ValueError("No straight WP5 has an eligible goal outside the offset band.")
        self._goal_counts, self._goal_offset_mask = counts, offset_mask
        self._goal_cdfs = (regular_cdf, offset_cdf)

    def _draw_training_index(self, rng):
        """Sample uniformly within the selected pool, with replacement across draws."""
        if self.turn_fraction is None:
            return rng.integers(len(self.items))
        pool = self.turn_indices if rng.random() < self.turn_fraction else self.straight_indices
        return rng.choice(pool)

    def _sample_moment_and_goal(self, i, rng):
        if self.straight_offset_fraction is not None:
            draw = rng.random()
            if draw >= self.turn_fraction:
                offset = draw < self.turn_fraction + self.straight_offset_fraction
                cdf = self._goal_cdfs[int(offset)]
                row = cdf.searchsorted(rng.random() * cdf[-1], side="right")
                mask = self._goal_offset_mask[row, :self._goal_counts[row]]
                step = self.goal_steps[0] + rng.choice(np.flatnonzero(mask == offset))
                return self.straight_indices[row], step
            i = rng.choice(self.turn_indices)
        elif self.augment:
            i = self._draw_training_index(rng)
        ci, t = self.items[i]
        low, high = self.goal_steps
        high = min(high, self.clips[ci]["n"] - 1 - t)
        steps = int(rng.integers(low, high + 1)) if self.augment else min((low + self.goal_steps[1]) // 2, high)
        return i, steps

    def __getitem__(self, i):
        # Training samples with replacement; validation keeps its fixed goal for each moment.
        rng = np.random.default_rng() if self.augment else np.random.default_rng(i)
        i, steps = self._sample_moment_and_goal(i, rng)
        ci, t = self.items[i]
        clip = self.clips[ci]
        poses = self.poses[clip["start"]:clip["start"] + clip["n"]]
        first = clip["start"] + t - CONTEXT + 1
        obs = np.array(self.frames[first:first + CONTEXT])                          # [6, 64, 85, 3], oldest first
        # The goal picture and its robot-frame coordinates must refer to the same future frame.
        goal_t = t + steps
        goal = np.array(self.frames[clip["start"] + goal_t])
        recovery = self.augment and self.recovery_yaw_deg > 0
        if self.return_goal_xy or recovery:
            goal_xy = world_to_robot(poses[goal_t], poses[t]).astype(np.float32)
        target = (world_to_robot(poses[t + np.arange(1, WAYPOINTS + 1)], poses[t]) / STEP).astype(np.float32)

        if recovery:
            # Quotas describe the sampled real trajectory before a virtual heading change.
            source_bearings = np.array([bearing_deg(target[-1]), bearing_deg(goal_xy)], np.float32)
        if self.augment:
            if rng.random() < 0.5:                          # mirror left and right: flip the pictures and y
                obs, goal, target = obs[:, :, ::-1], goal[:, ::-1], target * np.array([1, -1], np.float32)
                if self.return_goal_xy or recovery:
                    goal_xy[1] *= -1
            if recovery and rng.random() < 0.5:
                # The goal camera stays at its recorded terminal pose. The recovery target aims
                # back toward the recorded future path, expressed in the rotated robot frame.
                yaw = np.deg2rad(rng.uniform(-self.recovery_yaw_deg, self.recovery_yaw_deg))
                obs = yaw_observations(obs, yaw)
                c, s = np.cos(yaw), np.sin(yaw)
                rotate_xy = np.array([[c, -s], [s, c]], np.float32)
                target, goal_xy = target @ rotate_xy, goal_xy @ rotate_xy
            gain, bias = rng.uniform(0.75, 1.25), rng.uniform(-20, 20)             # contrast and brightness, the same for all pictures
            obs, goal = np.clip(obs * gain + bias, 0, 255), np.clip(goal * gain + bias, 0, 255)
        obs = np.concatenate([normalize(np.ascontiguousarray(f).astype(np.uint8)) for f in obs], 0)
        goal = normalize(np.ascontiguousarray(goal).astype(np.uint8))
        sample = (torch.from_numpy(obs), torch.from_numpy(goal), torch.from_numpy(np.ascontiguousarray(target)))
        if self.return_goal_xy:
            sample += (torch.from_numpy(goal_xy),)
        if recovery:
            sample += (torch.from_numpy(source_bearings),)
        return sample
