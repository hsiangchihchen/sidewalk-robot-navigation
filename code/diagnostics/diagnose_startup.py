"""Measure how missing camera history changes run 6 on paired validation examples."""
import argparse
import sys
from pathlib import Path

import torch


def pad_history(obs, available):
    # The official controller repeats the oldest available RGB frame on the left.
    frames = obs.unflatten(1, (6, 3))
    index = torch.arange(6, device=obs.device).clamp_min(6 - available)
    return frames.index_select(1, index).flatten(1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.drive / "mini-project-nav" / "code"))
    for bundle in (Path("/content/nav_goal_trials.zip"), args.drive / "nav_goal_trials.zip"):
        if bundle.is_file():
            sys.path.insert(0, str(bundle))
            break
    from dataset import ClipDataset
    from vint import STEP, forward, load_model

    # Read the checkpoint from Drive and the unaugmented validation clips from Colab.
    run = args.drive / "runs" / "decoder_head_turn25_goalxy"
    model = load_model(str(run / "best.pt"), device="cuda").eval()
    val = ClipDataset(str(args.data), "val", augment=False, return_goal_xy=True)
    loader = torch.utils.data.DataLoader(val, batch_size=64, num_workers=2)
    history_sizes = (6, 3, 2, 1)
    errors = {k: [] for k in history_sizes}
    angles = {k: [] for k in history_sizes}
    true_angles = []

    # Keep the current image, both goal inputs and all five target waypoints fixed.
    with torch.inference_mode():
        for obs, image, target, xy in loader:
            obs, image, target, xy = (item.cuda() for item in (obs, image, target, xy))
            true_angles.append(torch.rad2deg(torch.atan2(target[:, -1, 1], target[:, -1, 0])).cpu())
            for k in history_sizes:
                pred = forward(model, pad_history(obs, k), image, xy)
                errors[k].append(((pred - target).norm(dim=-1).mean(dim=1) * STEP).cpu())
                tip = pred[:, -1]
                bearing = torch.rad2deg(torch.atan2(tip[:, 1], tip[:, 0]))
                angles[k].append(bearing.masked_fill(tip.norm(dim=1) == 0, float("nan")).cpu())

    # Report paired changes relative to six real frames. Positive deltas mean larger errors.
    truth = torch.cat(true_angles)
    ade6 = torch.cat(errors[6])
    gap6 = (torch.cat(angles[6]) - truth + 180).remainder(360).sub(180).abs()
    print("frames  group       n  ADE_m  delta_ADE_m  WP5_MAE_deg  delta_WP5_deg  valid_angles")
    for k in history_sizes:
        ade = torch.cat(errors[k])
        gap = (torch.cat(angles[k]) - truth + 180).remainder(360).sub(180).abs()
        for group, mask in (("all", torch.isfinite(truth)), ("straight", truth.abs() <= 10),
                            ("left", truth > 10), ("right", truth < -10)):
            paired = mask & torch.isfinite(gap) & torch.isfinite(gap6)
            print(f"{k:6}  {group:8} {int(mask.sum()):5}  {ade[mask].mean():.3f}  "
                  f"{(ade-ade6)[mask].mean():+11.3f}  {gap[paired].mean():11.2f}  "
                  f"{(gap-gap6)[paired].mean():+13.2f}  {int(paired.sum()):12}")


if __name__ == "__main__":
    main()
