"""Compare a ViNT checkpoint's predicted WP5 bearing with the true direction of travel."""
import argparse

import numpy as np
import torch

from dataset import TURN_DEG, ClipDataset, bearing_deg, is_turn, label_bearings
from vint import load_model, predict_batch

NEAR_ZERO_DEG = 5.0


def direction_masks(truth):
    """Assign each sample to one group using its ground truth."""
    turns = is_turn(truth)
    return {"Straight": ~turns, "Left": turns & (truth > 0), "Right": turns & (truth < 0)}


@torch.inference_mode()
def validation_bearings(model, loader, device):
    """Keep each prediction paired with the true WP5 from the same validation example."""
    model.eval()
    truth, predictions = [], []
    for batch in loader:
        pred = predict_batch(model, batch, device)
        # WP5 is the endpoint at 1.25 s. The common distance scale cancels in atan2.
        truth.append(bearing_deg(batch[2][:, -1].numpy()))
        predictions.append(bearing_deg(pred[:, -1].cpu().numpy()))
    return np.concatenate(truth), np.concatenate(predictions)


def report_validation(truth, predictions):
    print(f"\nValidation: {len(truth):,} moments grouped by true WP5 bearing (angles in degrees)")
    print("Group         N  ValidPred   TrueMean   PredMean   TrueMedian   PredMedian   Median|Pred|   Near0_N   Near0_%")
    majority = {}
    for name, mask in direction_masks(truth).items():
        t, p = truth[mask], predictions[mask]
        group_size = t.size
        # Use matched pairs for angle summaries and show how many predictions had a defined bearing.
        defined = np.isfinite(p)
        t, p = t[defined], p[defined]
        if not p.size:
            print(f"{name:<9} {group_size:5} {0:10}   no defined predictions")
            continue
        # Count individual near-zero predictions so opposite turns cannot cancel in a signed average.
        near = np.count_nonzero(np.abs(p) <= NEAR_ZERO_DEG)
        majority[name] = 2 * near > p.size
        print(f"{name:<9} {group_size:5} {p.size:10} {t.mean():10.2f} {p.mean():10.2f} "
              f"{np.median(t):12.2f} {np.median(p):12.2f} {np.median(np.abs(p)):14.2f} "
              f"{near:9} {100 * near / p.size:9.2f}")
    if "Left" in majority and "Right" in majority:
        both = majority["Left"] and majority["Right"]
        print(f"More than half of valid predictions within +/-{NEAR_ZERO_DEG:g} deg on each side? "
              f"Left={majority['Left']}, Right={majority['Right']}, Both={both}")
    else:
        print("The two-sided comparison needs valid predictions in both turn groups.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    # Count the recorded training distribution before random resampling and horizontal mirroring.
    train = ClipDataset(args.data, "train", augment=False)
    truth = label_bearings(train)
    print(f"Straight: |true angle| <= {TURN_DEG:g} deg. Left: above +{TURN_DEG:g}. Right: below -{TURN_DEG:g}.")
    print(f"Training: {len(truth):,} unique eligible moments")
    for name, mask in direction_masks(truth).items():
        print(f"{name:<9} {mask.sum():6,}  {100 * mask.mean():7.3f}%")

    # Use the same validation clips, fixed goal images and preprocessing as train.py.
    model = load_model(args.checkpoint, device="cuda")
    val = ClipDataset(args.data, "val", augment=False, return_goal_xy=model.goal_residual is not None)
    loader = torch.utils.data.DataLoader(val, batch_size=64, shuffle=False, num_workers=2)
    print(f"\nScoring {len(val):,} validation moments with {args.checkpoint} on CUDA", flush=True)
    actual, predicted = validation_bearings(model, loader, "cuda")
    report_validation(actual, predicted)


if __name__ == "__main__":
    main()
