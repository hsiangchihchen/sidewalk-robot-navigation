"""Compare a trained model's lateral correction with its parent on paired validation clips."""
import json
from pathlib import Path

import numpy as np
import torch

from dataset import ClipDataset, TURN_DEG, bearing_deg
from vint import STEP, load_model, forward


@torch.inference_mode()
def measure(data, folder, parent, device="cuda"):
    # Load both Drive checkpoints and give them the same unaugmented validation inputs.
    folder = Path(folder)
    base = load_model(parent, device=device).eval()
    candidate = load_model(folder / "best.pt", device=device).eval()
    val = ClipDataset(str(data), "val", augment=False, return_goal_xy=True)
    loader = torch.utils.data.DataLoader(val, batch_size=64, num_workers=2)
    rows = []
    for batch in loader:
        obs, image, target, goal = (x.to(device) for x in batch)
        tips = [forward(model, obs, image, goal)[:, -1].cpu().numpy() for model in (base, candidate)]
        before, after = tips
        truth = bearing_deg(target[:, -1].cpu().numpy())
        errors = [np.abs((bearing_deg(tip) - truth + 180.0) % 360.0 - 180.0) for tip in tips]
        # Positive displacement means left. Positive angular gain means closer to the true WP5.
        shift_cm = (after[:, 1] - before[:, 1]) * (100 * STEP)
        rows.append(np.column_stack((truth, shift_cm, errors[0] - errors[1])))
    truth, shifts, gains = np.concatenate(rows).T

    # Typical and upper-tail shifts show how much the head moves WP5 across real validation views.
    groups = {"all": np.ones(len(truth), dtype=bool), "straight": np.abs(truth) <= TURN_DEG,
              "left": truth > TURN_DEG, "right": truth < -TURN_DEG}
    summary = {}
    print("Validation WP5 vs run 6    N    signed cm (median)    absolute cm (median / P90)    angular gain (median deg)")
    for name, mask in groups.items():
        shift = shifts[mask]
        gain = gains[mask & np.isfinite(gains)]
        if not len(shift):
            continue
        p50, p90 = np.percentile(np.abs(shift), (50, 90))
        median_gain = float(np.median(gain)) if len(gain) else None
        summary[name] = dict(n=len(shift), valid_angles=len(gain), signed_median_cm=float(np.median(shift)),
                             abs_median_cm=float(p50), abs_p90_cm=float(p90), median_gain_deg=median_gain)
        angle = "n/a" if median_gain is None else f"{median_gain:+.3f}"
        print(f"{name:>6} {len(shift):>19} {np.median(shift):>15.3f} {p50:>17.3f} / {p90:.3f} {angle:>21}")
    output = folder / "lateral_diagnostic.json"
    pending = folder / "lateral_diagnostic.pending.json"
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False))
    pending.replace(output)
    print("Validation diagnostic:", output, flush=True)
