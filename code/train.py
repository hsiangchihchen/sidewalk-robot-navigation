"""Fine-tune ViNT on the processed clips.

    python code/train.py --data data/processed --out runs/head_only --lr 1e-4

The goal-XY mode adds a waypoint correction head to a specified visual checkpoint.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F          # for the loss

from dataset import ClipDataset, bearing_deg, is_offset_goal, is_turn
from vint import STEP, load_model, pick_device, predict_batch


@torch.no_grad()
def validate(model, loader, mean_path, dev):
    """Average distance (meters) between predicted and true waypoints, and the same for always predicting the average path."""
    model.eval()
    errors, baseline = [], []
    for batch in loader:
        target = batch[2].to(dev)
        pred = predict_batch(model, batch, dev)
        errors.append(((pred - target).norm(dim=-1) * STEP).cpu())
        baseline.append(((mean_path.to(dev)[None] - target).norm(dim=-1) * STEP).cpu())
    return float(torch.cat(errors).mean()), float(torch.cat(baseline).mean())


def trainable_parameters(model, args):
    """Freeze ViNT, then enable gradients only for the layers selected for this run."""
    model.requires_grad_(False)
    if args.train_mode in ("spatial_head", "early_spatial_head"):
        # Fit the visual correction while retaining the scored parent's waypoint predictions as a base.
        head = getattr(model, args.train_mode)
        head.requires_grad_(True)
        return list(head.parameters())
    model.action_predictor.requires_grad_(True)
    if args.train_mode in ("decoder_head", "decoder_head_goalxy"):
        model.decoder.requires_grad_(True)
    if args.train_mode == "decoder_head_goalxy":
        model.goal_residual.requires_grad_(True)
    return [param for param in model.parameters() if param.requires_grad]


def make_optimizer(params, args, steps):
    """Decay the AdamW learning rate from --lr to zero over all batch updates."""
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    return optimizer, scheduler


def compute_loss(pred, target, lateral_weight=1.0):
    """Average weighted (forward, left) squared errors over the batch and five waypoints."""
    if lateral_weight == 1.0:
        return F.mse_loss(pred, target)

    # Normalize the coordinate weights so their sum stays one.
    squared_error = (pred - target).square()
    waypoint_loss = (squared_error[..., 0] + lateral_weight * squared_error[..., 1]) / (1 + lateral_weight)
    return waypoint_loss.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-mode", choices=("head_only", "decoder_head", "decoder_head_goalxy", "spatial_head", "early_spatial_head"), default="head_only")
    ap.add_argument("--init-checkpoint", help="initial ViNT state dict, required for goal-XY and spatial training")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lateral-weight", type=float, default=1.0,
                    help="relative weight of squared left error in the training loss (1 gives ordinary MSE)")
    ap.add_argument("--turn-fraction", type=float, default=None,
                    help="probability of sampling a turn (left and right combined); omit for uniform moment sampling")
    ap.add_argument("--straight-offset-fraction", type=float, default=None,
                    help="fraction of all draws with a straight WP5 and absolute goal bearing of 30 to 60 degrees; "
                         "uses part of the straight quota set by --turn-fraction")
    ap.add_argument("--train-goal-max-steps", type=int,
                    help="latest training goal frame in 0.25 s steps, capped at clip end (default 14)")
    ap.add_argument("--recovery-yaw-deg", type=float, default=0.0,
                    help="maximum virtual heading perturbation in training, in degrees (default 0)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto (CUDA if present, else CPU), cpu, cuda or mps")
    args = ap.parse_args()
    if not np.isfinite(args.lateral_weight) or args.lateral_weight < 0:
        ap.error("--lateral-weight must be finite and nonnegative")
    if args.turn_fraction is not None and not 0 <= args.turn_fraction <= 1:
        ap.error("--turn-fraction must be between 0 and 1")
    if args.train_goal_max_steps is not None and args.train_goal_max_steps < 3:
        ap.error("--train-goal-max-steps must be at least 3")
    if not 0 <= args.recovery_yaw_deg < 90:
        ap.error("--recovery-yaw-deg must be in [0, 90)")
    if args.straight_offset_fraction is not None:
        if args.turn_fraction is None:
            ap.error("--straight-offset-fraction requires --turn-fraction")
        if not 0 <= args.straight_offset_fraction <= 1 or args.turn_fraction + args.straight_offset_fraction > 1:
            ap.error("--straight-offset-fraction must be nonnegative and fit within the straight quota")
    spatial = args.train_mode in ("spatial_head", "early_spatial_head")
    use_goal_xy = args.train_mode == "decoder_head_goalxy" or spatial
    if use_goal_xy and not args.init_checkpoint:
        ap.error(f"{args.train_mode} requires --init-checkpoint")
    if args.init_checkpoint and os.path.realpath(args.init_checkpoint) in {
        os.path.realpath(os.path.join(args.out, name)) for name in ("best.pt", "last.pt")
    }:
        ap.error("choose a separate output folder to preserve the starting checkpoint")
    os.makedirs(args.out, exist_ok=True)
    dev = pick_device(args.device)

    model = load_model(args.init_checkpoint, device=dev, goal_xy=use_goal_xy,
                       spatial=args.train_mode == "spatial_head", early_spatial=args.train_mode == "early_spatial_head")
    if model.spatial_head is not None and args.train_mode != "spatial_head":
        ap.error("a spatial checkpoint requires --train-mode spatial_head")
    if model.early_spatial_head is not None and args.train_mode != "early_spatial_head":
        ap.error("an early spatial checkpoint requires --train-mode early_spatial_head")
    if model.goal_residual is not None and not use_goal_xy:
        ap.error("a goal-XY checkpoint requires --train-mode decoder_head_goalxy")

    need_train_goal = use_goal_xy or args.straight_offset_fraction is not None or args.recovery_yaw_deg > 0
    train_set = ClipDataset(args.data, "train", return_goal_xy=need_train_goal)
    val_set = ClipDataset(args.data, "val", augment=False, return_goal_xy=use_goal_xy)
    val_loader = torch.utils.data.DataLoader(val_set, 128, num_workers=args.workers)
    print(f"{len(train_set.items)} training moments, {len(val_set.items)} validation moments, device {dev}")

    # Estimate the original average-path baseline before changing the training draw probabilities.
    sample = np.stack([train_set[i][2].numpy() for i in range(2000)])
    mean_path = torch.from_numpy(sample.mean(0))

    # Apply training-only options after computing the original average path, before indexing goal frames.
    if args.train_goal_max_steps is not None:
        low, _ = train_set.goal_steps
        train_set.goal_steps = (low, args.train_goal_max_steps)
        print(f"Training goal window: {low} to {args.train_goal_max_steps} frames, capped at clip end", flush=True)
    if args.recovery_yaw_deg:
        train_set.recovery_yaw_deg = args.recovery_yaw_deg
        print(f"Training recovery yaw limit: {args.recovery_yaw_deg:g} degrees", flush=True)

    if args.turn_fraction is not None:
        if args.batch > len(train_set):
            ap.error("--batch must allow at least one full training batch to measure the turn fraction")
        train_set.set_turn_fraction(args.turn_fraction, straight_offset_fraction=args.straight_offset_fraction)
        print(f"Training turn target {args.turn_fraction:.2%} from {len(train_set.turn_indices)} turning "
              f"and {len(train_set.straight_indices)} straight moments", flush=True)
        if args.straight_offset_fraction is not None:
            print(f"Straight WP5 with offset goal target {args.straight_offset_fraction:.2%} of all training draws",
                  flush=True)
    # no shuffle=True: the training dataset already draws random samples
    train_loader = torch.utils.data.DataLoader(train_set, args.batch, num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)

    ade, avg_ade = validate(model, val_loader, mean_path, dev)
    print(f"before training: validation error {ade:.3f} m (average path: {avg_ade:.3f} m)", flush=True)

    params = trainable_parameters(model, args)
    opt, sched = make_optimizer(params, args, args.epochs * len(train_loader))

    log = [dict(epoch=0, val_error=ade)]
    if args.train_goal_max_steps is not None:
        log[0]["train_goal_max_steps"] = args.train_goal_max_steps
    if args.recovery_yaw_deg:
        log[0]["recovery_yaw_deg"] = args.recovery_yaw_deg
    if args.init_checkpoint:
        log[0].update(init_checkpoint=args.init_checkpoint, train_mode=args.train_mode)
    # Score a trained goal-XY candidate against its parent in the official closed-loop benchmark.
    best = float("inf") if use_goal_xy else ade
    for epoch in range(1, args.epochs + 1):
        if spatial:
            # Keep the frozen parent in inference mode, as it was in the official run 6 evaluation.
            model.eval()
            getattr(model, args.train_mode).train()
        else:
            model.train()
        start = time.time()
        turn_samples, train_samples, straight_offset_samples = 0, 0, 0
        for step, batch in enumerate(train_loader):
            if args.recovery_yaw_deg:
                # Count the sampled moment's original bearings before its synthetic heading change.
                source_wp5, source_goal = batch[-1].numpy().T
                batch = batch[:-1]
            target = batch[2]
            if args.turn_fraction is not None:
                wp5_angles = source_wp5 if args.recovery_yaw_deg else bearing_deg(target[:, -1].numpy())
                turns = is_turn(wp5_angles)
                turn_samples += int(np.count_nonzero(turns))
                train_samples += len(target)
                if args.straight_offset_fraction is not None:
                    # Use the coordinates paired with the actual goal image after mirroring.
                    goal_angles = source_goal if args.recovery_yaw_deg else bearing_deg(batch[3].numpy())
                    offset_goals = is_offset_goal(goal_angles)
                    straight_offset_samples += int(np.count_nonzero(~turns & offset_goals))
            # Fit the selected layers to this batch's waypoint positions.
            opt.zero_grad(set_to_none=True)
            pred = predict_batch(model, batch, dev)
            loss = compute_loss(pred, target.to(dev), args.lateral_weight)
            loss.backward()
            opt.step()

            # Advance the cosine schedule once per optimizer update.
            sched.step()

            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        ade, _ = validate(model, val_loader, mean_path, dev)
        if not np.isfinite(ade):
            raise FloatingPointError(f"Non-finite validation error at epoch {epoch}")
        print(f"epoch {epoch}: validation error {ade:.3f} m  ({time.time() - start:.0f} s)")
        record = dict(epoch=epoch, val_error=ade)
        if args.turn_fraction is not None:
            actual = turn_samples / train_samples
            record.update(turn_samples=turn_samples, train_samples=train_samples,
                          target_turn_fraction=args.turn_fraction, actual_turn_fraction=actual, optimizer_steps=step + 1)
            print(f"epoch {epoch}: turns {turn_samples}/{train_samples} ({actual:.2%}), "
                  f"target {args.turn_fraction:.2%}, optimizer steps {step + 1}", flush=True)
            if args.straight_offset_fraction is not None:
                observed = straight_offset_samples / train_samples
                record.update(straight_offset_samples=straight_offset_samples,
                              target_straight_offset_fraction=args.straight_offset_fraction,
                              actual_straight_offset_fraction=observed)
                print(f"epoch {epoch}: straight WP5 with offset goal {straight_offset_samples}/{train_samples} "
                      f"({observed:.2%}), target {args.straight_offset_fraction:.2%}", flush=True)
        log.append(record)
        torch.save(model.state_dict(), f"{args.out}/last.pt")
        if ade < best:
            best = ade
            torch.save(model.state_dict(), f"{args.out}/best.pt")
        json.dump(log, open(f"{args.out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
