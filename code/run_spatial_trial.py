"""Train a spatial correction on Colab and compare it with the incumbent on all 53 official dev routes."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from run_goal_trials import TARGET, count_routes, training_complete


def train(data, folder, parent, mode="spatial_head"):
    from train import main as train_main

    # Fit the new lateral correction on real clips with run 6's original sampling and loss.
    sys.argv = [
        "train.py", "--data", str(data), "--out", str(folder),
        "--train-mode", mode, "--init-checkpoint", str(parent),
        "--turn-fraction", "0.25", "--lateral-weight", "1", "--lr", "1e-4",
        "--batch", "64", "--epochs", "4", "--workers", "2", "--device", "cuda",
    ]
    print("Training:", *sys.argv, flush=True)
    train_main()


def export(package, folder, mode="spatial_head"):
    from export_onnx import export_module
    from vint import Waypoints, load_model

    model = load_model(folder / "best.pt")
    if getattr(model, mode, None) is None or model.goal_residual is None:
        raise ValueError(f"Expected both {mode} and the inherited goal-XY head.")
    # Publish the ONNX on Drive after numerical parity and the official drive check pass.
    candidate = folder / "submission.pending.onnx"
    export_module(Waypoints(model), str(candidate))
    subprocess.run([sys.executable, "-u", "check_submission.py", candidate], cwd=package, check=True)
    candidate.replace(folder / "submission.onnx")


def main(trial=10):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trial", type=int, default=trial, choices=[10, 11])
    parser.add_argument("--stage", choices=["train", "export", "measure"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    drive, data = args.drive.resolve(), args.data.resolve()
    package = drive / "mini-project-nav"
    trial = args.trial
    runs = drive / "runs"
    folders = {6: runs / "decoder_head_turn25_goalxy", 10: runs / "decoder_head_goalxy_spatial",
               11: runs / "decoder_head_goalxy_spatial_early"}
    # Both spatial heads start at run 6, so their official scores can be compared directly.
    parent = folders[6] / "best.pt"
    mode = "early_spatial_head" if trial == 11 else "spatial_head"
    incumbent = 10 if trial == 11 else 6
    control, folder = folders[incumbent], folders[trial]
    sys.path.insert(1, str(package / "code"))
    if args.stage == "train":
        train(data, folder, parent, mode)
        return
    if args.stage == "export":
        export(package, folder, mode)
        return
    if args.stage == "measure":
        if trial != 11:
            parser.error("the validation diagnostic requires --trial 11")
        from measure_lateral import measure
        measure(data, folder, parent)
        return

    # The benchmark manifest identifies the routes for evaluation and score verification.
    dev = json.loads((package / "evaluation-scenes" / "dev.json").read_text())
    expected = {(scene, ep["route_id"]) for scene, spec in dev["scenes"].items() for ep in spec["episodes"]}
    base_s, base_c = count_routes(control / "results.json", expected)
    print(f"Run {incumbent}: {base_s}/53 successes, {base_c} collision routes. Target: {TARGET}/53.", flush=True)

    # Run training and export separately to free GPU memory before simulation.
    command = [sys.executable, "-u", sys.argv[0], "--drive", str(drive), "--data", str(data), "--trial", str(trial)]
    trained = training_complete(folder)
    if not trained:
        subprocess.run([*command, "--stage", "train"], check=True)
        if not training_complete(folder):
            raise RuntimeError(f"Run {trial} did not save all four epochs and best.pt.")
    initial = json.loads((folder / "log.json").read_text())[0]
    if initial.get("train_mode") != mode:
        raise ValueError(f"Expected a {mode} training log in {folder}")
    checkpoint_time = (folder / "best.pt").stat().st_mtime_ns
    if trial == 11:
        # Measure the selected checkpoint on held-out clips before the renderer claims the GPU.
        report = folder / "lateral_diagnostic.json"
        if not trained or not report.is_file() or not report.stat().st_size or report.stat().st_mtime_ns < checkpoint_time:
            subprocess.run([*command, "--stage", "measure"], check=True)
        print("Validation diagnostic:", report, flush=True)
    onnx = folder / "submission.onnx"
    exported = (trained and onnx.is_file() and onnx.stat().st_size > 0
                and onnx.stat().st_mtime_ns >= checkpoint_time)
    if not exported:
        subprocess.run([*command, "--stage", "export"], check=True)

    # Resume an interrupted evaluation using the checked ONNX and validate all route IDs.
    results = folder / "results.json"
    counts = None
    if exported and results.is_file() and results.stat().st_mtime_ns >= onnx.stat().st_mtime_ns:
        try:
            counts = count_routes(results, expected)
        except (ValueError, KeyError, TypeError):
            print("Incomplete results. Replaying all 53 routes.", flush=True)
    if counts is None:
        pending = folder / "results.pending.json"
        subprocess.run(
            [sys.executable, "-u", "evaluate.py", "--policy", "code/onnx_policy.py",
             "--onnx", onnx, "--benchmark", "dev", "--device", "cuda", "--out", pending],
            cwd=package, env={**os.environ, "OMP_NUM_THREADS": "2"}, check=True,
        )
        counts = count_routes(pending, expected)
        pending.replace(results)

    successes, collisions = counts
    print(f"Run {trial}: {successes}/53 successes ({100 * successes / 53:.2f}%), {collisions} collision routes.")
    print(f"Run {trial} minus run {incumbent}: {successes-base_s:+d} successful routes, {collisions-base_c:+d} collision routes.")
    preferred = (successes, -collisions) > (base_s, -base_c)
    winner, best, best_folder = (trial, successes, folder) if preferred else (incumbent, base_s, control)
    print("Official results:", results)
    print(f"Best model: run {winner}. Best ONNX: {best_folder / 'submission.onnx'}")
    if best >= TARGET:
        print("75% dev target reached.")
    else:
        print(f"{TARGET-best} additional successful routes needed for 75%.")


if __name__ == "__main__":
    main()
