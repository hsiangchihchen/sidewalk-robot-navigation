"""Run and score two camera-based ViNT experiments on the user's Colab GPU."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


FOLDERS = {
    6: "decoder_head_turn25_goalxy",
    8: "decoder_head_goalxy_goal32",
    9: "decoder_head_goalxy_goal32_yaw12",
}
TARGET = 40


def count_routes(result_path, expected):
    episodes = json.loads(result_path.read_text())["episodes"]
    keys = {(row["scene"], row["route"]) for row in episodes}
    if len(episodes) != 53 or len(expected) != 53 or keys != expected:
        raise ValueError(f"Expected exactly one result per official route in {result_path}")
    return sum(row["success"] for row in episodes), sum(row["collisions"] > 0 for row in episodes)


def train(args, folder, parent):
    from train import main as train_main

    # Start each comparison at the same visual checkpoint as run 6.
    sys.argv = ["train.py", "--data", str(args.data), "--out", str(folder),
                "--train-mode", "decoder_head_goalxy", "--init-checkpoint", str(parent),
                "--turn-fraction", "0.25", "--train-goal-max-steps", "32",
                "--lateral-weight", "1", "--lr", "1e-4", "--batch", "64",
                "--epochs", "4", "--workers", "2", "--device", "cuda"]
    if args.trial == 9:
        sys.argv.extend(["--recovery-yaw-deg", "12"])
    print("Training:", *sys.argv, flush=True)
    train_main()


def score(package, folder):
    from export_onnx import export_module
    from vint import Waypoints, load_model

    model = load_model(folder / "best.pt")
    if model.goal_residual is None:
        raise ValueError("The checkpoint must include a trained goal-XY head.")
    onnx = folder / "submission.onnx"
    export_module(Waypoints(model), str(onnx))
    subprocess.run([sys.executable, "-u", "check_submission.py", onnx], cwd=package, check=True)
    # Publish results.json only after the official evaluator completes and route IDs are checked.
    subprocess.run([sys.executable, "-u", "evaluate.py", "--policy", "code/onnx_policy.py",
                    "--onnx", onnx, "--benchmark", "dev", "--device", "cuda",
                    "--out", folder / "results.pending.json"], cwd=package,
                   env={**os.environ, "OMP_NUM_THREADS": "2"}, check=True)


def training_complete(folder):
    log = folder / "log.json"
    if not (folder / "best.pt").is_file() or not log.is_file():
        return False
    try:
        return [row["epoch"] for row in json.loads(log.read_text())] == [0, 1, 2, 3, 4]
    except (ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--stage", choices=["train", "score"], help=argparse.SUPPRESS)
    parser.add_argument("--trial", type=int, choices=[8, 9], help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.drive, args.data = args.drive.resolve(), args.data.resolve()
    package = args.drive / "mini-project-nav"
    runs = args.drive / "runs"
    # The ZIP holds the modified trainer and sampler; the simulator and checkpoints live on Drive.
    sys.path.insert(1, str(package / "code"))
    if args.stage:
        if args.trial is None:
            parser.error("--stage requires --trial")
        folder = runs / FOLDERS[args.trial]
        if args.stage == "train":
            train(args, folder, runs / "decoder_head_turn25" / "best.pt")
        else:
            score(package, folder)
        return

    dev = json.loads((package / "evaluation-scenes" / "dev.json").read_text())
    expected = {(scene, ep["route_id"]) for scene, spec in dev["scenes"].items() for ep in spec["episodes"]}
    winner = 6
    best_s, best_c = count_routes(runs / FOLDERS[winner] / "results.json", expected)
    print(f"Run 6: {best_s}/53 successes, {best_c} collision routes. Target: {TARGET}/53.", flush=True)
    # Separate processes release training GPU memory before the official renderer starts.
    command = [sys.executable, "-u", sys.argv[0], "--drive", str(args.drive), "--data", str(args.data)]
    for trial in (8, 9):
        folder = runs / FOLDERS[trial]
        results = folder / "results.json"
        if not (results.is_file() and (folder / "submission.onnx").is_file()):
            if not training_complete(folder):
                subprocess.run([*command, "--stage", "train", "--trial", str(trial)], check=True)
            subprocess.run([*command, "--stage", "score", "--trial", str(trial)], check=True)
            pending = folder / "results.pending.json"
            count_routes(pending, expected)
            pending.replace(results)
        s, c = count_routes(results, expected)
        print(f"Run {trial}: {s}/53 successes ({100*s/53:.2f}%), {c} collision routes.", flush=True)
        if (s, -c) > (best_s, -best_c):
            winner, best_s, best_c = trial, s, c
        if best_s >= TARGET:
            break
    print(f"Best model: run {winner}, {best_s}/53 successes, {best_c} collision routes.")
    print("Best ONNX:", runs / FOLDERS[winner] / "submission.onnx")
    if best_s >= TARGET:
        print("75% dev target reached.")
    else:
        print(f"{TARGET-best_s} additional successful routes needed for 75%.")


if __name__ == "__main__":
    main()
