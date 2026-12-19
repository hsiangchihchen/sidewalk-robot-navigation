"""Compare Run 16 with Run 15 on all 53 official development routes."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from run_goal_trials import count_routes
from run_sidewalk_trial import digest


def outcomes(path):
    rows = json.loads(path.read_text())["episodes"]
    successes = {(r["scene"], r["route"]) for r in rows if r["success"]}
    collisions = {(r["scene"], r["route"]) for r in rows if r["collisions"] > 0}
    return successes, collisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True, type=Path)
    drive = parser.parse_args().drive.resolve()
    package = drive / "mini-project-nav"
    sys.path[1:1] = [str(package), str(package / "code")]
    runs = drive / "runs"
    run13 = runs / "decoder_head_goalxy_road_sidewalk"
    run15 = runs / "decoder_head_goalxy_turn_recovery"
    run16 = runs / "decoder_head_goalxy_turn_clearance"
    run16.mkdir(parents=True, exist_ok=True)
    source = run13 / "submission.onnx"
    reference = run15 / "submission.onnx"
    baseline = run15 / "results.json"
    checked = run16 / "checked.onnx"
    submission = run16 / "submission.onnx"
    report = run16 / "results.json"
    receipt = run16 / "verified_artifacts.json"
    manifest = package / "evaluation-scenes" / "dev.json"
    scenes = json.loads(manifest.read_text())["scenes"]
    routes = {(scene, e["route_id"]) for scene, spec in scenes.items() for e in spec["episodes"]}
    old_wins, old_hits = count_routes(baseline, routes)
    print(f"Run 15: {old_wins}/53 successes ({old_wins/53:.2%}), {old_hits} collision routes.", flush=True)

    import onnxruntime
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Camera renderer: {hardware}. Official ONNX policy: CPUExecutionProvider.", flush=True)
    entry = Path(sys.argv[0]).resolve()
    sources = [entry]
    if entry.suffix == ".py":
        sources += [entry.with_name(name) for name in ("clearance_graph.py", "clearance_planner.py", "ground_motion.py",
                   "goal_pavement_graph.py", "turn_recovery_planner.py", "run_goal_trials.py", "run_sidewalk_trial.py")]
    adapter = [package / "code" / "onnx_policy.py", package / "code" / "policy.py"]
    build_inputs = [digest(source), [digest(p) for p in sources], digest(package / "check_submission.py"),
                    [digest(p) for p in adapter]]
    evaluation = [manifest, package / "evaluate.py", *adapter, *sorted((package / "sim").glob("*.py"))]
    evaluation_inputs = [[digest(p) for p in evaluation], hardware, str(torch.__version__), onnxruntime.__version__]
    try:
        saved = json.loads(receipt.read_text())
        if not isinstance(saved, dict):
            saved = {}
    except (FileNotFoundError, ValueError):
        saved = {}
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    with TemporaryDirectory(dir=run16, prefix=".pending-") as folder:
        tmp = Path(folder)

        def save_receipt():
            (tmp / receipt.name).write_text(json.dumps(saved, indent=1))
            (tmp / receipt.name).replace(receipt)

        license_name = "SEGFORMER_LICENSE.txt"
        if entry.suffix == ".py":
            license_bytes = entry.with_name(license_name).read_bytes()
        else:
            with ZipFile(entry) as archive:
                license_bytes = archive.read(license_name)
        (tmp / license_name).write_bytes(license_bytes)
        (tmp / license_name).replace(run16 / license_name)

        if saved.get("build") != build_inputs or not checked.is_file() or saved.get("model") != digest(checked):
            from clearance_graph import write_candidate

            pending = tmp / checked.name
            write_candidate(source, pending)
            subprocess.run([sys.executable, "-u", "check_submission.py", pending], cwd=package, env=env, check=True)
            saved = {"build": build_inputs, "model": digest(pending)}
            pending.replace(checked)
            save_receipt()

        score_inputs = [saved["model"], evaluation_inputs]
        if saved.get("scored") != score_inputs or not report.is_file() or saved.get("results") != digest(report):
            print("Scoring Run 16 on all 53 routes with the official evaluator.", flush=True)
            pending = tmp / report.name
            subprocess.run([sys.executable, "-u", "evaluate.py", "--policy", "code/onnx_policy.py",
                            "--onnx", checked, "--benchmark", "dev", "--device", device, "--out", pending],
                           cwd=package, env=env, check=True)
            count_routes(pending, routes)
            saved["results"] = digest(pending)
            saved["scored"] = score_inputs
            pending.replace(report)
            save_receipt()
        if not submission.is_file() or digest(submission) != saved["model"]:
            shutil.copyfile(checked, tmp / submission.name)
            (tmp / submission.name).replace(submission)

    wins, hits = count_routes(report, routes)
    old_successes, old_collisions = outcomes(baseline)
    successes, collisions = outcomes(report)
    added, lost = successes - old_successes, old_successes - successes
    print(f"Run 16: {wins}/53 successes ({wins/53:.2%}), {hits} collision routes.")
    print(f"Run 16 minus Run 15: {wins-old_wins:+d} successful routes, {hits-old_hits:+d} collision routes.")
    for label, keys in (("New successes", added), ("Lost successes", lost)):
        print(f"{label}: {len(keys)}" + (" (" + ", ".join(r for _, r in sorted(keys)) + ")" if keys else ""))
    print(f"Run 15 collision routes now successful: {len(successes & old_collisions)}/{len(old_collisions)}.")
    before = run13 / "results.json"
    if before.is_file():
        count_routes(before, routes)
        prior_successes, prior_collisions = outcomes(before)
        new_hits = old_collisions - prior_collisions
        rescues = old_successes - prior_successes
        print(f"Collisions introduced in Run 15: {len(new_hits & successes)}/{len(new_hits)} now successful; "
              f"{len(new_hits & collisions)} still collide.")
        print(f"Successes introduced in Run 15 retained: {len(rescues & successes)}/{len(rescues)}.")
    better = (wins, -hits) > (old_wins, -old_hits)
    print("Official Run 16 results:", report)
    print(f"Best model: Run {16 if better else 15}. Best ONNX: {submission if better else reference}")


if __name__ == "__main__":
    main()
