"""Test goal-directed steering on well-supported pavement arcs against Run 13."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from run_goal_trials import TARGET, count_routes
from run_sidewalk_trial import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    args = parser.parse_args()
    drive = args.drive.resolve()
    package = drive / "mini-project-nav"
    sys.path[1:1] = [str(package), str(package / "code")]
    parent = drive / "runs" / "decoder_head_goalxy_road_sidewalk"
    trial = drive / "runs" / "decoder_head_goalxy_pavement_goal"
    trial.mkdir(parents=True, exist_ok=True)

    manifest = package / "evaluation-scenes" / "dev.json"
    scenes = json.loads(manifest.read_text())["scenes"]
    routes = {(sid, e["route_id"]) for sid, scene in scenes.items() for e in scene["episodes"]}
    old_report = parent / "results.json"
    previous, old_hits = count_routes(old_report, routes)
    print(f"Run 13: {previous}/53 successes, {old_hits} collision routes. Target: {TARGET}/53.", flush=True)

    entry = Path(sys.argv[0]).resolve()
    source = parent / "submission.onnx"
    candidate = trial / "submission.onnx"
    report = trial / "results.json"
    receipt = trial / "verified_artifacts.json"
    zipped = entry.suffix != ".py"
    export_code = [entry] if zipped else [entry, *(entry.with_name(n) for n in
                  ("goal_pavement_graph.py", "goal_pavement_planner.py", "sidewalk_planner.py"))]
    evaluator = [manifest, package / "check_submission.py", package / "evaluate.py",
                 package / "code" / "policy.py", package / "code" / "onnx_policy.py",
                 *sorted((package / "sim").glob("*.py"))]
    identity = {"parent": digest(source), "code": [digest(p) for p in export_code],
                "evaluation": [digest(p) for p in evaluator]}
    try:
        saved = json.loads(receipt.read_text())
    except (FileNotFoundError, ValueError):
        saved = {}
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    with TemporaryDirectory(dir=trial, prefix=".pending-") as temp:
        tmp = Path(temp)
        name = "SEGFORMER_LICENSE.txt"
        if zipped:
            with ZipFile(entry) as archive:
                terms = archive.read(name)
        else:
            terms = entry.with_name(name).read_bytes()
        (tmp / name).write_bytes(terms)
        (tmp / name).replace(trial / name)
        if (not isinstance(saved, dict) or saved.get("inputs") != identity or not candidate.is_file()
                or saved.get("model") != digest(candidate)):
            from goal_pavement_graph import write_candidate
            new = tmp / candidate.name
            print("Adding goal-directed arc selection to the saved Run 13 model.", flush=True)
            write_candidate(source, new)
            subprocess.run([sys.executable, "-u", "check_submission.py", new], cwd=package, env=env, check=True)
            saved = {"inputs": identity, "model": digest(new)}
            new.replace(candidate)
            (tmp / receipt.name).write_text(json.dumps(saved))
            (tmp / receipt.name).replace(receipt)
        if not report.is_file() or saved.get("results") != digest(report):
            new = tmp / report.name
            subprocess.run([sys.executable, "-u", "evaluate.py", "--policy", "code/onnx_policy.py",
                            "--onnx", candidate, "--benchmark", "dev", "--device", "auto", "--out", new],
                           cwd=package, env=env, check=True)
            count_routes(new, routes)
            saved["results"] = digest(new)
            new.replace(report)
            (tmp / receipt.name).write_text(json.dumps(saved))
            (tmp / receipt.name).replace(receipt)

    wins, hits = count_routes(report, routes)
    old = {(r["scene"], r["route"]): r for r in json.loads(old_report.read_text())["episodes"]}
    solved = {(r["scene"], r["route"]) for r in json.loads(report.read_text())["episodes"] if r["success"]}
    prior = {k for k, r in old.items() if r["success"]}
    stalled = {k for k, r in old.items() if r["reason"].startswith("no progress")}
    better = (wins, -hits) > (previous, -old_hits)
    best = trial if better else parent
    print(f"Run 14: {wins}/53 successes ({wins / 53:.2%}), {hits} collision routes.")
    print(f"New successes: {len(solved - prior)}. Lost successes: {len(prior - solved)}.")
    print(f"Run 13 no-progress routes now successful: {len(stalled & solved)}/{len(stalled)}.")
    print("Official results:", report)
    print(f"Best model: run {14 if better else 13}. Best ONNX: {best / 'submission.onnx'}", flush=True)
    gap = TARGET - max(previous, wins)
    if gap <= 0:
        print("75% dev target reached.")
        return
    print(f"{gap} additional successful routes needed for 75%.", flush=True)
    print("Tracing the final five seconds on the best model's no-progress routes.", flush=True)
    try:
        from trace_pavement_progress import run_trace
        run_trace(drive, best)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"The official score is saved. The follow-up trace could not finish: {exc}", flush=True)


if __name__ == "__main__":
    main()
