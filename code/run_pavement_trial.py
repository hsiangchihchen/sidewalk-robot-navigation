"""Check the frozen segmentation labels and score the fixed road-plus-sidewalk Run 13."""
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


def checked_pair(folder, inputs):
    """Reuse completed official results only when both files match the same experiment."""
    try:
        receipt = json.loads((folder / "verified_artifacts.json").read_text())
        return (isinstance(receipt, dict) and receipt.get("inputs") == inputs
                and receipt.get("model") == digest(folder / "submission.onnx")
                and receipt.get("results") == digest(folder / "results.json"))
    except (FileNotFoundError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    drive = args.drive.resolve()
    package = drive / "mini-project-nav"
    sys.path[1:1] = [str(package), str(package / "code")]
    runs = drive / "runs"
    run10 = runs / "decoder_head_goalxy_spatial"
    source = runs / "decoder_head_goalxy_sidewalk_mask" / "submission.onnx"
    folder = runs / "decoder_head_goalxy_road_sidewalk"
    folder.mkdir(parents=True, exist_ok=True)

    if args.probe:
        from road_sidewalk_graph import load_probabilities
        from road_sidewalk_probe import run_probe
        table = run_probe(load_probabilities(source), drive, package)
        with TemporaryDirectory(dir=folder) as temp:
            csv = Path(temp) / "semantic_probe.csv"
            table.to_csv(csv, index=False)
            csv.replace(folder / csv.name)
        return

    manifest = package / "evaluation-scenes" / "dev.json"
    scenes = json.loads(manifest.read_text())["scenes"]
    routes = {(sid, ep["route_id"]) for sid, scene in scenes.items() for ep in scene["episodes"]}
    baseline = run10 / "results.json"
    base_wins, base_hits = count_routes(baseline, routes)
    print(f"Run 10: {base_wins}/53 successes, {base_hits} collision routes. Target: {TARGET}/53.", flush=True)
    entry = Path(sys.argv[0]).resolve()
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    # Release the diagnostic renderer's scenes and memory before the official evaluator starts.
    probe = subprocess.run([sys.executable, "-u", entry, "--drive", drive, "--probe"], env=env)
    if probe.returncode:
        print("The semantic probe did not finish. Continuing with the fixed candidate's official score.", flush=True)

    script_mode = entry.suffix == ".py"
    code = ([entry, entry.with_name("road_sidewalk_graph.py"), entry.with_name("run_goal_trials.py")]
            if script_mode else [entry])
    official = [manifest, package / "evaluate.py", package / "check_submission.py",
                package / "code" / "policy.py", package / "code" / "onnx_policy.py",
                *sorted((package / "sim").glob("*.py"))]
    inputs = {"source_model": digest(source), "program": [digest(p) for p in code],
              "evaluator": [digest(p) for p in official]}
    model = folder / "submission.onnx"
    results = folder / "results.json"
    with TemporaryDirectory(prefix=".pending-", dir=folder) as temporary:
        pending = Path(temporary)
        name = "SEGFORMER_LICENSE.txt"
        if script_mode:
            terms = entry.with_name(name).read_bytes()
        else:
            with ZipFile(entry) as archive:
                terms = archive.read(name)
        (pending / name).write_bytes(terms)
        (pending / name).replace(folder / name)
        if checked_pair(folder, inputs):
            print("Using the verified Run 13 model and official results.", flush=True)
        else:
            from road_sidewalk_graph import write_candidate
            candidate = pending / model.name
            report = pending / results.name
            print("Scoring fixed Run 13 with road plus sidewalk probability on all 53 routes.", flush=True)
            write_candidate(source, candidate)
            subprocess.run([sys.executable, "-u", "check_submission.py", candidate],
                           cwd=package, env=env, check=True)
            subprocess.run([sys.executable, "-u", "evaluate.py", "--policy", "code/onnx_policy.py",
                            "--onnx", candidate, "--benchmark", "dev", "--device", "auto", "--out", report],
                           cwd=package, env=env, check=True)
            count_routes(report, routes)
            receipt = pending / "verified_artifacts.json"
            receipt.write_text(json.dumps({"inputs": inputs, "model": digest(candidate), "results": digest(report)}))
            candidate.replace(model)
            report.replace(results)
            receipt.replace(folder / receipt.name)

    wins, hits = count_routes(results, routes)
    old = json.loads(baseline.read_text())["episodes"]
    new = json.loads(results.read_text())["episodes"]
    solved = {(e["scene"], e["route"]) for e in new if e["success"]}
    prior = {(e["scene"], e["route"]) for e in old if e["success"]}
    collisions = {(e["scene"], e["route"]) for e in old if e["collisions"] > 0}
    print(f"Run 13: {wins}/53 successes ({wins / 53:.2%}), {hits} collision routes.")
    print(f"Run 13 minus run 10: {wins-base_wins:+d} successful routes, {hits-base_hits:+d} collision routes.")
    print(f"New successes: {len(solved-prior)}. Lost successes: {len(prior-solved)}.")
    print(f"Run 10 collision routes now successful: {len(collisions & solved)}/{base_hits}.")
    better = (wins, -hits) > (base_wins, -base_hits)
    winner, score, path = (13, wins, model) if better else (10, base_wins, run10 / "submission.onnx")
    print("Official results:", results)
    print(f"Best model: run {winner}. Best ONNX: {path}")
    print("75% dev target reached." if score >= TARGET else f"{TARGET-score} additional successful routes needed for 75%.")


if __name__ == "__main__":
    main()
