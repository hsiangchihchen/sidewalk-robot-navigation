"""Screen Run 15 on Run 13's stalled routes and score it on the full dev benchmark."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from run_goal_trials import TARGET, count_routes
from run_sidewalk_trial import digest


def route_key(row):
    return row["scene"], row["route"]


def screen_routes(package, model, stalled, destination):
    from sim.runner import Renderer, load_policy, run_episode
    from sim.scene import load_benchmark

    os.environ["SUBMISSION_ONNX"] = str(model)
    camera, scenes = load_benchmark(str(package), "dev")
    renderer = Renderer(camera, "auto")
    policy = load_policy(str(package / "code" / "onnx_policy.py"))
    rows = []
    for scene_id, scene in scenes.items():
        for index, spec in enumerate(scene.episodes):
            if (scene_id, spec["route_id"]) in stalled:
                result, _ = run_episode(renderer, scene, spec, policy)
                result["episode"] = index
                rows.append(result)
                print(f"{result['route']} | {result['reason']} at {result['time']:.2f} s", flush=True)
    if len(rows) != len(stalled) or {route_key(r) for r in rows} != stalled:
        raise ValueError("The screen did not cover each of Run 13's no-progress routes exactly once.")
    destination.write_text(json.dumps({"episodes": rows}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Run all 53 routes even if the screen has no wins.")
    parser.add_argument("--screen-to", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    drive = args.drive.resolve()
    package = drive / "mini-project-nav"
    sys.path[1:1] = [str(package), str(package / "code")]
    parent = drive / "runs" / "decoder_head_goalxy_road_sidewalk"
    trial = drive / "runs" / "decoder_head_goalxy_turn_recovery"
    trial.mkdir(parents=True, exist_ok=True)
    source = parent / "submission.onnx"
    model = trial / "checked.onnx"
    submission = trial / "submission.onnx"
    screen = trial / "no_progress_screen.json"
    report = trial / "results.json"
    manifest = package / "evaluation-scenes" / "dev.json"
    scenes = json.loads(manifest.read_text())["scenes"]
    routes = {(sid, e["route_id"]) for sid, scene in scenes.items() for e in scene["episodes"]}
    prior_report = parent / "results.json"
    previous, old_hits = count_routes(prior_report, routes)
    old = json.loads(prior_report.read_text())["episodes"]
    stalled = {route_key(r) for r in old if r["reason"].startswith("no progress")}
    if args.screen_to:
        screen_routes(package, model, stalled, args.screen_to.resolve())
        return
    print(f"Run 13: {previous}/53 successes ({previous/53:.2%}), {old_hits} collision routes. "
          f"Target: {TARGET}/53.", flush=True)

    entry = Path(sys.argv[0]).resolve()
    sources = [entry]
    if entry.suffix == ".py":
        sources += [entry.with_name(name) for name in ("turn_recovery_graph.py", "turn_recovery_planner.py",
                   "goal_pavement_graph.py", "run_goal_trials.py", "run_sidewalk_trial.py")]
    official = [manifest, package / "evaluate.py", package / "code" / "policy.py",
                package / "code" / "onnx_policy.py", *sorted((package / "sim").glob("*.py"))]
    code = [digest(path) for path in sources]
    build_inputs = [digest(source), code, digest(package / "check_submission.py"),
                    digest(package / "code" / "onnx_policy.py"), digest(package / "code" / "policy.py")]
    evaluation = [digest(path) for path in official]
    receipt = trial / "verified_artifacts.json"
    try:
        saved = json.loads(receipt.read_text())
        if not isinstance(saved, dict):
            saved = {}
    except (FileNotFoundError, ValueError):
        saved = {}
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    with TemporaryDirectory(dir=trial, prefix=".pending-") as temp:
        tmp = Path(temp)

        def record(stage, inputs, output):
            saved[stage] = {"inputs": inputs, "sha256": digest(output)}
            (tmp / receipt.name).write_text(json.dumps(saved, indent=1))
            (tmp / receipt.name).replace(receipt)

        def cached(stage, inputs, output):
            stamp = saved.get(stage)
            return (isinstance(stamp, dict) and stamp.get("inputs") == inputs and output.is_file()
                    and stamp.get("sha256") == digest(output))

        license_name = "SEGFORMER_LICENSE.txt"
        if entry.suffix == ".py":
            terms = entry.with_name(license_name).read_bytes()
        else:
            with ZipFile(entry) as archive:
                terms = archive.read(license_name)
        (tmp / license_name).write_bytes(terms)
        (tmp / license_name).replace(trial / license_name)

        if not cached("check", build_inputs, model):
            from turn_recovery_graph import write_candidate
            pending = tmp / model.name
            write_candidate(source, pending)
            subprocess.run([sys.executable, "-u", "check_submission.py", pending], cwd=package, env=env, check=True)
            pending.replace(model)
            record("check", build_inputs, model)

        score_inputs = [saved["check"]["sha256"], evaluation]
        screen_inputs = [score_inputs, code, sorted([scene, route] for scene, route in stalled)]
        if not cached("screen", screen_inputs, screen):
            pending = tmp / screen.name
            print(f"Screening {len(stalled)} Run 13 no-progress routes.", flush=True)
            subprocess.run([sys.executable, "-u", entry, "--drive", drive, "--screen-to", pending],
                           cwd=package, env=env, check=True)
            pending.replace(screen)
            record("screen", screen_inputs, screen)

        screened = json.loads(screen.read_text())["episodes"]
        rescued = sum(row["success"] for row in screened)
        print(f"Screen: {rescued}/{len(screened)} Run 13 no-progress routes now successful.", flush=True)
        scored = cached("full", score_inputs, report)
        if not scored and not rescued and not args.full:
            print("No full Run 15 score for this candidate. Use --full to evaluate all 53 routes.")
            print(f"Best verified model: Run 13 at {previous}/53. Best ONNX: {source}")
            print(f"{max(0, TARGET-previous)} additional successful routes needed for 75%.")
            return

        if not scored:
            pending = tmp / report.name
            subprocess.run([sys.executable, "-u", "evaluate.py", "--policy", "code/onnx_policy.py",
                            "--onnx", model, "--benchmark", "dev", "--device", "auto", "--out", pending],
                           cwd=package, env=env, check=True)
            count_routes(pending, routes)
            pending.replace(report)
            record("full", score_inputs, report)
        if not submission.is_file() or digest(submission) != saved["check"]["sha256"]:
            shutil.copyfile(model, tmp / submission.name)
            (tmp / submission.name).replace(submission)

    wins, hits = count_routes(report, routes)
    solved = {route_key(r) for r in json.loads(report.read_text())["episodes"] if r["success"]}
    prior = {route_key(r) for r in old if r["success"]}
    print(f"Run 15: {wins}/53 successes ({wins/53:.2%}), {hits} collision routes.")
    print(f"Run 15 minus Run 13: {wins-previous:+d} successful routes, {hits-old_hits:+d} collision routes.")
    print(f"New successes: {len(solved-prior)}. Lost successes: {len(prior-solved)}.")
    print(f"Run 13 no-progress routes now successful in full evaluation: {len(stalled & solved)}/{len(stalled)}.")
    print("Official results:", report)
    better = (wins, -hits) > (previous, -old_hits)
    print(f"Best model: Run {15 if better else 13}. Best ONNX: {submission if better else source}")
    gap = TARGET - max(previous, wins)
    print("75% dev target reached." if gap <= 0 else f"{gap} additional successful routes needed for 75%.")


if __name__ == "__main__":
    main()
