"""Compare Run 17 and Run 15 on the 53 official development routes."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile

from run_clearance_trial import outcomes
from run_goal_trials import count_routes
from run_sidewalk_trial import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True, type=Path)
    parser.add_argument("--saved-baseline", action="store_true",
                        help="Compare with the existing Run 15 results instead of replaying Run 15 on this runtime.")
    args = parser.parse_args()
    drive = args.drive.resolve()
    pkg = drive / "mini-project-nav"
    runs = drive / "runs"
    control = runs / "decoder_head_goalxy_turn_recovery"
    previous = runs / "decoder_head_goalxy_turn_clearance"
    trial = runs / "decoder_head_goalxy_selective_clearance"
    trial.mkdir(parents=True, exist_ok=True)
    manifest = pkg / "evaluation-scenes" / "dev.json"
    scenes = json.loads(manifest.read_text())["scenes"]
    routes = {(s, ep["route_id"]) for s, spec in scenes.items() for ep in spec["episodes"]}
    old_report = control / "results.json"
    prior_report = previous / "results.json"
    old_n, old_c = count_routes(old_report, routes)
    count_routes(prior_report, routes)
    print(f"Saved Run 15: {old_n}/53 successes ({old_n/53:.2%}), {old_c} collision routes.", flush=True)

    import onnxruntime
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Camera renderer: {hardware}. Official ONNX policy: CPUExecutionProvider.", flush=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    evaluator = [manifest, pkg / "evaluate.py", pkg / "code" / "policy.py", pkg / "code" / "onnx_policy.py",
                 *sorted((pkg / "sim").glob("*.py"))]
    runtime = [hardware, str(torch.__version__), onnxruntime.__version__, [digest(p) for p in evaluator]]
    entry = Path(sys.argv[0]).resolve()
    archive = is_zipfile(entry)
    sources = [entry] if archive else [entry, *entry.parent.glob("selective*.py"),
                                      entry.with_name("run_clearance_trial.py"), entry.with_name("run_goal_trials.py"),
                                      entry.with_name("run_sidewalk_trial.py")]
    parent = previous / "submission.onnx"
    model = trial / "submission.onnx"
    with TemporaryDirectory(dir=trial, prefix=".pending-") as folder:
        tmp = Path(folder)

        def stage(target, inputs, produce):
            receipt = target.with_suffix(target.suffix + ".receipt.json")
            try:
                cached = json.loads(receipt.read_text())
            except (FileNotFoundError, ValueError):
                cached = {}
            if (isinstance(cached, dict) and cached.get("inputs") == inputs and target.is_file()
                    and digest(target) == cached.get("sha256")):
                print(f"Reusing {target.name}.", flush=True)
                return
            pending = tmp / target.name
            produce(pending)
            digest_out = digest(pending)
            stamp = tmp / receipt.name
            stamp.write_text(json.dumps(dict(inputs=inputs, sha256=digest_out), indent=1))
            pending.replace(target)
            stamp.replace(receipt)

        def build(pending):
            from selective_graph import write_candidate

            write_candidate(parent, pending)
            subprocess.run([sys.executable, "-u", "check_submission.py", pending], cwd=pkg, env=env, check=True)

        license_name = "SEGFORMER_LICENSE.txt"
        if archive:
            with ZipFile(entry) as z:
                terms = z.read(license_name)
        else:
            terms = entry.with_name(license_name).read_bytes()
        (tmp / license_name).write_bytes(terms)
        (tmp / license_name).replace(trial / license_name)
        stage(model, [digest(parent), digest(control / "submission.onnx"), [digest(p) for p in sorted(sources)], digest(pkg / "check_submission.py"),
                      [digest(p) for p in evaluator[2:4]], str(torch.__version__), onnxruntime.__version__], build)

        def score(onnx, target):
            def evaluate(pending):
                print(f"Scoring {onnx.parent.name} on all 53 routes.", flush=True)
                subprocess.run([sys.executable, "-u", "evaluate.py", "--policy", "code/onnx_policy.py",
                                "--onnx", onnx, "--benchmark", "dev", "--device", device, "--out", pending],
                               cwd=pkg, env=env, check=True)
                count_routes(pending, routes)

            stage(target, [digest(onnx), runtime], evaluate)

        report = trial / "results.json"
        score(model, report)
        baseline = old_report
        if not args.saved_baseline:
            baseline = trial / "run15_same_runtime.json"
            score(control / "submission.onnx", baseline)

    reference_n, reference_c = count_routes(baseline, routes)
    n, c = count_routes(report, routes)
    baseline_kind = "saved" if args.saved_baseline else "same runtime"
    print(f"Run 15 ({baseline_kind}): {reference_n}/53 successes ({reference_n/53:.2%}), {reference_c} collision routes.")
    print(f"Run 17: {n}/53 successes ({n/53:.2%}), {c} collision routes.")
    print(f"Run 17 minus Run 15: {n-reference_n:+d} successful routes, {c-reference_c:+d} collision routes.")
    successes, _ = outcomes(report)
    baseline_successes, _ = outcomes(baseline)
    old_successes, _ = outcomes(old_report)
    previous_successes, _ = outcomes(prior_report)
    for label, keys in (("New successes", successes - baseline_successes),
                        ("Lost successes", baseline_successes - successes)):
        print(f"{label}: {len(keys)} ({', '.join(r for _, r in sorted(keys)) or 'none'}).")
    gained = previous_successes - old_successes
    lost = old_successes - previous_successes
    print(f"Run 16's new successes retained: {len(successes & gained)}/{len(gained)}.")
    print(f"Run 16's lost successes recovered: {len(successes & lost)}/{len(lost)}.")
    better = (n, -c) > (reference_n, -reference_c)
    print("Official Run 17 results:", report)
    print(f"Best model ({baseline_kind} comparison): Run {17 if better else 15}. "
          f"Best ONNX: {model if better else control / 'submission.onnx'}")


if __name__ == "__main__":
    main()
