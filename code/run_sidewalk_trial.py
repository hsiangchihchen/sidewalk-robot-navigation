"""Export the frozen sidewalk-guided model and score run 12 on the official dev routes."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from run_goal_trials import TARGET, count_routes


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export(package, checkpoint, destination):
    import onnx
    import torch
    from export_onnx import export_module
    from sidewalk_model import build_model

    print("Building run 12 from", checkpoint, flush=True)
    model = build_model(checkpoint)
    # The frozen Transformer encoder's fused inference operator cannot be exported to ONNX.
    torch.backends.mha.set_fastpath_enabled(False)
    export_module(model, str(destination))

    # Verify that both camera streams and the numeric goal survived export as live inputs.
    graph = onnx.load(str(destination), load_external_data=False).graph
    live = {"waypoints"}
    for node in reversed(graph.node):
        if live.intersection(node.output):
            live.update(node.input)
    missing = {"images", "goal_image", "goal"} - live
    if missing:
        raise ValueError(f"Waypoints lost their dependency on {sorted(missing)}")
    subprocess.run([sys.executable, "-u", "check_submission.py", destination], cwd=package, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--export-to", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    drive = args.drive.resolve()
    package = drive / "mini-project-nav"
    control = drive / "runs" / "decoder_head_goalxy_spatial"
    checkpoint = control / "best.pt"
    folder = drive / "runs" / "decoder_head_goalxy_sidewalk_mask"
    sys.path.insert(1, str(package / "code"))
    if args.export_to:
        export(package, checkpoint, args.export_to.resolve())
        return

    manifest = json.loads((package / "evaluation-scenes" / "dev.json").read_text())
    routes = {(sid, ep["route_id"]) for sid, scene in manifest["scenes"].items() for ep in scene["episodes"]}
    base_results = control / "results.json"
    base_s, base_c = count_routes(base_results, routes)
    print(f"Run 10: {base_s}/53 successes, {base_c} collision routes. Target: {TARGET}/53.", flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    onnx = folder / "submission.onnx"
    results = folder / "results.json"
    receipt = folder / "verified_artifacts.json"
    entry = Path(sys.argv[0]).resolve()
    # Bind a cached result to the exact Colab ZIP, parent weights, exported ONNX and official JSON.
    sources = [entry] if entry.suffix != ".py" else [
        entry, *(entry.with_name(n) for n in ("sidewalk_model.py", "sidewalk_planner.py", "vint.py",
                                               "vint_net.py", "export_onnx.py", "run_goal_trials.py"))]
    inputs = {"code": [digest(src) for src in sources], "parent": digest(checkpoint)}
    try:
        saved = json.loads(receipt.read_text())
        if not isinstance(saved, dict):
            saved = {}
    except (FileNotFoundError, ValueError):
        saved = {}

    # Publish only verified files. An interrupted export or score can be retried in the same cell.
    with TemporaryDirectory(dir=folder, prefix=".pending-") as tmp:
        tmp = Path(tmp)
        # Keep the original SegFormer license beside the ONNX, including on cached runs.
        license_name = "SEGFORMER_LICENSE.txt"
        if entry.suffix == ".py":
            terms = Path(__file__).with_name(license_name).read_bytes()
        else:
            with ZipFile(entry) as archive:
                terms = archive.read(license_name)
        (tmp / license_name).write_bytes(terms)
        (tmp / license_name).replace(folder / license_name)
        pending_receipt = tmp / receipt.name
        if saved.get("inputs") != inputs or not onnx.is_file() or saved.get("onnx") != digest(onnx):
            candidate = tmp / onnx.name
            subprocess.run([sys.executable, "-u", entry, "--drive", drive, "--export-to", candidate], check=True)
            saved = {"inputs": inputs, "onnx": digest(candidate)}
            candidate.replace(onnx)
            pending_receipt.write_text(json.dumps(saved))
            pending_receipt.replace(receipt)
        if not results.is_file() or saved.get("results") != digest(results):
            pending = tmp / results.name
            subprocess.run(
                [sys.executable, "-u", "evaluate.py", "--policy", "code/onnx_policy.py",
                 "--onnx", onnx, "--benchmark", "dev", "--device", "cuda", "--out", pending],
                cwd=package, env={**os.environ, "OMP_NUM_THREADS": "2"}, check=True,
            )
            count_routes(pending, routes)
            saved["results"] = digest(pending)
            pending.replace(results)
            pending_receipt.write_text(json.dumps(saved))
            pending_receipt.replace(receipt)

    # Pair per-route outcomes with run 10 before counting recovered collisions and lost successes.
    n, c = count_routes(results, routes)
    base_rows = json.loads(base_results.read_text())["episodes"]
    new_rows = json.loads(results.read_text())["episodes"]
    wins = {(e["scene"], e["route"]) for e in new_rows if e["success"]}
    old_wins = {(e["scene"], e["route"]) for e in base_rows if e["success"]}
    old_hits = {(e["scene"], e["route"]) for e in base_rows if e["collisions"] > 0}
    print(f"Run 12: {n}/53 successes ({100*n/53:.2f}%), {c} collision routes.")
    print(f"Run 12 minus run 10: {n-base_s:+d} successful routes, {c-base_c:+d} collision routes.")
    print(f"Run 10 collision routes now successful: {len(wins & old_hits)}/{base_c}.")
    print(f"New successes: {len(wins-old_wins)}. Lost successes: {len(old_wins-wins)}.")
    better = (n, -c) > (base_s, -base_c)
    winner, best, path = (12, n, onnx) if better else (10, base_s, control / "submission.onnx")
    print("Official results:", results)
    print(f"Best model: run {winner}. Best ONNX: {path}")
    print("75% dev target reached." if best >= TARGET else f"{TARGET-best} additional successful routes needed for 75%.")


if __name__ == "__main__":
    main()
