"""Rebuild the report's result tables from the saved evaluator output.

    python tools/summarize_results.py

Reads results/baseline.json and results/runs/<run>/results.json, the files that the
course's evaluate.py wrote for each model on the 53-route development benchmark, and
prints the success and collision counts for every run and the per-scene outcomes of
the final model (Run 15). Uses only the Python standard library.
"""
import collections
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Report row, description, results file relative to results/.
RUNS = [
    ("Base", "Original ViNT", "baseline.json"),
    ("1", "Waypoint head only", "runs/head_only/results.json"),
    ("2", "Decoder and waypoint head", "runs/decoder_head/results.json"),
    ("3", "Double lateral loss weight", "runs/decoder_head_lat2/results.json"),
    ("4", "25% turn sampling", "runs/decoder_head_turn25/results.json"),
    ("5", "40% turn sampling", "runs/decoder_head_turn40/results.json"),
    ("6", "Add robot-frame goal coordinates", "runs/decoder_head_turn25_goalxy/results.json"),
    ("7", "1% straight samples with offset goal", "runs/decoder_head_turn25_goalxy_straight1/results.json"),
    ("8", "Sample goals up to 32 steps ahead", "runs/decoder_head_goalxy_goal32/results.json"),
    ("9", "Add recovery yaw augmentation", "runs/decoder_head_goalxy_goal32_yaw12/results.json"),
    ("10", "Spatial waypoint correction head", "runs/decoder_head_goalxy_spatial/results.json"),
    ("11", "Earlier spatial features", "runs/decoder_head_goalxy_spatial_early/results.json"),
    ("12", "Sidewalk-only surface planner", "runs/decoder_head_goalxy_sidewalk_mask/results.json"),
    ("13", "Road and sidewalk surface planner", "runs/decoder_head_goalxy_road_sidewalk/results.json"),
    ("14", "Rank arcs by goal direction", "runs/decoder_head_goalxy_pavement_goal/results.json"),
    ("15", "Tight-turn recovery (final)", "runs/decoder_head_goalxy_turn_recovery/results.json"),
    ("16", "Two-frame turn clearance", "runs/decoder_head_goalxy_turn_clearance/results.json"),
    ("17", "Selective turn clearance", "runs/decoder_head_goalxy_selective_clearance/results.json"),
]
FINAL = "runs/decoder_head_goalxy_turn_recovery/results.json"


def episodes(relative):
    with open(RESULTS / relative) as f:
        return json.load(f)["episodes"]


def cell(count, total):
    return f"{count} ({100 * count / total:.2f}%)"


def main():
    print(f"{'Run':<5} {'Model or change':<38} {'Success':>13} {'Collision':>13}")
    for run, label, relative in RUNS:
        eps = episodes(relative)
        success = sum(e["success"] for e in eps)
        collision = sum(e["collisions"] > 0 for e in eps)  # a route counts once, however many contacts
        print(f"{run:<5} {label:<38} {cell(success, len(eps)):>13} {cell(collision, len(eps)):>13}")

    print(f"\nRun 15 outcomes by scene")
    print(f"{'Scene':<7} {'Goals / routes':>14} {'Collisions':>11} {'No progress':>12} {'Sidewalk exits':>15}")
    by_scene = collections.defaultdict(list)
    for e in episodes(FINAL):
        by_scene[e["scene"]].append(e)
    rows = list(by_scene.items()) + [("Total", [e for es in by_scene.values() for e in es])]
    for scene, eps in rows:
        reasons = collections.Counter(e["reason"] for e in eps)
        goals = f"{reasons['goal reached']} / {len(eps)}"
        print(f"{scene:<7} {goals:>14} {reasons['collision']:>11} "
              f"{reasons['no progress for 5 s']:>12} {reasons['left the sidewalk']:>15}")


if __name__ == "__main__":
    main()
