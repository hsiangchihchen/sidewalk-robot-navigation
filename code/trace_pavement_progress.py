"""Replay a saved model's no-progress episodes and measure its last five seconds."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def summarize_episode(ep, commands, saved):
    from sim.episode import FREEZE_WINDOW, wrap

    time = np.asarray(ep._times)
    progress = np.asarray(ep._progress)
    trace = np.asarray(ep.trace)
    xy, yaw = trace[:, :2], trace[:, 2]
    goal_vector = ep.goal - xy
    goal_m = np.linalg.norm(goal_vector, axis=1)
    goal_bearing = np.degrees(wrap(np.arctan2(goal_vector[:, 1], goal_vector[:, 0]) - yaw))
    path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    heading_change = np.degrees(wrap(np.diff(yaw)))

    # Use the simulator's bisect-left convention for the exact freeze window.
    start = np.searchsorted(time, time[-1] - FREEZE_WINDOW)
    peak = int(np.argmax(progress))  # first instant attaining the final maximum
    prior = np.searchsorted(time, max(time[peak] - 1., 0.))

    def route_bearing(index):
        # Reference direction, used only for diagnosis after the episode has ended.
        station = min(progress[index] + 1.5, ep.route_len)
        point = np.array([np.interp(station, ep.cum, axis) for axis in ep.line.T])
        delta = point - xy[index]
        if np.linalg.norm(delta) < 1e-6:
            return np.nan
        return float(np.degrees(wrap(np.arctan2(delta[1], delta[0]) - yaw[index])))

    rows = []
    for index, speed, turn in commands:
        rows.append(dict(route=saved["route"], t_s=time[index], path_m=path[index],
                         max_route_progress_m=progress[index], goal_m=goal_m[index],
                         goal_bearing_deg=goal_bearing[index], cmd_m_s=speed,
                         cmd_yaw_deg_s=np.degrees(turn), in_last_5s=index >= start))
    result = ep.result()
    summary = dict(route=saved["route"], expected=saved["reason"], replay=result["reason"],
                   saved_s=saved["time"], end_s=result["time"], window_s=time[-1] - time[start],
                   path_5s_m=path[-1] - path[start], net_5s_m=np.linalg.norm(xy[-1] - xy[start]),
                   progress_5s_m=progress[-1] - progress[start],
                   goal_change_5s_m=goal_m[-1] - goal_m[start], end_goal_m=goal_m[-1],
                   closest_goal_m=goal_m.min(), yaw_net_5s_deg=heading_change[start:].sum(),
                   yaw_abs_5s_deg=np.abs(heading_change[start:]).sum(),
                   peak_s=time[peak], peak_route_remaining_m=ep.route_len - progress[peak],
                   prior_goal_bearing_deg=goal_bearing[prior], peak_goal_bearing_deg=goal_bearing[peak],
                   prior_route_bearing_deg=route_bearing(prior), peak_route_bearing_deg=route_bearing(peak),
                   end_goal_bearing_deg=goal_bearing[-1])
    return summary, rows


def run_trace(drive, folder=None):
    import pandas as pd

    drive = Path(drive).resolve()
    package = drive / "mini-project-nav"
    sys.path[:0] = [str(package), str(package / "code")]
    from sim.runner import Renderer, load_policy, run_episode
    from sim.scene import load_benchmark

    folder = Path(folder) if folder is not None else drive / "runs" / "decoder_head_goalxy_road_sidewalk"
    records = json.loads((folder / "results.json").read_text())["episodes"]
    selected = {(r["scene"], r["route"]): r for r in records if r["reason"].startswith("no progress")}
    if not selected:
        print("There are no saved no-progress episodes in", folder.name)
        return
    camera, scenes = load_benchmark(str(package))
    renderer = Renderer(camera, "auto")
    # The course's ONNX policy reads its path at construction time.
    previous_model = os.environ.get("SUBMISSION_ONNX")
    os.environ["SUBMISSION_ONNX"] = str(folder / "submission.onnx")
    try:
        policy = load_policy(str(package / "code" / "onnx_policy.py"))
    finally:
        if previous_model is None:
            os.environ.pop("SUBMISSION_ONNX", None)
        else:
            os.environ["SUBMISSION_ONNX"] = previous_model

    summaries, decisions = [], []
    for sid, scene in scenes.items():
        for spec in scene.episodes:
            saved = selected.pop((sid, spec["route_id"]), None)
            if saved is None:
                continue
            commands = []

            def on_step(ep, image):
                if image is not None:
                    # run_episode calls this after the first physics tick under the new command.
                    commands.append((len(ep.trace) - 2, *ep.command))

            _, ep = run_episode(renderer, scene, spec, policy, on_step=on_step)
            row, poses = summarize_episode(ep, commands, saved)
            summaries.append(row)
            decisions.extend(poses)
            print(f"{row['route']} | {row['replay']} at {row['end_s']:.2f} s", flush=True)
    if selected:
        raise ValueError(f"Saved no-progress routes missing from benchmark: {sorted(selected)}")
    table = pd.DataFrame(summaries)
    matches = (table.expected == table.replay) & (np.abs(table.saved_s - table.end_s) <= .03)
    print(f"\nMatches saved reason and time (within 0.03 s): {matches.sum()}/{len(table)}")
    print("Last five seconds. Positive goal change means the robot finished farther from the goal.")
    print(table[["route", "path_5s_m", "net_5s_m", "progress_5s_m", "goal_change_5s_m",
                 "end_goal_m", "yaw_net_5s_deg"]].round(2).to_string(index=False))
    print("\nFirst time at maximum route progress. Bearings are in degrees, positive left.")
    print(table[["route", "peak_s", "peak_route_remaining_m", "prior_goal_bearing_deg",
                 "peak_goal_bearing_deg", "peak_route_bearing_deg"]].round(2).to_string(index=False))
    with TemporaryDirectory(dir=folder) as temp:
        for name, data in [("no_progress_summary.csv", table),
                           ("no_progress_decisions.csv", pd.DataFrame(decisions))]:
            path = Path(temp) / name
            data.to_csv(path, index=False)
            path.replace(folder / name)
    print("Summary and 4 Hz decisions saved to", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True, type=Path)
    run_trace(parser.parse_args().drive)
