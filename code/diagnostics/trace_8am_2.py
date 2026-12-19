"""Replay dev_8am_2 with the saved decoder_head ONNX and trace each steering decision."""
import csv
import math
import os
from pathlib import Path

import numpy as np

from sim.episode import MAX_STEER, MIN_STEERING_SPEED, PHYS_HZ, WHEEL_BASE, wrap
from sim.runner import Renderer, load_policy, run_episode
from sim.scene import load_benchmark


def route_bearing(episode, lookahead_m):
    """Measure the white route at the WP5 lookahead distance for comparison only."""
    # The callback runs after a physics tick. The preceding pose saw the policy image.
    x, y, yaw = episode.trace[-2]
    nearest = np.argmin(np.hypot(episode.line[:, 0] - x, episode.line[:, 1] - y))
    distance = episode.cum[nearest] + lookahead_m
    rx, ry = (np.interp(distance, episode.cum, axis) for axis in episode.line.T)
    return math.degrees(wrap(math.atan2(ry - y, rx - x) - yaw))


def main():
    # Use the same ONNX policy and route as the archived evaluation on Drive.
    root = Path(__file__).resolve().parent
    run_dir = root.parent / "runs" / "decoder_head"
    os.environ["SUBMISSION_ONNX"] = str(run_dir / "submission.onnx")
    policy = load_policy(root / "code" / "onnx_policy.py")
    camera, scenes = load_benchmark(root, "dev")
    scene = scenes["8am"]
    spec = next(item for item in scene.episodes if item["route_id"] == "dev_8am_2")
    rows = []

    def record(episode, image):
        # Each new camera image marks one 4 Hz decision. Read the actual ONNX output and PD command.
        wheel = math.degrees(episode.state.steer)
        if image is not None:
            points = policy.waypoints
            x5, y5 = points[-1]
            v, w = episode.command
            row = {"decision_s": round(episode.t - 1 / PHYS_HZ, 3)}
            for i, (forward, left) in enumerate(points, start=1):
                row[f"wp{i}_forward_m"] = float(forward)
                row[f"wp{i}_left_m"] = float(left)

            # Reconstruct the simulator's target from the command. At low speed it holds the wheel.
            target = episode.state.steer
            if abs(v) >= MIN_STEERING_SPEED:
                target = np.clip(math.atan(w * WHEEL_BASE / v), -MAX_STEER, MAX_STEER)
            row.update(route_ref_deg=route_bearing(episode, math.hypot(x5, y5)),
                       wp5_bearing_deg=math.degrees(math.atan2(y5, x5)),
                       speed_cmd_m_s=v, yaw_cmd_rad_s=w, steer_target_deg=math.degrees(target),
                       steer_video_deg=wheel)
            rows.append(row)

        # Keep both the first wheel angle shown in the video and the last angle under this command.
        rows[-1]["steer_end_deg"] = wheel

    result, _ = run_episode(Renderer(camera, "cuda"), scene, spec, policy, on_step=record)

    # Preserve the full-precision trace beside the model and show the steering chain in Colab.
    output = run_dir / "trace_8am_2.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(" t(s)   route°     WP5°   v(m/s)   yaw(rad/s)   target°    video°      end°   WP1..5 (forward,left m)")
    for row in rows:
        points = [(row[f"wp{i}_forward_m"], row[f"wp{i}_left_m"]) for i in range(1, 6)]
        pairs = " ".join(f"({x:.2f},{y:+.3f})" for x, y in points)
        print("{decision_s:5.2f} {route_ref_deg:8.2f} {wp5_bearing_deg:8.2f} {speed_cmd_m_s:8.3f} "
              "{yaw_cmd_rad_s:12.4f} {steer_target_deg:9.3f} {steer_video_deg:9.3f} {steer_end_deg:9.3f}".format(**row), pairs)
    print(f"{result['route']}: {result['reason']} at {result['time']:.2f} s, {result['path_length']:.2f} m")
    print(f"Saved all five waypoints and steering values for {len(rows)} decisions to {output}")


if __name__ == "__main__":
    main()
