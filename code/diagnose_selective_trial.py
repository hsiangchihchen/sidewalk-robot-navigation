"""Trace Run 17's controller choice on Run 15's collision routes."""
import argparse
import csv
import json
import sys
from copy import copy
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def held_outcome(episode, action):
    """Advance only a copy of the episode for one second at a constant command."""
    from sim.episode import PHYS_HZ

    branch = copy(episode)
    for name in ("state", "trace", "collision_points", "_times", "_progress"):
        setattr(branch, name, copy(getattr(episode, name)))
    for _ in range(PHYS_HZ):
        branch.step(*action)
        if branch.done:
            return branch.reason
    return "clear"


def different(action, baseline):
    return abs(action[0] - baseline[0]) >= 0.05 or abs(np.degrees(action[1] - baseline[1])) >= 1.0


def replay(renderer, scene, spec, probe, driven):
    from policy import PDController, stack_images
    from sim.episode import Episode, PHYS_HZ, POLICY_HZ
    from sim.runner import observe

    episode = Episode(scene, spec)
    goal_image = renderer.image(scene, *episode.goal_pose())
    frames, poses, rows = [], [], []
    controller = PDController()
    while not episode.done:
        obs = observe(renderer, scene, episode, frames, poses, goal_image)
        feed = {"images": stack_images(obs, probe.frames), "goal_image": obs.goal_image[None],
                "goal": np.array([obs.goal], np.float32)}
        wp15, wp16, wp17, metrics = probe.inspect(feed)
        # All three commands see the same driving history. Advance that history once.
        a15, a16 = copy(controller)(wp15), copy(controller)(wp16)
        a17 = a16 if metrics["gate"] else a15
        command = controller(wp17 if driven == 17 else wp16)
        proposal = different(a16, a15)
        hold15 = hold16 = ""
        if proposal:
            hold15 = held_outcome(episode, a15)
            hold16 = held_outcome(episode, a16)
        rows.append(dict(scene=scene.id, route=spec["route_id"], driven=driven, t=round(episode.t, 3),
                         risk15=metrics["risk15"], risk16=metrics["risk16"], gate=metrics["gate"],
                         proposal=proposal, changed=different(a17, a15),
                         max_wp_shift_m=float(np.linalg.norm(wp16 - wp15, axis=1).max()),
                         v15=a15[0], yaw15=a15[1], v16=a16[0], yaw16=a16[1],
                         v17=a17[0], yaw17=a17[1], hold15=hold15, hold16=hold16))
        for _ in range(PHYS_HZ // POLICY_HZ):
            episode.command = command
            episode.step(*command)
            if episode.done:
                break
    return rows, episode.result()


def summarize(rows, result, expected):
    proposed = [r for r in rows if r["proposal"]]
    rejected = [r for r in proposed if not r["gate"]]
    low = sum(r["risk15"] < np.float32(0.55) for r in rejected)
    improved = [r for r in proposed if r["hold15"] in ("collision", "left the sidewalk")
                and r["hold16"] in ("clear", "goal reached")]
    last_second = [r for r in rows if r["t"] >= result["time"] - 1.0 - 1e-6]
    return dict(route=result["route"], driven=rows[0]["driven"], reason=result["reason"],
                end_s=result["time"], expected_reason=expected["reason"], expected_s=expected["time"],
                matches=(result["reason"] == expected["reason"] and abs(result["time"] - expected["time"]) <= 0.030001),
                decisions=len(rows), proposals=len(proposed), gate_on=sum(r["gate"] for r in rows),
                changed=sum(r["changed"] for r in rows), changed_final_s=sum(r["changed"] for r in last_second),
                first_proposal_s=proposed[0]["t"] if proposed else "", rejected_low_risk=low,
                rejected_small_risk_drop=len(rejected) - low,
                clear_1s=len(improved), rejected_clear_1s=sum(not r["gate"] for r in improved))


def write_csv(path, rows):
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        with pending.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read_results(path, routes):
    episodes = json.loads(path.read_text())["episodes"]
    result = {(row["scene"], row["route"]): row for row in episodes}
    if len(episodes) != len(routes) or result.keys() != routes:
        raise ValueError(f"Route list disagrees with development manifest in {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True, type=Path)
    drive = parser.parse_args().drive.resolve()
    pkg = drive / "mini-project-nav"
    sys.path[1:1] = [str(pkg), str(pkg / "code")]
    from probe_selective import Probe
    from sim.runner import Renderer
    from sim.scene import load_benchmark

    run17 = drive / "runs" / "decoder_head_goalxy_selective_clearance"
    run16 = drive / "runs" / "decoder_head_goalxy_turn_clearance"
    camera, scenes = load_benchmark(str(pkg))
    routes = {(sid, s["route_id"]) for sid, scene in scenes.items() for s in scene.episodes}
    baseline = read_results(run17 / "run15_same_runtime.json", routes)
    results = {16: read_results(run16 / "results.json", routes), 17: read_results(run17 / "results.json", routes)}
    collision = {key for key, row in baseline.items() if row["reason"] == "collision"}
    if not collision:
        print("Run 15 had no collision routes on this runtime.")
        return
    renderer, probe = Renderer(camera, "auto"), Probe(run17 / "submission.onnx")
    print(f"Tracing {len(collision)} Run 15 collision routes. A changed command differs by at least "
          "0.05 m/s in speed or 1 degree/s in yaw rate.", flush=True)
    rows, summaries = [], []
    for sid, scene in scenes.items():
        for spec in scene.episodes:
            key = (sid, spec["route_id"])
            if key not in collision:
                continue
            # Also follow successful Run 16 alternatives to capture later decisions on their own trajectory.
            drivers = [17, 16] if results[16][key]["success"] and not results[17][key]["success"] else [17]
            for driven in drivers:
                trace, actual = replay(renderer, scene, spec, probe, driven)
                summary = summarize(trace, actual, results[driven][key])
                rows.extend(trace)
                summaries.append(summary)
                print(f"{key[1]} | Run {driven} drove | {actual['reason']} at {actual['time']:.2f}s | "
                      f"saved match={summary['matches']} | {summary['proposals']} proposed changes, "
                      f"{summary['changed']} selected, {summary['changed_final_s']} in final second | "
                      f"rejected for low risk={summary['rejected_low_risk']}, small risk drop={summary['rejected_small_risk_drop']} | "
                      f"rejected alternatives that stayed clear for 1 s when Run 15 hit/exited="
                      f"{summary['rejected_clear_1s']}/{summary['clear_1s']}", flush=True)

    for name, data in (("decisions", rows), ("summary", summaries)):
        path = run17 / f"selector_replay_{name}.csv"
        write_csv(path, data)
        print(path)
    verified = [s for s in summaries if s["driven"] == 17 and s["matches"]]
    print(f"Matched saved reason and time within 0.03 s on {len(verified)}/{len(collision)} Run 17 replays.")
    if verified:
        print(f"Among those {len(verified)} routes, Run 16 proposed a command change on "
              f"{sum(s['proposals'] > 0 for s in verified)}, Run 17 selected one on "
              f"{sum(s['changed'] > 0 for s in verified)}, and a rejected alternative stayed clear for "
              f"one second while Run 15 hit/exited on {sum(s['rejected_clear_1s'] > 0 for s in verified)}.")


if __name__ == "__main__":
    main()
