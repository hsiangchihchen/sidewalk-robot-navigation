"""Compare saved Run 10 and Run 12 actions on the same simulated poses."""
import argparse
import json
import sys
from copy import copy
from pathlib import Path

import numpy as np


def diagnostic_outputs(graph):
    """Locate the sidewalk image on the live path to the official waypoints output."""
    # ViNT also samples the image. Its alignment uses zero padding, while the planner uses border padding.
    live = {"waypoints"}
    masks = []
    for node in reversed(graph.node):
        if live.isdisjoint(node.output):
            continue
        if node.op_type == "GridSample" and any(a.name == "padding_mode" and a.s == b"border" for a in node.attribute):
            masks.append(node.input[0])
        live.update(node.input)
    if len(masks) != 1:
        raise ValueError("Cannot identify the unique live sidewalk probability map consumed by the planner.")
    return ["waypoints", masks[0]]


def probe_actions(ep, parent_action, mask_action):
    """Compare one-second constant commands from a shared pose using the official physics."""
    from sim.episode import PHYS_HZ

    outcomes = {}

    def held_outcome(action):
        key = tuple(map(float, action))
        if key in outcomes:
            return outcomes[key]
        # Share immutable route geometry and the scene's collider cache. Isolate all moving state.
        branch = copy(ep)
        branch.state = copy(ep.state)
        branch.trace = ep.trace.copy()
        branch.collision_points = ep.collision_points.copy()
        branch._times = ep._times.copy()
        branch._progress = ep._progress.copy()
        for _ in range(PHYS_HZ):
            branch.step(*key)
            if branch.done:
                break
        outcomes[key] = branch.reason if branch.done else "clear"
        return outcomes[key]

    parent = held_outcome(parent_action)
    mask = held_outcome(mask_action)
    alternative_clear = None
    if parent in ("collision", "left the sidewalk"):
        # Probe only until one yaw at the parent's speed is locally safe.
        rates = sorted((-0.65, -0.325, 0., 0.325, 0.65), key=lambda yaw: abs(yaw - parent_action[1]))
        alternative_clear = any(held_outcome((parent_action[0], yaw)) in ("clear", "goal reached")
                                for yaw in rates)
    return parent, mask, alternative_clear


class SavedModel:
    def __init__(self, path, read_mask=False):
        import onnxruntime as ort

        self.outputs = ["waypoints"]
        source = str(path)
        if read_mask:
            import onnx
            model = onnx.load(source)
            self.outputs = diagnostic_outputs(model.graph)
            model.graph.output.append(onnx.helper.make_tensor_value_info(
                self.outputs[1], onnx.TensorProto.FLOAT, [1, 1, 126, 224]))
            source = model.SerializeToString()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])
        self.frames = next(i.shape[1] for i in self.session.get_inputs() if i.name == "images")

    def predict(self, obs):
        from policy import stack_images
        inputs = {"images": stack_images(obs, self.frames), "goal_image": obs.goal_image[None],
                  "goal": np.array([obs.goal], dtype=np.float32)}
        return self.session.run(self.outputs, inputs)


def sample_route_pixels(ep, camera, mask):
    """Compare projected route points and off-sidewalk ground at the same route stations."""
    distances = ep._nearest + np.array([1.4, 2.0, 2.6, 3.3])
    distances = distances[distances <= ep.route_len]
    if not len(distances):
        return np.nan, np.nan
    scene, state = ep.scene, ep.state
    pose = scene.camera_pose(state.x, state.y, state.yaw, camera["height_m"])
    h, w = mask.shape
    focal = 0.5 * w / np.tan(np.radians(camera["fov"]) / 2)

    def pixel(xy):
        p = ([*xy, scene.ground(*xy)] - pose[:3, 3]) @ pose[:3, :3]
        if p[2] <= 0.3:
            return np.nan
        u, v = np.rint([w/2 + focal*p[0]/p[2], h/2 + focal*p[1]/p[2]]).astype(int)
        return float(mask[v, u]) if 0 <= u < w and 0 <= v < h else np.nan

    def positions(s):
        return np.column_stack([np.interp(s, ep.cum, axis) for axis in ep.line.T])

    center = positions(distances)
    tangent = positions(distances + 0.1) - positions(distances - 0.1)
    on, contrasts = [], []
    for xy, d in zip(center, tangent):
        value = pixel(xy)
        if not np.isfinite(value) or not scene.on_walkable(*xy):
            continue
        on.append(value)
        if np.linalg.norm(d) < 1e-6:
            continue
        normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        for offset in (-2.0, 2.0):
            other = xy + offset * normal
            if not scene.on_walkable(*other):
                outside = pixel(other)
                if np.isfinite(outside):
                    contrasts.append(value - outside)
    return (float(np.mean(on)) if on else np.nan,
            float(np.mean(contrasts)) if contrasts else np.nan)


def replay(renderer, scene, spec, models, drive_run):
    from policy import PDController
    from sim.episode import Episode, PHYS_HZ, POLICY_HZ
    from sim.runner import observe

    ep = Episode(scene, spec)
    goal_image = renderer.image(scene, *ep.goal_pose())
    frames, poses, rows = [], [], []
    controller = PDController()
    while not ep.done and (drive_run == 12 or ep.t < 4.0 - 1e-8):
        obs = observe(renderer, scene, ep, frames, poses, goal_image)
        (wp10,) = models[0].predict(obs)
        wp12, mask = models[1].predict(obs)
        # Both controllers begin this decision with the speed actually commanded on this trajectory.
        action10 = copy(controller)(wp10[0])
        action12 = copy(controller)(wp12[0])
        hold10, hold12, other_clear = probe_actions(ep, action10, action12)
        center_p, contrast = sample_route_pixels(ep, renderer.camera, mask[0, 0])
        rows.append(dict(route=spec["route_id"], driven_run=drive_run, t=round(ep.t, 2),
                         v10=action10[0], v12=action12[0], yaw10=action10[1], yaw12=action12[1],
                         hold10=hold10, hold12=hold12, other_clear=other_clear,
                         center_p=center_p, center_minus_off=contrast))
        command = action10 if drive_run == 10 else action12
        controller.last_v = command[0]
        for _ in range(PHYS_HZ // POLICY_HZ):
            ep.step(*command)
            if ep.done:
                break
    return rows, ep.result()


def summarize(rows, outcomes):
    import pandas as pd
    df = pd.DataFrame(rows)
    changed = (df.v12 - df.v10).abs().ge(0.05) | np.degrees((df.yaw12 - df.yaw10).abs()).ge(1.0)
    unsafe = ["collision", "left the sidewalk"]
    clear = ["clear", "goal reached"]
    for driven, name in [(10, "Run 10 collision routes"), (12, "Run 10 successes lost by Run 12")]:
        group = df.driven_run.eq(driven)
        n = df.loc[group, "route"].nunique()
        if not n:
            continue

        def count(flag):
            return df.loc[group & flag, "route"].nunique()

        print(f"\n{name} ({n} routes, one count per route)")
        print(f"  Command changed by >=1 deg/s yaw or >=0.05 m/s: {count(changed)}/{n}")
        parent_danger = df.hold10.isin(unsafe)
        alt = df.other_clear.eq(True)
        print(f"  Holding Run 10 for 1 s hits or exits: {count(parent_danger)}/{n}")
        print(f"  Same pose: Run 10 hits/exits, a tested yaw at its speed stays clear: {count(alt)}/{n}")
        print(f"  Same pose: Run 10 hits/exits, Run 12 stays clear: {count(parent_danger & df.hold12.isin(clear))}/{n}")
        if driven == 10:
            missed = alt & df.hold12.isin(unsafe)
            print(f"  A tested yaw stays clear but Run 12 hits/exits with little command change: {count(missed & ~changed)}/{n}")
            print(f"  A tested yaw stays clear but Run 12 hits/exits despite changing command: {count(missed & changed)}/{n}")
        print(f"  Same pose: Run 10 stays clear, Run 12 hits/exits: {count(df.hold10.isin(clear) & df.hold12.isin(unsafe))}/{n}")
        per_route = df[group].groupby("route")[["center_p", "center_minus_off"]].median()
        for col, label in [("center_p", "Sidewalk probability on projected route"),
                           ("center_minus_off", "Route minus adjacent off-sidewalk probability")]:
            valid = per_route[col].dropna()
            if len(valid):
                print(f"  {label}: {valid.median():.3f} median, {len(valid)}/{n} routes with visible samples")
    print(f"\nReplays matching the saved termination reason: {sum(outcomes)}/{len(outcomes)}")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", required=True, type=Path)
    args = parser.parse_args()
    drive = args.drive.resolve()
    pkg = drive / "mini-project-nav"
    sys.path[:0] = [str(pkg), str(pkg / "code")]
    from sim.runner import Renderer
    from sim.scene import load_benchmark

    parent = drive / "runs" / "decoder_head_goalxy_spatial"
    candidate = drive / "runs" / "decoder_head_goalxy_sidewalk_mask"
    camera, scenes = load_benchmark(str(pkg))
    references = {(sid, s["route_id"]) for sid, sc in scenes.items() for s in sc.episodes}

    def results(folder):
        episodes = json.loads((folder / "results.json").read_text())["episodes"]
        rows = {(e["scene"], e["route"]): e for e in episodes}
        if len(episodes) != 53 or set(rows) != references or len(rows) != 53:
            raise ValueError(f"Incomplete or mismatched dev results in {folder}")
        return rows

    before, after = results(parent), results(candidate)
    models = SavedModel(parent / "submission.onnx"), SavedModel(candidate / "submission.onnx", read_mask=True)
    renderer = Renderer(camera, "auto")
    rows, matches = [], []
    for sid, scene in scenes.items():
        for spec in scene.episodes:
            key = sid, spec["route_id"]
            if before[key]["reason"] == "collision":
                driven, expected = 10, before[key]
            elif before[key]["success"] and not after[key]["success"]:
                driven, expected = 12, after[key]
            else:
                continue
            batch, actual = replay(renderer, scene, spec, models, driven)
            rows.extend(batch)
            matches.append(actual["reason"] == expected["reason"])
            print(f"{key[1]} | run {driven} replay: {actual['reason'] or '4 s cutoff'} at {actual['time']:.2f} s"
                  f" | saved: {expected['reason']} at {expected['time']:.2f} s", flush=True)
    summary = summarize(rows, matches)
    path = candidate / "paired_action_diagnostic.csv"
    summary.to_csv(path, index=False)
    print("Decision table saved to", path)


if __name__ == "__main__":
    main()
