"""Inspect the frozen semantic classes on paired ground samples from saved Run 12 replays."""
from pathlib import Path

import numpy as np
import pandas as pd


LABELS = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
          "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
          "truck", "bus", "train", "motorcycle", "bicycle")
UNSAFE = ("collision", "left the sidewalk")


def choose_snapshot(rows):
    """Use only the earlier action audit to select one pose, before inspecting any class."""
    if rows.driven_run.nunique() != 1:
        raise ValueError(f"Mixed driving histories for {rows.route.iloc[0]}")
    if rows.driven_run.iloc[0] == 10:
        eligible = rows.hold10.isin(UNSAFE) & rows.other_clear.eq(True) & rows.hold12.isin(UNSAFE)
        reason = "missed clear yaw"
    elif rows.driven_run.iloc[0] == 12:
        eligible = rows.hold10.isin(("clear", "goal reached")) & rows.hold12.isin(UNSAFE)
        reason = "new risk"
        if not eligible.any():
            eligible = (rows.v12 - rows.v10).abs().ge(.05) | np.degrees((rows.yaw12 - rows.yaw10).abs()).ge(1)
            reason = "first command change"
    else:
        raise ValueError(f"Unrecognized driven run for {rows.route.iloc[0]}")
    if not eligible.any():
        return None, "no qualifying pose"
    return rows.loc[eligible, "t"].min(), reason


def replay_to(scene, spec, rows, selected):
    from sim.episode import Episode, PHYS_HZ, POLICY_HZ
    ep = Episode(scene, spec)
    drive_run = rows.driven_run.iloc[0]
    for row in rows.itertuples():
        if ep.done or abs(ep.t - row.t) > .001:
            raise ValueError(f"Replay timing mismatch for {spec['route_id']} at {row.t:.2f} s")
        if row.t == selected:
            return ep
        command = (row.v10, row.yaw10) if drive_run == 10 else (row.v12, row.yaw12)
        for _ in range(PHYS_HZ // POLICY_HZ):
            ep.step(*command)
    raise ValueError(f"Missing selected pose for {spec['route_id']}")


def ground_pairs(ep, camera):
    """Return on-screen, in-grid route pixels and their matched non-walkable neighbors."""
    scene, state = ep.scene, ep.state
    h, w = camera["height"], camera["width"]
    pose = scene.camera_pose(state.x, state.y, state.yaw, camera["height_m"])
    focal = .5 * w / np.tan(np.radians(camera["fov"]) / 2)

    def pixel(xy):
        row, col = scene._cell(*xy)
        if not (0 <= row < scene.walkable.shape[0] and 0 <= col < scene.walkable.shape[1]):
            return None
        p = ([*xy, scene.ground(*xy)] - pose[:3, 3]) @ pose[:3, :3]
        if p[2] <= .3:
            return None
        u, v = np.rint([w/2 + focal*p[0]/p[2], h/2 + focal*p[1]/p[2]]).astype(int)
        return (u, v) if 0 <= u < w and 0 <= v < h else None

    def at(distance):
        return np.array([np.interp(distance, ep.cum, axis) for axis in ep.line.T])

    centers, pairs = [], []
    for lookahead in (1.4, 2.0, 2.6, 3.3):
        s = ep._nearest + lookahead
        if s > ep.route_len:
            continue
        xy = at(s)
        mid = pixel(xy)
        if mid is None or not scene.on_walkable(*xy):
            continue
        centers.append(mid)
        dx, dy = at(s + .1) - at(s - .1)
        length = np.hypot(dx, dy)
        if length < 1e-6:
            continue
        for side in (-2., 2.):
            other = xy + side * np.array([-dy, dx]) / length
            outside = pixel(other)
            if outside is not None and not scene.on_walkable(*other):
                pairs.append((mid, outside))
    return centers, pairs


def probabilities_at(probs, centers, pairs):
    """Summarize within a route first, so both groups give every route equal weight."""
    summary = dict(n_center=len(centers), n_pairs=len(pairs))

    def classes(pixels):
        return np.array([probs[:, v, u] for u, v in pixels]).reshape(-1, 19)

    on = classes(centers)
    paired = classes([a for a, _ in pairs])
    off = classes([b for _, b in pairs])
    summary["top_class"] = LABELS[on.mean(axis=0).argmax()] if len(on) else None
    for label, columns in (("road", [0]), ("sidewalk", [1]), ("union", [0, 1])):
        a, b, c = (x[:, columns].sum(axis=1) for x in (on, paired, off))
        for name, values in (("center", a), ("paired", b), ("off", c), ("delta", b - c), ("win", b > c)):
            summary[f"{name}_{label}"] = float(values.mean()) if len(values) else np.nan
    return summary


def run_probe(predict_probs, drive, benchmark_root):
    """Run one semantic forward pass per selected pose. predict_probs(rgb) returns [19,H,W]."""
    from sim.runner import Renderer
    from sim.scene import load_benchmark
    from PIL import Image, ImageDraw

    folder = Path(drive) / "runs" / "decoder_head_goalxy_sidewalk_mask"
    audit = pd.read_csv(folder / "paired_action_diagnostic.csv", dtype={"other_clear": "boolean"})
    histories = {route: rows for route, rows in audit.groupby("route", sort=False)}
    camera, scenes = load_benchmark(str(benchmark_root))
    renderer = Renderer(camera, "auto")
    records, panels = [], {}
    for sid, scene in scenes.items():
        for spec in scene.episodes:
            route = spec["route_id"]
            if route not in histories:
                continue
            rows = histories.pop(route).sort_values("t")
            run = int(rows.driven_run.iloc[0])
            t, reason = choose_snapshot(rows)
            record = dict(route=route, scene=sid, driven_run=run, t=t, selection=reason)
            records.append(record)
            if t is None:
                record.update(probabilities_at(None, [], []))
                continue
            ep = replay_to(scene, spec, rows, t)
            rgb = renderer.image(scene, ep.state.x, ep.state.y, ep.state.yaw)
            probs = np.asarray(predict_probs(rgb))
            if probs.shape != (19, *rgb.shape[:2]) or not np.isfinite(probs).all():
                raise ValueError(f"Invalid semantic probability map for {route}: {probs.shape}")
            centers, pairs = ground_pairs(ep, camera)
            record.update(probabilities_at(probs, centers, pairs))
            if pairs and (sid, run) not in panels:
                panel = Image.fromarray(rgb).resize((448, 252))
                draw = ImageDraw.Draw(panel)
                for pts, color in [(centers, "lime"), ([b for _, b in pairs], "magenta")]:
                    for u, v in pts:
                        draw.ellipse((2*u-4, 2*v-4, 2*u+4, 2*v+4), outline=color, width=2)
                draw.rectangle((0, 0, 447, 19), fill="black")
                draw.text((4, 2), f"{route}  {t:.2f}s   green: route   magenta: off-walkable", fill="white")
                panels[sid, run] = panel
        print(f"Finished {sid}", flush=True)
    if histories:
        raise ValueError(f"Audit routes missing from benchmark: {sorted(histories)}")
    table = pd.DataFrame(records)
    for run, rows in table.groupby("driven_run", sort=True):
        print(f"\nRun {run} driven poses ({len(rows)} routes)")
        print(f"Selected poses {rows.t.notna().sum()}, with route samples {(rows.n_center > 0).sum()},"
              f" with matched neighbors {(rows.n_pairs > 0).sum()}")
        print("Top class of each route's mean center probabilities:", rows.top_class.value_counts().to_dict())
        metrics = {label: [rows[f"{stat}_{label}"].median() for stat in ("center", "paired", "off", "delta", "win")]
                   for label in ("road", "sidewalk", "union")}
        print(pd.DataFrame.from_dict(metrics, orient="index", columns=[
            "center", "paired center", "paired off", "paired delta", "fraction center > off"]).round(3).to_string())
    if panels:
        sheet = Image.new("RGB", (896, 252 * ((len(panels) + 1) // 2)))
        for i, panel in enumerate(panels.values()):
            sheet.paste(panel, (448 * (i % 2), 252 * (i // 2)))
        path = Path(drive) / "runs" / "decoder_head_goalxy_road_sidewalk" / "semantic_probe_samples.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path, quality=90)
        print("Projected ground samples:", path)
    print("Medians give each covered route equal weight. Map-negative ground can include grass, walls or street;"
          " projection alone cannot verify occlusion.")
    return table
