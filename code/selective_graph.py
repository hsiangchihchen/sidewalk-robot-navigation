"""Add a visible-obstacle gate to Run 16 while sharing every network weight."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from goal_pavement_graph import _session


# Cityscapes building, wall, fence, pole, traffic light/sign, people and vehicles.
SOLID_IDS = (2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18)
PREFIX = "run17/"


def _signals(graph):
    from onnx import helper

    producers = {name: node for node in graph.node for name in node.output if name}
    waypoint = producers.get("waypoints")
    if waypoint is None or waypoint.op_type != "Identity" or list(waypoint.input) != ["run16/planner/refined"]:
        raise ValueError("Expected Run 16's verified navigation graph.")
    switch = producers["run16/planner/refined"]
    road = producers.get("run13_road_probability")
    if (switch.op_type != "Where" or road is None or road.op_type != "Gather"
            or list(road.input)[1:] != ["run13_road_id"]):
        raise ValueError("Cannot identify the embedded controller or the current semantic probabilities.")
    channel = producers[road.input[0]]
    axes = [helper.get_attribute_value(a) for a in channel.attribute if a.name == "axis"]
    if channel.op_type != "Softmax" or axes not in ([1], [-3]):
        raise ValueError("Expected a semantic softmax across the 19 Cityscapes classes.")
    return switch.input[2], waypoint.input[0], road.input[0]


def _tail(planner, opset):
    import onnx
    import torch

    sample = torch.zeros(1, 5, 2)
    buf = BytesIO()
    torch.onnx.export(planner, (torch.zeros(1, 1, 126, 224), sample, sample.clone()), buf,
                      input_names=["obstacle", "run15", "run16"], output_names=["refined"],
                      opset_version=opset, dynamo=False)
    return onnx.load_model_from_string(buf.getvalue())


def _attach(model, tail):
    from onnx import compose, helper, numpy_helper

    graph = model.graph
    baseline, candidate, probabilities = _signals(graph)
    terminal = next(n for n in graph.node if "waypoints" in n.output)
    if any("waypoints" in n.input for n in graph.node):
        raise ValueError("Expected waypoints to be the terminal output.")
    graph.node.remove(terminal)
    graph.initializer.extend([numpy_helper.from_array(np.array(ids, np.int64), PREFIX + name)
                              for name, ids in (("classes", SOLID_IDS), ("class_axis", [1]))])
    scoped = compose.add_prefix(tail, PREFIX)
    graph.node.append(helper.make_node("Gather", [probabilities, PREFIX + "classes"], [PREFIX + "solids"], axis=1))
    graph.node.append(helper.make_node("ReduceSum", [PREFIX + "solids", PREFIX + "class_axis"],
                                       [PREFIX + "obstacle"], keepdims=1))
    inputs = {"obstacle", "run15", "run16"}
    if {i.name for i in scoped.graph.input} != {PREFIX + n for n in inputs}:
        raise ValueError("The exported selector must read the obstacle map and both controllers.")
    graph.node.extend([helper.make_node("Identity", [name], [PREFIX + arg])
                       for arg, name in (("run15", baseline), ("run16", candidate))])
    graph.initializer.extend(scoped.graph.initializer)
    graph.node.extend(scoped.graph.node)
    graph.node.append(helper.make_node("Identity", [PREFIX + "refined"], ["waypoints"]))


def write_candidate(source, destination):
    import onnx
    import torch
    from onnx import TensorProto, helper
    from selective_planner import SelectivePlanner

    source, destination = Path(source), Path(destination)
    baseline_file = source.parent.parent / "decoder_head_goalxy_turn_recovery" / "submission.onnx"
    if destination.resolve() in {source.resolve(), baseline_file.resolve()}:
        raise ValueError("Choose a separate file for Run 17.")
    model = onnx.load(str(source), load_external_data=False)
    baseline, _, probabilities = _signals(model.graph)
    model.graph.output.extend([helper.make_tensor_value_info(baseline, TensorProto.FLOAT, [1, 5, 2]),
                               helper.make_tensor_value_info(probabilities, TensorProto.FLOAT, [1, 19, 126, 224])])
    try:
        parent = _session(model)
    finally:
        del model.graph.output[-2:]
    reference = _session(onnx.load(str(baseline_file), load_external_data=False))
    frames = next(i.shape[1] for i in parent.get_inputs() if i.name == "images")
    planner = SelectivePlanner().cpu().eval()
    rng = np.random.default_rng(17)
    cases = []
    for xy in ((1, 4), (1, -4), (2, 0)):
        feed = {"images": rng.integers(0, 256, (1, frames, 126, 224, 3), dtype=np.uint8),
                "goal_image": rng.integers(0, 256, (1, 126, 224, 3), dtype=np.uint8),
                "goal": np.array([xy], dtype=np.float32)}
        r16, r15, prob = parent.run(["waypoints", baseline, probabilities], feed)
        actual15, = reference.run(["waypoints"], feed)
        if prob.shape != (1, 19, 126, 224) or not np.allclose(r15, actual15, atol=1e-4, rtol=0):
            raise ValueError("The embedded baseline or semantic class tensor failed its reference check.")
        obstacle = prob[:, SOLID_IDS].sum(axis=1, keepdims=True)
        with torch.no_grad():
            target = planner(*(torch.from_numpy(v) for v in (obstacle, r15, r16))).numpy()
        cases.append((feed, target))
    del parent, reference
    opset = next(v.version for v in model.opset_import if not v.domain)
    _attach(model, _tail(planner, opset))
    onnx.checker.check_model(model)
    session = _session(model)
    for feed, target in cases:
        actual, = session.run(["waypoints"], feed)
        if actual.shape != (1, 5, 2) or not np.allclose(actual, target, atol=0.001, rtol=0):
            raise ValueError("Run 17 waypoints disagree with PyTorch by more than 1 mm.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp) / destination.name
        onnx.save_model(model, str(pending), save_as_external_data=False)
        pending.replace(destination)
    print("Verified embedded Run 15 against its saved model and Run 17 against PyTorch.", flush=True)
