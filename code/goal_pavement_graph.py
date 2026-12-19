"""Attach the goal-aware pavement planner to the verified Run 13 ONNX."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SURFACE = "run13_surface_probability"


def _session(model):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def _check_parent(model):
    from onnx import TensorProto

    graph = model.graph
    if {v.name for v in graph.input} != {"images", "goal_image", "goal"} or [v.name for v in graph.output] != ["waypoints"]:
        raise ValueError("Expected the checked Run 13 navigation model.")
    required = {"waypoints"}
    samplers = []
    for node in reversed(graph.node):
        if required.isdisjoint(node.output):
            continue
        if node.op_type == "GridSample" and node.input[0] == SURFACE:
            samplers.append(node)
        required.update(node.input)
    if len(samplers) != 1:
        raise ValueError("Cannot locate the Run 13 pavement mask used by its planner.")
    if any(w.data_location == TensorProto.EXTERNAL for w in graph.initializer):
        raise ValueError("Run 13's weights must be embedded in the model file.")
    if any(name.startswith(("run14/", "run15/")) for node in graph.node for name in (*node.input, *node.output)):
        raise ValueError("Expected Run 13 as the source for the new planner.")


def _reference_cases(model, planner, goals):
    """Evaluate the frozen parent and feed its actual mask and final waypoints to PyTorch."""
    import torch
    from onnx import TensorProto, helper

    graph = model.graph
    graph.output.append(helper.make_tensor_value_info(SURFACE, TensorProto.FLOAT, [1, 1, 126, 224]))
    try:
        parent = _session(model)
    finally:
        del graph.output[-1]
    frames = next(x.shape[1] for x in parent.get_inputs() if x.name == "images")
    rng = np.random.default_rng(14)
    cases = []
    for xy in goals:
        inputs = {"images": rng.integers(0, 256, (1, frames, 126, 224, 3), dtype=np.uint8),
                  "goal_image": rng.integers(0, 256, (1, 126, 224, 3), dtype=np.uint8),
                  "goal": np.array([xy], np.float32)}
        base, mask = parent.run(["waypoints", SURFACE], inputs)
        with torch.no_grad():
            reference = planner(torch.from_numpy(mask), torch.from_numpy(base),
                                torch.from_numpy(inputs["goal"])).numpy()
        cases.append((inputs, reference))
    return cases


def _tail(planner, opset):
    import onnx
    import torch

    mask = torch.ones(1, 1, 126, 224)
    base = torch.tensor([[[0.3, 0.0], [0.6, 0.0], [0.9, 0.0], [1.2, 0.0], [1.5, 0.0]]])
    goal = torch.tensor([[4.0, 3.0]])
    stream = BytesIO()
    torch.onnx.export(planner, (mask, base, goal), stream, opset_version=opset, dynamo=False,
                      input_names=["surface", "base", "goal"], output_names=["refined"])
    return onnx.load_model_from_string(stream.getvalue())


def _attach(model, tail, run_number=14):
    from onnx import compose, helper

    graph = model.graph
    parent_waypoints = f"run{run_number}/parent_waypoints"
    prefix = f"run{run_number}/planner/"
    scoped = compose.add_prefix(tail, prefix)
    bindings = {"surface": SURFACE, "base": parent_waypoints, "goal": "goal"}
    if {v.name for v in scoped.graph.input} != {prefix + name for name in bindings}:
        raise ValueError("The exported goal-aware planner must use its parent, pavement and numeric goal.")
    # The original output declaration stays in place for the final five waypoints. Its producing
    # node and any intermediate readers now refer to the frozen parent's output by a separate name.
    for node in graph.node:
        for fields in (node.input, node.output):
            for i, name in enumerate(fields):
                if name == "waypoints":
                    fields[i] = parent_waypoints
    for info in graph.value_info:
        if info.name == "waypoints":
            info.name = parent_waypoints
    for name, upstream in bindings.items():
        graph.node.append(helper.make_node("Identity", [upstream], [prefix + name]))
    graph.initializer.extend(scoped.graph.initializer)
    graph.node.extend(scoped.graph.node)
    graph.node.append(helper.make_node("Identity", [prefix + "refined"], ["waypoints"]))


def write_planner_candidate(source, destination, planner, run_number, goals):
    """Attach a waypoint planner to Run 13 and check the full graph against its eager output."""
    import onnx

    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError(f"Select a separate Run {run_number} file to preserve Run 13.")
    model = onnx.load(str(source), load_external_data=False)
    _check_parent(model)
    planner = planner.cpu().eval()
    cases = _reference_cases(model, planner, goals)
    opset = next(o.version for o in model.opset_import if o.domain == "")
    _attach(model, _tail(planner, opset), run_number)
    onnx.checker.check_model(model)
    candidate = _session(model)
    for feed, reference in cases:
        (actual,) = candidate.run(["waypoints"], feed)
        if actual.shape != (1, 5, 2) or not np.allclose(actual, reference, atol=.001, rtol=0):
            raise ValueError(f"Run {run_number}'s ONNX output disagrees with the reference planner by over 1 mm.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp) / destination.name
        onnx.save_model(model, str(pending), save_as_external_data=False)
        pending.replace(destination)
    print(f"Run {run_number} ONNX agrees with Run 13 plus the PyTorch planner on {len(cases)} test inputs.", flush=True)


def write_candidate(source, destination):
    """Build the standalone Run 14 ONNX."""
    from goal_pavement_planner import GoalPavementPlanner

    write_planner_candidate(source, destination, GoalPavementPlanner(), 14, ((4, 3), (4, -3), (2, 0)))
