"""Attach two-frame pavement clearance to the checked Run 13 model."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from goal_pavement_graph import SURFACE, _check_parent, _session

PREFIX = "run16/"
PRIOR = PREFIX + "previous/" + SURFACE
PARENT = PREFIX + "parent_waypoints"


def _duplicate_surface(graph):
    """Reuse constants and weights, cloning the part of the mask computation that reads RGB."""
    from onnx import helper, numpy_helper

    required = {SURFACE}
    branch = []
    for node in reversed(graph.node):
        if required.intersection(node.output):
            branch.append(node)
            required.update(node.input)
    branch.reverse()
    readers = [n for n in branch if "images" in n.input]
    if len(readers) != 1 or readers[0].op_type != "Gather" or readers[0].input[0] != "images":
        raise ValueError("Expected Run 13's semantic network to gather a single RGB frame.")
    if {i.name for i in graph.input}.intersection(required) != {"images"}:
        raise ValueError("The pavement network must depend only on camera RGB.")
    gather = readers[0]
    axis = next((helper.get_attribute_value(a) for a in gather.attribute if a.name == "axis"), None)
    index_name = gather.input[1]
    idx = next((t for t in graph.initializer if t.name == index_name), None)
    if idx is None:
        producer = next((n for n in branch if index_name in n.output and n.op_type == "Constant"), None)
        if producer is not None:
            idx = next((helper.get_attribute_value(a) for a in producer.attribute if a.name == "value"), None)
    index = None if idx is None else numpy_helper.to_array(idx)
    if axis != 1 or index is None or index.shape != () or int(index) != -1:
        raise ValueError("Expected the latest-frame Gather on camera stack axis 1.")

    prefix = PREFIX + "previous/"
    index_name = prefix + "index"
    graph.initializer.append(numpy_helper.from_array(np.array(-4, dtype=np.int64), index_name))
    earlier = prefix + "rgb"
    graph.node.append(helper.make_node("Gather", ["images", index_name], [earlier], axis=1))
    replacements = {gather.output[0]: earlier}
    for node in branch:
        if not any(name in replacements for name in node.input):
            continue
        clone = deepcopy(node)
        clone.name = prefix + node.name if node.name else ""
        for i, name in enumerate(node.input):
            clone.input[i] = replacements.get(name, name)
        for i, name in enumerate(node.output):
            if name:
                replacements[name] = prefix + name
                clone.output[i] = replacements[name]
        graph.node.append(clone)
    if replacements.get(SURFACE) != PRIOR:
        raise ValueError("Could not duplicate the live pavement mask.")


def _export_tail(planner, opset, frames):
    import onnx
    import torch

    mask = torch.ones(1, 1, 126, 224)
    base = torch.ones(1, 5, 2)
    goal = torch.tensor([[1.0, -4.0]])
    images = torch.zeros(1, frames, 126, 224, 3, dtype=torch.uint8)
    buf = BytesIO()
    torch.onnx.export(planner, (mask, base, goal, mask.clone(), images), buf, opset_version=opset,
                      dynamo=False, input_names=["surface", "base", "goal", "prior_surface", "images"],
                      output_names=["refined"])
    return onnx.load_model_from_string(buf.getvalue())


def _attach(model, tail):
    from onnx import compose, helper

    graph = model.graph
    if any(name.startswith(PREFIX) for n in graph.node for name in (*n.input, *n.output)):
        raise ValueError("Expected a fresh Run 13 graph.")
    _duplicate_surface(graph)
    for n in graph.node:
        for fields in (n.input, n.output):
            for i, name in enumerate(fields):
                if name == "waypoints":
                    fields[i] = PARENT
    for info in graph.value_info:
        if info.name == "waypoints":
            info.name = PARENT
    prefix = PREFIX + "planner/"
    scoped = compose.add_prefix(tail, prefix)
    inputs = {"surface": SURFACE, "base": PARENT, "goal": "goal", "prior_surface": PRIOR, "images": "images"}
    if {v.name for v in scoped.graph.input} != {prefix + name for name in inputs}:
        raise ValueError("Exported clearance planner lost one of its five inputs.")
    for name, upstream in inputs.items():
        graph.node.append(helper.make_node("Identity", [upstream], [prefix + name]))
    graph.initializer.extend(scoped.graph.initializer)
    graph.node.extend(scoped.graph.node)
    graph.node.append(helper.make_node("Identity", [prefix + "refined"], ["waypoints"]))


def _diagnostic_session(model, extra_outputs):
    from onnx import TensorProto, helper

    for out in extra_outputs:
        model.graph.output.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 1, 126, 224]))
    try:
        return _session(model)
    finally:
        del model.graph.output[-len(extra_outputs):]


def write_candidate(source, destination):
    """Compare both mask branches and resulting waypoints before writing the standalone ONNX."""
    import onnx
    import torch
    from clearance_planner import ClearancePlanner

    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Run 16 needs a separate output path.")
    model = onnx.load(str(source), load_external_data=False)
    _check_parent(model)
    parent = _diagnostic_session(model, [SURFACE])
    frames = next(i.shape[1] for i in parent.get_inputs() if i.name == "images")
    if not isinstance(frames, int) or frames < 4:
        raise ValueError("Run 16 requires a camera stack with at least four frames.")
    planner = ClearancePlanner().cpu().eval()
    opset = next(v.version for v in model.opset_import if not v.domain)
    _attach(model, _export_tail(planner, opset, frames))
    onnx.checker.check_model(model)
    candidate = _diagnostic_session(model, [SURFACE, PRIOR])
    rng = np.random.default_rng(16)
    for xy in ((1, 4), (1, -4), (2, 0)):
        rgb = rng.integers(0, 256, (1, frames, 126, 224, 3), dtype=np.uint8)
        goal = np.array([xy], dtype=np.float32)
        feed = {"images": rgb, "goal_image": rng.integers(0, 256, (1, 126, 224, 3), dtype=np.uint8), "goal": goal}
        base, mask = parent.run(["waypoints", SURFACE], feed)
        prior_stack = rgb.copy()
        prior_stack[:, -1] = rgb[:, -4]
        prior_mask, = parent.run([SURFACE], {**feed, "images": prior_stack})
        actual, current, earlier = candidate.run(["waypoints", SURFACE, PRIOR], feed)
        if not (np.allclose(current, mask, atol=1e-4, rtol=0) and np.allclose(earlier, prior_mask, atol=1e-4, rtol=0)):
            raise ValueError("Run 16's masks disagree with independent Run 13 inference.")
        with torch.no_grad():
            inputs = [torch.from_numpy(t) for t in (mask, base, goal, prior_mask, rgb)]
            expected = planner(*inputs).numpy()
        if actual.shape != (1, 5, 2) or not np.allclose(actual, expected, atol=1e-3, rtol=0):
            raise ValueError("Run 16's waypoints disagree with PyTorch by more than 1 mm.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        checked = Path(tmp) / destination.name
        onnx.save_model(model, str(checked), save_as_external_data=False)
        checked.replace(destination)
    print("Verified both frame masks and ONNX/PyTorch waypoint parity on three inputs.", flush=True)
