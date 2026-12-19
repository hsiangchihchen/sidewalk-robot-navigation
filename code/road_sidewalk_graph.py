"""Run the frozen Run 12 planner with combined road and sidewalk probabilities."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _attribute(node, name):
    from onnx import helper

    return next((helper.get_attribute_value(a) for a in node.attribute if a.name == name), None)


def _ancestors(graph, output, stop=None):
    """Return the topologically ordered nodes feeding output up to an optional graph cut."""
    required = {output}
    nodes = []
    for node in reversed(graph.node):
        if required.isdisjoint(node.output) or (stop is not None and stop in node.output):
            continue
        nodes.append(node)
        required.update(node.input)
    return nodes[::-1], required


def _inspect(model):
    from onnx import TensorProto, numpy_helper

    graph = model.graph
    if {v.name for v in graph.input} != {"images", "goal_image", "goal"} or [v.name for v in graph.output] != ["waypoints"]:
        raise ValueError("Expected the checked three-input Run 12 navigation model.")
    weights = {w.name: w for w in graph.initializer}
    if any(w.data_location == TensorProto.EXTERNAL for w in weights.values()):
        raise ValueError("Expected Run 12's standalone ONNX with embedded weights.")
    producers = {out: node for node in graph.node for out in node.output}

    def source(name):
        while name in producers and producers[name].op_type == "Identity":
            name = producers[name].input[0]
        return name

    def constant(name):
        name = source(name)
        if name in weights:
            return numpy_helper.to_array(weights[name]).tolist()
        node = producers.get(name)
        if node is None or node.op_type != "Constant":
            return None
        value = _attribute(node, "value")
        if value is not None:
            return numpy_helper.to_array(value).tolist()
        integers = _attribute(node, "value_ints")
        return integers if integers is not None else _attribute(node, "value_int")

    nodes, _ = _ancestors(graph, "waypoints")
    samplers = [n for n in nodes if n.op_type == "GridSample" and _attribute(n, "padding_mode") == b"border"]
    if len(samplers) != 1:
        raise ValueError("Cannot identify the sidewalk planner's unique sampler.")
    sampler = samplers[0]
    channel = producers[source(sampler.input[0])]
    if channel.op_type == "Slice":
        values = [constant(name) if name else None for name in channel.input[1:]]
        start, end, axes, step = (values + [None] * 4)[:4]
        sidewalk = start == [1] and end == [2] and axes in ([1], [-3]) and step in (None, [1])
    else:
        sidewalk = (channel.op_type == "Gather" and _attribute(channel, "axis") in (1, -3)
                    and constant(channel.input[1]) == [1])
    if not sidewalk:
        raise ValueError("Expected the planner to consume class 1 on the channel axis.")
    softmax = producers[source(channel.input[0])]
    if softmax.op_type != "Softmax" or _attribute(softmax, "axis") not in (1, -3):
        raise ValueError("Could not identify channel-wise semantic probabilities.")
    probabilities = softmax.output[0]

    # The common export offers a clean cut just after fetching the latest RGB frame.
    # Other exports can evaluate the same branch using the ordinary input stack.
    semantic_nodes, _ = _ancestors(graph, probabilities)
    gathers = [n for n in semantic_nodes if n.op_type == "Gather" and source(n.input[0]) == "images"
               and _attribute(n, "axis") == 1 and constant(n.input[1]) == -1]
    current = gathers[0].output[0] if len(gathers) == 1 else None
    return sampler, probabilities, current


def write_candidate(source, destination):
    """Publish a standalone Run 13 ONNX after the full graph passes the ONNX checker."""
    import onnx
    from onnx import helper, numpy_helper

    destination = Path(destination)
    if Path(source).resolve() == destination.resolve():
        raise ValueError("Run 13 needs a separate output path from the Run 12 model.")
    model = onnx.load(str(source), load_external_data=False)
    sampler, probabilities, _ = _inspect(model)
    graph = model.graph
    names = {"run13_road_id", "run13_road_probability", "run13_surface_probability"}
    existing = {out for n in graph.node for out in n.output} | {w.name for w in graph.initializer}
    if existing & names:
        raise ValueError("Run 13 probability outputs already exist in the source graph.")

    # Keep the exact sidewalk channel. Add the road channel only where the planner samples its input.
    sidewalk = sampler.input[0]
    position = next(i for i, n in enumerate(graph.node) if sampler.output[0] in n.output)
    graph.initializer.append(numpy_helper.from_array(np.array([0], np.int64), "run13_road_id"))
    sampler.input[0] = "run13_surface_probability"
    graph.node.insert(position, helper.make_node("Gather", [probabilities, "run13_road_id"], ["run13_road_probability"], axis=1))
    graph.node.insert(position + 1, helper.make_node("Add", [sidewalk, "run13_road_probability"], ["run13_surface_probability"]))
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".onnx", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        onnx.save_model(model, str(pending), save_as_external_data=False)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def load_probabilities(source):
    """Return a single-image CPU predictor: uint8 [126,224,3] -> float32 [19,126,224]."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    model = onnx.load(str(source), load_external_data=False)
    _, output, current = _inspect(model)
    graph = model.graph
    nodes, used = _ancestors(graph, output, stop=current)
    if current is not None and not any(v.name in used for v in graph.input):
        inputs = [helper.make_tensor_value_info(current, TensorProto.UINT8, [1, 126, 224, 3])]
    else:
        current = None
        nodes, used = _ancestors(graph, output)
        inputs = [v for v in graph.input if v.name in used]
        if "images" not in {v.name for v in inputs}:
            raise ValueError("The semantic branch does not read camera images.")
    subgraph = helper.make_graph(
        nodes, "CurrentFrameSemantics", inputs,
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, [1, 19, 126, 224])],
        [w for w in graph.initializer if w.name in used],
    )
    diagnostic = helper.make_model(subgraph, opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.checker.check_model(diagnostic)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(diagnostic.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def predict(rgb):
        rgb = np.asarray(rgb)
        if rgb.shape != (126, 224, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected a 126 by 224 RGB camera image with uint8 pixels.")
        if current is not None:
            feed = {current: rgb[None]}
        else:
            feed = {}
            for input_spec in session.get_inputs():
                if input_spec.name == "images":
                    feed["images"] = np.repeat(rgb[None, None], input_spec.shape[1], axis=1)
                elif input_spec.name == "goal_image":
                    feed["goal_image"] = rgb[None]
                elif input_spec.name == "goal":
                    feed["goal"] = np.zeros((1, 2), np.float32)
        result = session.run([output], feed)[0]
        if (result.shape != (1, 19, 126, 224) or not np.isfinite(result).all()
                or result.min() < 0 or result.max() > 1.00001
                or not np.allclose(result.sum(axis=1), 1.0, rtol=0, atol=1e-4)):
            raise ValueError("Expected finite per-pixel probabilities across the 19 Cityscapes classes.")
        return result[0]

    return predict
