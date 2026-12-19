"""Read the controller choices and obstacle scores from a saved Run 17 ONNX."""
import numpy as np

from goal_pavement_graph import _session


def _readouts(graph):
    # The released selector reduces the sampled obstacle probabilities once
    # over distances and bumper offsets. Its two columns are Run 15 and Run 16.
    producers = {name: node for node in graph.node for name in node.output}
    switch = producers.get("run17/refined")
    final = producers.get("waypoints")
    risk = [name for name, node in producers.items()
            if name.startswith("run17/") and node.op_type == "ReduceMax"]
    if (final is None or final.op_type != "Identity" or list(final.input) != ["run17/refined"]
            or switch is None or switch.op_type != "Where"
            or list(switch.input[1:]) != ["run17/run16", "run17/run15"] or len(risk) != 1):
        raise ValueError("Expected the saved Run 17 selector with both controllers and obstacle risks.")
    return risk[0], switch.input[0]


class Probe:
    def __init__(self, path):
        import onnx
        from onnx import TensorProto, helper

        model = onnx.load(str(path))
        risk, gate = _readouts(model.graph)
        extras = [("run17/run15", TensorProto.FLOAT, [1, 5, 2]),
                  ("run17/run16", TensorProto.FLOAT, [1, 5, 2]),
                  (risk, TensorProto.FLOAT, [1, 2]),
                  (gate, TensorProto.BOOL, [1, 1, 1])]
        model.graph.output.extend(helper.make_tensor_value_info(*extra) for extra in extras)
        self.session = _session(model)
        self.frames = next(x.shape[1] for x in self.session.get_inputs() if x.name == "images")
        self.outputs = ["run17/run15", "run17/run16", "waypoints", risk, gate]

    def inspect(self, feed):
        """Return both proposals, the selected waypoints, and the actual gate signals."""
        r15, r16, actual, risk, gate = self.session.run(self.outputs, feed)
        selected = bool(gate.item())
        if not np.array_equal(actual, r16 if selected else r15):
            raise ValueError("Run 17 output disagrees with its recorded controller choice.")
        metrics = {"risk15": float(risk[0, 0]), "risk16": float(risk[0, 1]), "gate": selected}
        return r15[0], r16[0], actual[0], metrics
