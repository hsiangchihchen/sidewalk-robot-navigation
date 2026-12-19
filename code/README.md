# Source code

These modules are meant to be placed in the course's `nav-project/mini-project-nav/code/` folder, next to the unmodified starter files (`policy.py`, `onnx_policy.py`, `prepare_data.py`) and the course simulator. See the top-level README for setup.

The final model is **Run 15**: the Run 10 network, the Run 13 road-and-sidewalk planner, and the tight-turn recovery stage in `turn_recovery_planner.py`. Its build and evaluation entry point is `run_turn_recovery_trial.py`.

## Modules by run

| Runs | Files | Purpose |
|---|---|---|
| 1–11 | `train.py`, `dataset.py`, `vint.py`, `vint_net.py`, `export_onnx.py` | Course starter files, completed and extended: training modes, lateral-weighted loss, turn-balanced sampling, goal-coordinate residual head, spatial correction heads, heading augmentation |
| 6 | `diagnose_wp5.py`, `diagnostics/diagnose_startup.py` | Bearing of the final predicted waypoint and the effect of missing camera history |
| 8–10 | `run_goal_trials.py` | Training and scoring helpers for the camera-based ViNT runs, also imported by later trial scripts |
| 11 | `run_spatial_trial.py`, `measure_lateral.py` | Early spatial head and its lateral correction on paired validation clips |
| 12 | `sidewalk_model.py`, `sidewalk_planner.py`, `run_sidewalk_trial.py`, `diagnostics/diagnose_run12.py` | Frozen SegFormer-B0 and the arc-based surface planner |
| 13 | `road_sidewalk_graph.py`, `run_pavement_trial.py`, `road_sidewalk_probe.py` | Road plus sidewalk probability, and the semantic-class probe |
| 14 | `goal_pavement_planner.py`, `goal_pavement_graph.py`, `run_goal_pavement_trial.py`, `trace_pavement_progress.py` | Goal-directed arc ranking and the no-progress trace |
| **15** | `turn_recovery_planner.py`, `turn_recovery_graph.py`, `run_turn_recovery_trial.py` | **Goal-aware tight-turn recovery (final model)** |
| 16 | `clearance_planner.py`, `clearance_graph.py`, `ground_motion.py`, `run_clearance_trial.py` | Two-frame clearance check of the swept bumper |
| 17 | `selective_planner.py`, `selective_graph.py`, `run_selective_trial.py`, `diagnose_selective_trial.py`, `probe_selective.py` | Clearance applied only for a visible upright obstacle |
| 2 | `diagnostics/trace_8am_2.py` | Step-by-step steering trace of one route |

`*_planner.py` files define planner stages as PyTorch modules. `*_graph.py` files attach them to a parent model's frozen ONNX graph and validate the result with the ONNX checker. For Runs 14–17, they also compare the composed graph's waypoints with the PyTorch output.

## Experiment archives

`experiments/` keeps the exact sources that ran on Colab for each run, as Python zip applications. The ones with a `__main__.py` can be run directly, for example:

```sh
python experiments/run15_colab.zip --drive /path/to/nav-project
```

They expect the course's `nav-project` layout, with `mini-project-nav/` and the parent runs in `runs/` under the folder passed to `--drive`.

| Archive | Run |
|---|---|
| `run6_goalxy_code.zip` | 6 (source snapshot) |
| `run7_colab.zip` | 7 |
| `nav_goal_trials.zip` | 8 and 9 |
| `run10_colab.zip` … `run17_colab.zip` | 10 to 17 |
| `run17_diagnostic.zip` | Run 17 diagnostics |

## Third-party model

`sidewalk_model.py` downloads NVIDIA's SegFormer-B0 Cityscapes checkpoint from Hugging Face at a pinned revision. Its license is in `SEGFORMER_LICENSE.txt`. No weights are stored in this repository.
