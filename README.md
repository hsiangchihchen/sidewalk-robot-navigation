# Sidewalk Robot Navigation

**Goal-conditioned visual navigation for a sidewalk delivery robot, evaluated closed-loop in a 3D Gaussian splatting simulator.**

This is my final project for UCLA CS 163 (Fall 2026). Starting from ViNT, a visual navigation foundation model, I fine-tuned the policy on about ten hours of logged robot driving, then added a semantic pavement planner and a goal-aware tight-turn recovery maneuver. The final model (Run 15) reaches the goal on **40 of 53 development routes (75.47%)**, up from **5 of 53 (9.43%)** for the original ViNT, and reduces the number of routes ending in a collision from 22 to 8.

> **Scope.** All results come from closed-loop simulation on the course's 53-route development benchmark. The model has not been deployed on a physical robot. The same development routes were used to compare and select models, and held-out test performance is not reported here.

## Highlights

- **9.43% → 75.47% success rate** on the development benchmark, with collision routes reduced from 22 to 8.
- **Diagnosed a single-factor failure with a targeted probe.** On all 29 collision routes of Run 10, the frozen segmenter labeled the route center as *road* rather than *sidewalk* (median probabilities 0.994 and 0.004). Treating road and sidewalk together as pavement raised successes from 14 to 35 and cut collision routes from 31 to 3.
- **Goal-aware tight-turn recovery.** When the goal lies far to one side and the learned waypoints under-steer, the planner commands a tighter turn that is supported by visible pavement. It finished 4 of the 9 routes on which the previous model stalled.
- **One self-contained ONNX policy.** Planner stages are composed onto the frozen parent model's exported ONNX graph and checked numerically against the PyTorch implementation, so the full pipeline runs in the course's unchanged evaluator and controller.
- **17 runs, each changing one factor**, with the raw evaluator output for every run in [`results/`](results/) and a script that rebuilds the tables below from it.

## Results

Success means reaching within 1 m of the goal without any collision, leaving the walkable area, stalling for 5 s, or timing out. A collision route counts once even if it records several contacts.

| Run | Model or change | Success | Collision |
|---|---|---:|---:|
| Base | Original ViNT | 5 (9.43%) | 22 (41.51%) |
| 1 | Waypoint head only | 5 (9.43%) | 17 (32.08%) |
| 2 | Decoder and waypoint head | 5 (9.43%) | 12 (22.64%) |
| 3 | Double lateral loss weight | 5 (9.43%) | 15 (28.30%) |
| 4 | 25% turn sampling | 8 (15.09%) | 16 (30.19%) |
| 5 | 40% turn sampling | 5 (9.43%) | 20 (37.74%) |
| 6 | Add robot-frame goal coordinates | 17 (32.08%) | 28 (52.83%) |
| 7 | 1% straight samples with offset goal | 15 (28.30%) | 31 (58.49%) |
| 8 | Sample goals up to 32 steps ahead | 15 (28.30%) | 31 (58.49%) |
| 9 | Add recovery yaw augmentation | 16 (30.19%) | 31 (58.49%) |
| 10 | Spatial waypoint correction head | 18 (33.96%) | 29 (54.72%) |
| 11 | Earlier spatial features | 17 (32.08%) | 29 (54.72%) |
| 12 | Sidewalk-only surface planner | 14 (26.42%) | 31 (58.49%) |
| 13 | Road and sidewalk surface planner | 35 (66.04%) | 3 (5.66%) |
| 14 | Rank arcs by goal direction | 35 (66.04%) | 3 (5.66%) |
| **15** | **Tight-turn recovery (final)** | **40 (75.47%)** | **8 (15.09%)** |
| 16 | Two-frame turn clearance | 36 (67.92%) | 5 (9.43%) |
| 17 | Selective turn clearance | 40 (75.47%) | 8 (15.09%) |

Final model outcomes by scene:

| Scene | Goals / routes | Collisions | No progress | Sidewalk exits |
|---|---:|---:|---:|---:|
| 8am | 9 / 15 | 5 | 1 | 0 |
| dark | 13 / 14 | 0 | 1 | 0 |
| round | 5 / 8 | 3 | 0 | 0 |
| hill | 13 / 16 | 0 | 1 | 2 |
| **Total** | **40 / 53** | **8** | **3** | **2** |

To regenerate both tables from the saved evaluator output (standard library only):

```sh
python tools/summarize_results.py
```

## Method

```mermaid
flowchart LR
    H["Camera history<br/>(6 frames, 0.25 s apart)"] --> V["Fine-tuned ViNT<br/>+ goal-XY residual head<br/>+ spatial correction head"]
    I["Goal image"] --> V
    G["Goal position<br/>(forward, left) in m"] --> V
    H -- "latest frame" --> S["Frozen SegFormer-B0<br/>(Cityscapes)"]
    S -- "P(road) + P(sidewalk)" --> P["Pavement arc planner"]
    V -- "5 waypoints" --> P
    P -- "5 waypoints" --> T["Goal-aware<br/>tight-turn recovery"]
    S -- "surface map" --> T
    G --> T
    T -- "5 waypoints" --> C["Course PD controller<br/>(speed, yaw rate)"]
```

Every stage above is exported into a single ONNX file with the course's required interface: camera history, goal image, and goal position in; five waypoints, 0.25 s apart, out.

### 1. Learned waypoint policy (Runs 1–11)

ViNT predicts five future waypoints from six past camera frames and a goal image. I completed the course's training skeleton and extended the model and data pipeline:

- **Selective fine-tuning.** Train the waypoint head alone or together with the transformer decoder, using AdamW with a cosine learning-rate schedule.
- **Lateral-weighted loss.** Weight the left-right waypoint error relative to the forward error.
- **Turn-balanced sampling.** Draw a set fraction of training samples from turning moments, defined by the bearing of the final waypoint.
- **Goal-coordinate residual head (Run 6).** ViNT ignores the numeric goal. A zero-initialized head fuses the goal's robot-frame position, compressed as r/(1+r), with the decoder features to correct each waypoint.
- **Goal horizon and heading augmentation (Runs 8–9).** Sample goals up to 32 steps ahead, and simulate heading errors of up to 12° by rotating the observation frames.
- **Spatial correction heads (Runs 10–11).** Predict lateral offsets from spatially resolved EfficientNet feature maps, so that features on the left and right of the image can produce different corrections.

Runs 1–5 fine-tune the pretrained ViNT, Runs 6–9 start from Run 4, and Runs 10–11 start from Run 6.

### 2. Semantic pavement planner (Runs 12–14)

A frozen NVIDIA SegFormer-B0 fine-tuned on Cityscapes segments the latest camera frame. The planner projects 37 constant-curvature arcs onto the ground plane, using the simulator's 90° pinhole camera mounted 0.55 m above the ground. It samples surface probability at seven distances and at five lateral offsets that span the robot's width. It moves the learned command toward a better-supported arc only when the pavement evidence is strong and clearly better than for the learned arc.

- **Run 12** uses the sidewalk class alone, on top of the Run 10 network.
- **Run 13** sums road and sidewalk probabilities, with the segmenter and planner otherwise unchanged.
- **Run 14** additionally ranks similarly supported arcs by goal direction.

### 3. Goal-aware tight-turn recovery (Run 15, final model)

Starting from Run 13, the recovery stage checks whether the goal is more than 1 m away and 48° to 150° off the forward axis. If so, it evaluates three tighter arcs on the goal side, modeled with a kinematic bicycle model. If one of them has sufficient visible pavement and the learned waypoints turn too weakly, the stage replaces the waypoints with a 0.80 m/s turn. The maneuver is encoded in the waypoints themselves, so the course's fixed PD controller executes it: the second waypoint sets the speed and the bearing of the fifth sets the yaw rate.

### 4. ONNX graph composition (Runs 12–17)

Runs 12–17 do not retrain the network. Each one exports a new ONNX file. Run 12 exports the full PyTorch module, and later runs modify or extend the parent run's frozen ONNX graph. Each graph is validated with the ONNX checker. For Runs 14–17 the composed graph's waypoints are also compared against the eager PyTorch planner to within 1 mm. This kept every candidate a self-contained file that the course's unchanged `evaluate.py` and `onnx_policy.py` could score directly.

## Key findings

**Which pixels count as pavement? (Runs 12 → 13).** With the segmenter weights and planner fixed, adding road probability to sidewalk probability raised successes from 14 to 35 and reduced collision routes from 31 to 3. A probe of sampled poses from all 29 Run 10 collision routes explains why: road was the most probable class at the route center in every case, with median route-center probabilities of 0.994 for road and 0.004 for sidewalk. The sidewalk class alone gave the planner almost no signal on those parts of the routes.

**Ranking alone does not fix stalls (Runs 13 → 14).** Ranking arcs by goal direction finished the same 35 routes and recovered none of the 9 routes on which Run 13 stalled. On those routes the robot traveled 0.49–1.80 m in its final five seconds without advancing along the route, while the goal lay roughly 89°–115° to its right. None of the existing arcs was tight enough.

**Tighter turns trade progress for clearance (Runs 13 → 15).** Adding the recovery maneuver finished 4 of the 9 stalled routes. Across all 53 routes, Run 15 gained seven successes and lost two, a net gain of five. Both lost routes (`dev_8am_1` and `dev_8am_3`) became collisions: the tighter turn sometimes left too little space on the inside of the bend.

**Heading augmentation has a small effect (Runs 8 → 9).** From the same parent checkpoint, simulated heading errors of up to 12° raised successes from 15 to 16, and both models recorded 31 collision routes.

**Model selection.** Run 16 recorded three fewer collision routes than Run 15 but reached four fewer goals. Evaluated in the same runtime, Runs 15 and 17 reached exactly the same 40 goals with eight collision routes each. I selected Run 15.

## Failure analysis

Of the 13 routes the final model fails, 8 end in a collision, 3 in a no-progress timeout, and 2 outside the sidewalk. The frames below come from replays of the final ONNX model with the evaluator's video output. The white line is the reference route, green shows the predicted waypoints, orange shows the commanded arc, and the inset shows the goal image.

| | |
|---|---|
| <img src="docs/figures/collision.jpg" width="440" alt="Simulator replay of dev_8am_1: the commanded arc cuts across a planting bed"> | **Collision (`dev_8am_1`).** At 1.0 s the robot is moving at 1.23 m/s, and the commanded arc cuts across the planting bed to the left of the reference route. The evaluator records a collision at 1.92 s. The turn leaves too little space at the inside edge of the bed. |
| <img src="docs/figures/no-progress.jpg" width="440" alt="Simulator replay of dev_dark_7: the robot faces the street near the goal"> | **No progress (`dev_dark_7`).** At 13.0 s the robot is 2.3 m from the goal. By 17.0 s it faces the street, has slowed to 0.07 m/s, and is 2.6 m away. With almost straight steering, it fails to get back onto the approach shown in the goal image. |
| <img src="docs/figures/sidewalk-exit.jpg" width="440" alt="Simulator replay of dev_hill_0: the predicted path extends onto the roadway near a crosswalk"> | **Sidewalk exit (`dev_hill_0`).** At 14.8 s the robot faces the roadway near a crosswalk, 4.7 m from the goal, and its predicted path extends onto the asphalt. It leaves the sidewalk at 15.15 s. A surface that looks paved gives the model little indication of where the permitted sidewalk ends. |

The full report, including the experiment write-ups, is in [`docs/report.pdf`](docs/report.pdf).

## Limitations

- **Simulation only.** The model was evaluated in a 3D Gaussian splatting reconstruction of real scenes. It has not been tested on hardware, and the reconstruction does not capture every sensor or dynamics effect of the real robot.
- **Development-set selection.** The development routes were used both to compare variants and to select the final model, so the reported success rate is likely an optimistic estimate of performance on new routes.
- **Simulator nondeterminism.** The simulator is mostly but not entirely deterministic. A later re-run of Run 15 also reached 40 of 53 goals, but two routes swapped outcomes (`dev_8am_9` and `dev_dark_13`). Differences of one or two routes between runs should not be over-interpreted.
- **Hand-tuned geometry.** The planners rely on hand-set thresholds, a flat-ground projection, and a single segmented frame. The segmenter was trained on Cityscapes driving imagery, not on sidewalk-robot footage.

## Repository structure

```
code/                     Source for every run (see code/README.md for a module map)
  train.py, dataset.py,   Course starter files that I completed or extended
  vint.py, vint_net.py,
  export_onnx.py
  *_planner.py            Planner stages (PyTorch, exported to ONNX)
  *_graph.py              ONNX graph composition onto a frozen parent model
  run_*_trial.py          Build-and-evaluate entry points for Runs 8-17
  diagnostics/            Standalone inspection scripts
  experiments/            Exact source archives used on Colab for each run
  navigation_colab.ipynb  Colab training and evaluation notebook
results/                  Raw evaluator output for the baseline and Runs 1-17
docs/report.pdf           Project report
docs/figures/             Failure-analysis frames
tools/                    Script that rebuilds the result tables
```

## Reproducing the experiments

This repository contains only my code and results. The simulator, benchmark scenes, pretrained ViNT weights, robot data, and unmodified starter code belong to the course and are not redistributed here.

1. Clone the public course repository, [UCLAdeepvision/CS163-Projects-2026Fall](https://github.com/UCLAdeepvision/CS163-Projects-2026Fall), and follow `nav-project/README.md` to download the course data and run `unpack_files.py` and `check_setup.py`.
2. Copy this repository's `code/` folder into `nav-project/mini-project-nav/code/`, replacing the five starter files listed above.
3. Install the dependencies with `pip install -r requirements.txt`. This list contains the course's packages plus `transformers` and `pandas`. The SegFormer checkpoint is downloaded from Hugging Face at a pinned revision.
4. Train the learned runs with `code/train.py`. For example, Run 6 continues from Run 4:

   ```sh
   python code/train.py --data data/processed --out runs/decoder_head_turn25_goalxy \
       --train-mode decoder_head_goalxy --init-checkpoint runs/decoder_head_turn25/best.pt \
       --turn-fraction 0.25 --lateral-weight 1 --lr 1e-4 --batch 64 --epochs 4
   ```

5. Build and score the planner runs with the matching `code/run_*_trial.py --drive <nav-project folder>` script. These scripts expect the parent runs in `<nav-project folder>/runs/`, using the directory names in [`results/README.md`](results/README.md).
6. Score any exported model with the course evaluator:

   ```sh
   python evaluate.py --policy code/onnx_policy.py --onnx submission.onnx --benchmark dev
   ```

Training requires a GPU. The included Colab notebook is configured for a T4.

## Acknowledgments

- **Course materials.** The simulator, development benchmark, robot data, pretrained ViNT weights, evaluator, PD controller, and starter code were provided by the UCLA CS 163 course staff.
- **ViNT.** D. Shah, A. Sridhar, N. Dashora, K. Stachowicz, K. Black, N. Hirose, and S. Levine, "ViNT: A Foundation Model for Visual Navigation," CoRL 2023.
- **SegFormer.** E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, and P. Luo, "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers," NeurIPS 2021. This project uses the [`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024) checkpoint under the NVIDIA Source Code License for SegFormer, which permits non-commercial research and evaluation use. See [`code/SEGFORMER_LICENSE.txt`](code/SEGFORMER_LICENSE.txt).
- **Cityscapes.** M. Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding," CVPR 2016.

## License

My original code, results, and documentation in this repository are released under the [MIT License](LICENSE).

The MIT License does not extend to third-party material. `code/train.py`, `code/dataset.py`, `code/vint.py`, `code/vint_net.py`, and `code/export_onnx.py` extend the UCLA CS 163 starter code, and the portions written by the course staff remain subject to the course's terms. Copies of these files inside `code/experiments/` follow the same terms. The SegFormer checkpoint is not included in this repository. It is downloaded at runtime and remains under the NVIDIA Source Code License for SegFormer ([`code/SEGFORMER_LICENSE.txt`](code/SEGFORMER_LICENSE.txt)), which permits non-commercial research and evaluation use only.
