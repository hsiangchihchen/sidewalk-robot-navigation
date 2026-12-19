# Evaluation results

Every file here was written by the course's `evaluate.py` on the 53-route development benchmark, or by the diagnostic scripts in `code/`. `python tools/summarize_results.py` rebuilds the report's tables from these files.

Each `results.json` has a `summary` (success rate, collision rate) and one record per route with its scene, route ID, `success`, number of `collisions`, elapsed `time`, `path_length`, and the `reason` the episode ended. `log.json`, where present, holds the validation waypoint error after each training epoch and, for runs started from another checkpoint, the parent checkpoint.

## Run directories

| Run | Directory | Parent |
|---|---|---|
| Base | `baseline.json` | Pretrained ViNT |
| 1 | `runs/head_only/` | Pretrained ViNT |
| 2 | `runs/decoder_head/` | Pretrained ViNT |
| 3 | `runs/decoder_head_lat2/` | Pretrained ViNT |
| 4 | `runs/decoder_head_turn25/` | Pretrained ViNT |
| 5 | `runs/decoder_head_turn40/` | Pretrained ViNT |
| 6 | `runs/decoder_head_turn25_goalxy/` | Run 4 |
| 7 | `runs/decoder_head_turn25_goalxy_straight1/` | Run 4 |
| 8 | `runs/decoder_head_goalxy_goal32/` | Run 4 |
| 9 | `runs/decoder_head_goalxy_goal32_yaw12/` | Run 4 |
| 10 | `runs/decoder_head_goalxy_spatial/` | Run 6 |
| 11 | `runs/decoder_head_goalxy_spatial_early/` | Run 6 |
| 12 | `runs/decoder_head_goalxy_sidewalk_mask/` | Run 10 network |
| 13 | `runs/decoder_head_goalxy_road_sidewalk/` | Run 12 |
| 14 | `runs/decoder_head_goalxy_pavement_goal/` | Run 13 |
| **15** | **`runs/decoder_head_goalxy_turn_recovery/`** | **Run 13 (final model)** |
| 16 | `runs/decoder_head_goalxy_turn_clearance/` | Run 13, with Run 15's recovery stage rebuilt in the graph |
| 17 | `runs/decoder_head_goalxy_selective_clearance/` | Run 16 |

## Diagnostics cited in the report

- `runs/decoder_head_goalxy_road_sidewalk/semantic_probe.csv`: segmenter class probabilities at sampled route-center poses. The 29 rows with `driven_run` 10 cover every Run 10 collision route and give the road and sidewalk medians quoted in the report.
- `runs/decoder_head_goalxy_road_sidewalk/no_progress_summary.csv`: the last five seconds of each of Run 13's nine no-progress routes, including distance traveled and goal bearing.
- `runs/decoder_head_goalxy_selective_clearance/run15_same_runtime.json`: Run 15 re-evaluated in the same runtime as Run 17, for the model-selection comparison.
