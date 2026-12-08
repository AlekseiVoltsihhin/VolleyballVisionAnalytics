# Physics-based ball speed estimation

Experimental prototype for beach volleyball: estimate the speed of a near-net attack from a single calibrated camera. Original tracking scripts are unchanged.

## Setup and usage

Run from the shared parent directory `object_detection/ball_tracking` (not from `ball_speed_estimation/`) in the IDS Python environment. Dependencies: numpy, pandas, scipy, opencv-python; video mode additionally needs ultralytics, torch, joblib and scikit-learn==1.7.2 (the version used to train the saved Random Forest). The existing `ball_detection/weights/ball_visible_rf.pkl` is needed for video mode. Ultralytics may download `yolo11m.pt` on first use. Supply the actual clip locally; videos and generated outputs are not committed.
```cmd
python ball_speed_estimation/infer_ball_speed.py data/clips/match_003_2437_2440.mp4 --match-id 003
python ball_speed_estimation/infer_ball_speed.py speed_outputs/match_003_2437_2440_predictions.csv --match-id 003 --max-gap 2
python ball_speed_estimation/test_batch.py --max-pairs 3 --output speed_outputs/speed_results.csv
```

The first command runs YOLO + Random Forest and saves the raw coordinates and speed result in `speed_outputs/`. The second reuses the saved coordinates without running YOLO, with optional interpolation; it also works with manual annotation CSVs. `--max-gap` accepts 0 (default), 1 or 2. Interpolated samples are flagged in a separate CSV, and result JSON includes their count among fitted observations. Create `speed_outputs/` first if running the batch command alone. The third command processes annotation CSVs in `data/annotations/`. `--max-pairs 1` is the frozen baseline; `3` permits fallback to two additional pairs when earlier pairs fail physical checks. `null` in result JSON means no accepted reconstruction, not absence of an attack.

## Method and input contract

The model computes motion features and contact scores, selects candidate contact pairs and fits a ballistic trajectory under geometric and physical constraints using numerical optimization. The initial velocity gives the estimated attack speed in km/h. Assumes fixed camera, 1920x1080, 50 FPS, one sample every three frames (including invisible frames), clip-relative timestamps, columns `frame_idx`, `timestamp_sec`, `ball_visible`, `ball_x`, `ball_y`. Coordinates must be finite when visible. Do not remove invisible rows. Select calibration for the actual camera view; the four match-specific calibrations are preliminary and manually derived. Match 003 net height is provisionally 2.24 m. The model assumes an attack near the net crossing the net with no intermediate contact before landing; it does not classify contact types or segment a full match. `params` contains x0,y0,z0,vx,vy,vz with positive z downward. `attack_to_impact_s` measures estimated hit to impact; legacy `flight_duration_s` measures first fitted observation to impact.

## Experiments

Manual annotation inputs: 5/5 development clips produced accepted reconstructions; the original frozen approach produced 7/14 on additional clips in the initial test. After exploring alternative pairs, the local Windows test produced 10/14 accepted reconstructions. The latter is not an independent validation of the improved model. At least one accepted reconstruction selected a block contact rather than the intended attack.

Four selected clips were tested end-to-end on Windows:

| Clip | Visible samples | Manual-coordinate estimate (km/h) | Video, no interpolation | Video, max gap 2 |
| --- | ---: | ---: | --- | --- |
| match_001_423_425 | 6/34 | 80.68 | no result | no result |
| match_002_1290_1293 | 2/50 | 58.69 | no result | not tested |
| match_003_2437_2440 | 14/50 | 39.20 | no result | 37.40 km/h |
| match_004_933_936 | 16/50 | 70.05 | no result | no result |

For match 003 the YOLO-only ablation returned the same number of detections (14/50). Interpolation added 12 samples, six of which were used in the ten-point fit. The 4.59% difference between speed estimates is not a measured speed error. No ground-truth speed measurements were available. RMSE is image-space reprojection error, not speed accuracy; interpolation can obscure contacts and reduce apparent residuals. Results may vary with numerical library versions. Low detection coverage, incorrect event selection, preliminary calibration and monocular depth ambiguity limit reliability. The first clip's reported video frame count also differed from the number decoded.

Reproduce the additional experiments:

```cmd
python ball_speed_estimation/infer_ball_speed_ablation.py data/clips/match_003_2437_2440.mp4 --match-id 003 --no-rf
python ball_speed_estimation/interpolation_experiment.py speed_outputs/match_003_2437_2440_predictions.csv --match-id 003
```
