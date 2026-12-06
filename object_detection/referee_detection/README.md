# Volleyball Vision Analytics: Referee Pose & Gesture Detection

This module implements **Goal 1 (Approach 1)** of the **Volleyball Vision Analytics** project: automatically detecting the end of rallies in beach volleyball broadcasts (*Beach Volleyball World*) by classifying the referee's point-awarding arm gestures.

---

## 1. Pipeline Architecture (How It Works)

Instead of running heavy video models across the entire stadium, the pipeline narrows down the problem in clear, modular steps:

1. **Clip Acquisition & Manual Annotation (`scripts/referee_df_video.py`):**
   Match segments are downloaded from YouTube via `yt-dlp` and sampled every `0.5s` in an interactive OpenCV annotator. Hotkeys record `referee_visible` and the ground-truth `signal` (`none`, `point_left`, `point_right`).

2. **Cached ROI Localization (`data/referee_rois.json`):**
   Main broadcast cameras remain mostly fixed during rallies. Once per match, the user scrubs to a clean frame and draws a bounding box around the referee stand (leaving space for extended arms). Coordinates are cached in `referee_rois.json` and reused across all clips from that match. Inside the cropped ROI, the person with the largest bounding box is selected.

3. **Pose Estimation (`YOLO11n-pose`):**
   On the cropped ROI, **`YOLO11n-pose`** extracts COCO upper-body keypoints: shoulders (`5, 6`), elbows (`7, 8`), and wrists (`9, 10`). Low-confidence keypoints (`conf < 0.35`) are masked as `NaN` to suppress skeleton noise.

4. **Scale-Invariant Arm-Geometry Feature Engineering:**
   From the filtered keypoints, we compute **10 geometric features** normalized by shoulder width (`sh_width`) for invariance to camera zoom:
   * `l_elbow_deg`, `r_elbow_deg` — elbow angles in degrees ($0^\circ\text{--}180^\circ$).
   * `l_wrist_above_sh`, `r_wrist_above_sh` — normalized vertical wrist elevation relative to shoulders.
   * `l_wrist_dx_sh`, `r_wrist_dx_sh` — normalized horizontal wrist extension relative to shoulders.
   * `l_elbow_above_sh`, `r_elbow_above_sh` — normalized vertical elbow elevation relative to shoulders.
   * `wrists_dist`, `wrist_asym_y` — normalized distance and vertical asymmetry between wrists.

5. **ML Gesture Classification (`scripts/train_referee_model.py`):**
   A regularized `RandomForestClassifier` (`n_estimators=300`, `max_depth=10`, `min_samples_leaf=4`, `max_features="sqrt"`) with custom class weights (`8.0` for gestures, `1.0` for `none`) and a confidence threshold (`conf_thresh = 0.40`) classifies each frame.

6. **Real-Time Video Inference & Smoothing (`scripts/test_referee_video.py`):**
   During video testing, a sliding-window **`SignalSmoother`** averages class probabilities over `~0.4s` of consecutive frames to eliminate single-frame flicker while visualizing the ROI box, arm skeleton, and predicted signal.

---

## 2. Module Outputs

1. **Structured Annotation Datasets (`data/referee/*_referee_df.csv`):**
   * `match_id`, `clip_start_sec`, `clip_end_sec` — broadcast and segment identifiers.
   * `frame_idx`, `timestamp_sec` — frame index and timestamp within the clip (`0.5s` step).
   * `referee_visible` — binary flag (`1` if referee is visible, `0` otherwise).
   * `x1`, `y1`, `x2`, `y2` — optional bounding-box fields (currently `NaN` in manual CSVs; pose localization is handled by `YOLO11n-pose`).
   * `signal` — target label (`none`, `point_left`, `point_right`, `fault`, `timeout`).

2. **Trained Model Bundle (`weights/referee_rf.pkl`):**
   A serialized `joblib` dictionary containing the trained `RandomForestClassifier`, training-set feature medians (for leakage-free imputation), feature list, and training clip IDs.

---

## 3. Dataset, Modernization & Final Results

### Key Problems Solved (Prototype -> Final Model)
* **Replaced Fragile Spatial Heuristic with Cached ROI:** Cropping around the referee stand (`referee_rois.json`) eliminated background player/spectator interference and improved pose stability.
* **Resolved High `NaN` Rate (~50%) from Broadcast Highlights:** Older annotated clips contained replay/close-up frames where the referee disappeared from the ROI. Dropping frames where both elbow angles are missing (`dropna(how="all")`) cleaned the dataset to **2,040 valid frames** (`1,841` `none`, `115` `point_right`, `84` `point_left`) across **16 gameplay clips** (`match_001`–`match_003`), reducing `NaN` rates to `0–1%` (left elbow) and `4–17%` (right elbow).
* **Upgraded to 10 Scale-Invariant Features:** Normalizing wrist/elbow offsets by shoulder width and adding `wrist_asym_y` + `wrists_dist` made the classifier robust across different matches and zoom levels.
* **Handled Severe Class Imbalance:** Tuning custom class weights (`8.0` for gestures) and lowering `conf_thresh` to `0.40` lifted minority gesture recall from `0.00` to `0.32–0.36` on frame-level evaluation without introducing false positives on the control clip.
* **Added Temporal Smoothing for Inference:** Implemented `SignalSmoother` in `test_referee_video.py` so real-world video predictions trigger cleanly on the peak of a gesture without single-frame jitter.

### Evaluation Progression (Test Split)

| Model Version | Dataset | Accuracy | Macro F1 | Recall (`left` / `right`) | Control Clip `60_180` (`none`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline (`none`) | 5 clips | 0.97 | 0.33 | 0.00 / 0.00 | — |
| Prototype (Heuristic + 6 Raw Features) | 5 clips ($n = 480$) | 0.97 | 0.33 | 0.00 / 0.00 | 240 / 240 (0 FP) |
| **Final (ROI + 10 Norm. Features + `dropna` + Tuned RF)** | **16 clips ($n = 460$)** | **0.89** | **0.59** | **0.36 / 0.32** | **240 / 240 (0 FP)** |

* **Zero Left/Right Confusion:** On the test split, `point_left` (`0.69` precision) and `point_right` (`0.38` precision) are never confused with each other (`0` cross-class errors).
* **Frame-Level vs. Event-Level Recall:** Because gestures last 1–2 seconds, transition frames (raising/lowering the arm) are conservatively predicted as `none`, while the peak of the gesture is reliably captured on video.
---

## 4. Handling Uncertain Situations (Edge Cases)

| Uncertain Situation | Pipeline Behavior | Data Representation |
| :--- | :--- | :--- |
| **Outdoor weather/lighting shifts (sun, clouds, rain)** | Planned HSV Hue-Saturation camera filter ignores brightness/Value shifts to avoid false camera-cut triggers. | Processed normally (`referee_visible = 1`). |
| **Camera cuts to audience, replays, or timeouts** | Manual `n` key during labeling (and planned color-palette filter at inference) flags non-gameplay frames. | `referee_visible = 0`; `signal = none`. |
| **Broadcast cuts to a replay *before* the referee signals** | The model never hallucinates unseen gestures; missed rally ends are recorded as a broadcast coverage limitation. | Counted as a False Negative against true rally-end timestamps. |
| **Missing pose keypoints (`NaN`)** | Missing arm-geometry features are imputed using **training-set medians only** (never full-dataset statistics). | Imputed safely at train/test time without leakage. |
| **Non-signal movements (wiping sweat, adjusting cap, holding pole)** | Controlled via the intro clip (`60_180`) and planned temporal aggregation over 2–5 second windows. | `signal = none` (0 false positives on `60_180`). |

---

## 5. Key Risks & Limitations

* **Severe Class Imbalance:** Actual referee signals occupy only **4.2%** of active match frames (`95.8%` `none`), causing default probability thresholds to favor `none`.
* **Static Single-Frame Features:** A referee signal is a temporal motion; adding frame-to-frame deltas (`diff`) and rolling windows is the top priority for lifting gesture recall.
* **Broadcast Coverage Ceiling:** Directors sometimes cut to player celebrations or replays before the referee raises an arm, creating an unavoidable upper bound on recall.
* **Inherent Reaction Lag:** Referees signal $1\text{--}3\text{ seconds}$ *after* the ball hits the sand; downstream rally-end timestamps must account for this offset.

---