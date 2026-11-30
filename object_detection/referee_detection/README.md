# Volleyball Vision Analytics: Referee Pose & Gesture Detection

This module implements **Goal 1 (Approach 1)** of the **Volleyball Vision Analytics** project: automatically detecting the end of rallies in beach volleyball broadcasts (*Beach Volleyball World*) by classifying the referee's point-awarding arm gestures.

---

## 1. Pipeline Architecture (How It Works)

Instead of running heavy video models across the entire stadium, the pipeline narrows down the problem in clear, modular steps:

1. **Clip Acquisition & Manual Annotation (`scripts/referee_df_video.py`):**
   Match segments are downloaded from YouTube via `yt-dlp` and sampled every `0.5s` in an interactive OpenCV annotator. Hotkeys record `referee_visible` and the ground-truth `signal` (`none`, `point_left`, `point_right`, `fault`, `timeout`).

2. **Referee Localization (Spatial Heuristic):**
   Main broadcast cameras in beach volleyball remain mostly fixed during play, with the referee stand positioned in the upper-right region of the frame. Rather than tracking every player on the court, the pose extractor selects the highest person in the right-hand region (`centers_x > 0.55 * width`, minimum `centers_y`), falling back to the highest-confidence detection if needed.

3. **Pose Estimation (`YOLO11n-pose`):**
   On annotated frames, a pretrained **`YOLO11n-pose`** model extracts COCO upper-body skeleton keypoints: shoulders (`5, 6`), elbows (`7, 8`), and wrists (`9, 10`).

4. **Arm-Geometry Feature Engineering:**
   From the raw keypoints, we compute 6 geometric features per frame:
   * `l_elbow_deg`, `r_elbow_deg` — elbow angles in degrees ($0^\circ\text{--}180^\circ$).
   * `l_wrist_above_sh`, `r_wrist_above_sh` — vertical wrist elevation relative to shoulders.
   * `l_wrist_dx_sh`, `r_wrist_dx_sh` — horizontal wrist extension relative to shoulders.

5. **ML Gesture Classification (`scripts/train_referee_model.py`):**
   A `RandomForestClassifier` (`n_estimators=300`, `class_weight="balanced"`) trained on the extracted pose features classifies each frame into `none`, `point_left`, or `point_right`.

> **Planned Next-Stage Enhancements:** Adding an HSV color-palette camera-cut filter (to automatically skip replays/close-ups), temporal sliding-window features (`diff` / rolling stats over 2–5 s windows), `predict_proba` threshold tuning, and an annotated `demo_overlay.mp4` visualization for the poster session.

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

## 3. Dataset, Validation & Prototype Results

* **Active Gameplay Clips (5 × 3-minute segments):** `match_001_300_480`, `match_001_900_1080`, `match_001_1320_1500`, `match_001_1500_1680`, `match_001_1800_1980` — **1,800 frames total** (`1,725` `none` / `95.8%`, `45` `point_left` / `2.5%`, `30` `point_right` / `1.7%`).
* **Separate Control Clip:** `match_001_60_180` (`240` pure `none` frames from player introductions), excluded from training and used solely to test for false positives.
* **Leakage-Free Splitting:** `StratifiedGroupKFold(n_splits=4)` grouped by 30-second windows (`clip_id + time_block`) so adjacent frames from the same gesture never leak between train and test. Feature medians are fit strictly on the training fold. *(When scaling to multiple matches, this will be upgraded to a strict match-level split.)*

### Prototype Evaluation (Test Split, $n = 480$)

| Model | Accuracy | Macro F1 | Minority Recall (`left` / `right`) | Control Clip `60_180` (`none`) |
| :--- | :---: | :---: | :---: | :---: |
| Majority Baseline (`none`) | 0.97 | 0.33 | 0.00 / 0.00 | — |
| `YOLO11n-pose` + Random Forest | 0.97 | 0.33 | 0.00 / 0.00 | 240 / 240 (0 false positives) |

* **Pose Keypoint Diagnostic:** `0.0%` missing (`NaN`) rate for `l_elbow_deg` and `r_elbow_deg` across all classes, confirming that low minority recall is driven by severe class imbalance and static single-frame features rather than failed pose detection.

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

## 6. Folder Structure & How to Run

```text
referee_detection/
├── README.md                       # Module documentation (this file)
├── scripts/
│   ├── referee_df_video.py         # YouTube clip downloader + OpenCV hotkey annotator
│   └── train_referee_model.py      # YOLO11n-pose feature extraction + RF training & evaluation
└── weights/
    └── referee_rf.pkl              # Trained Random Forest model bundle