# Volleyball Vision Analytics: Ball Tracking & Visibility Detection

This module implements **Goal 2** of the **Volleyball Vision Analytics** project: tracking the volleyball's frame-by-frame position, calculating pixel-level ball speed (`px/s`) during active rallies, and classifying ball visibility (`ball_visible`: `1` vs. `0`) in beach volleyball broadcasts (*Beach Volleyball World*).

---

## 1. Pipeline Architecture (How It Works)

Because a volleyball is small, fast-moving, and frequently blurred or occluded against sand and crowds, the prototype breaks the problem into five modular steps:

1. **Clip Acquisition & Manual Annotation (`scripts/ball_speed_video.py`):**
   Short active-rally segments (2–3 seconds) are downloaded from YouTube via `yt-dlp` and `ffmpeg`, then sampled every `0.06s` in an interactive OpenCV annotator. Left-clicking records `(ball_x, ball_y)` with `ball_visible = 1`; pressing `n` marks the ball as occluded/out-of-frame (`ball_visible = 0`).

2. **Speed & Trajectory Calculation:**
   Between consecutive frames where the ball is visible in both steps (`ball_visible == 1` and `ball_visible.shift(1) == 1`), the script computes Euclidean displacement (`dist_px`) and instantaneous pixel velocity (`speed_px_per_sec = dist_px / dt`).

3. **Reference Patch Extraction (`scripts/train_ball_model.py`):**
   For each annotated frame, a `96×96` grayscale patch (`half_size = 48`) is cropped around `(ball_x, ball_y)`. On frames where the ball is not visible (`NaN`), forward-filled (`ffill`) last-known coordinates anchor the patch (defaulting to the frame center if no prior position exists).

4. **Visual & Motion Feature Engineering:**
   From each grayscale patch and coordinate sequence, we compute 9 tabular features:
   * `rel_x`, `rel_y` — normalized patch center coordinates relative to frame dimensions.
   * `patch_mean`, `patch_std` — local brightness and contrast.
   * `lap_var`, `grad_mag` — Laplacian variance (sharpness/blur) and mean Sobel gradient magnitude.
   * `speed_px_per_sec`, `dx_prev`, `dy_prev` — frame-to-frame motion deltas.

5. **ML Visibility Classification (`scripts/train_ball_model.py`):**
   A `RandomForestClassifier` (`n_estimators=200`, `class_weight="balanced"`) trained on the extracted features predicts whether the ball is visible (`1`) or not visible (`0`).

> **Planned Next-Stage Enhancements:** Removing coordinate-derived leakage features (`speed_px_per_sec`, `dx_prev`, `dy_prev`) for inference on unannotated videos, adding center-vs-surround contrast features, expanding the dataset with more rally clips, tuning `predict_proba` thresholds, and integrating an automated ball detector/tracker.

---

## 2. Module Outputs

1. **Structured Annotation Datasets (`data/ball/*_ball_df.csv`):**
   * `match_id`, `clip_start_sec`, `clip_end_sec` — broadcast and rally segment identifiers.
   * `frame_idx`, `timestamp_sec` — frame index and timestamp within the clip (`0.06s` step).
   * `ball_visible` — binary target (`1` = ball visible, `0` = occluded, blurred, or out of frame).
   * `ball_x`, `ball_y` — pixel coordinates of the ball center (`NaN` when `ball_visible = 0`).
   * `dist_px`, `speed_px_per_sec` — displacement and velocity between consecutive visible frames (`NaN` across visibility gaps).

2. **Trained Model Bundle (`weights/ball_visible_rf.pkl`):**
   A serialized `joblib` dictionary containing the trained `RandomForestClassifier`, training-set feature medians (for leakage-free imputation), and feature list.

---

## 3. Dataset, Validation & Prototype Results

* **Active Rally Clips (5 short segments):** `match_001_283_286`, `match_001_361_364`, `match_001_423_425`, `match_001_487_490`, `match_001_644_647` — **234 frames total** (`171` visible / `73.1%`, `63` not visible / `26.9%`).
* **Leakage-Free Splitting:** `GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)` grouped by entire `clip_id` so that near-identical consecutive frames (`0.06s` apart) never leak between train and test. Feature medians are fit strictly on the training split.

### Prototype Evaluation (Test Split, $n = 100$)

| Model | Accuracy | Macro F1 | Class 0 Recall (not visible) | Class 1 Recall (visible) |
| :--- | :---: | :---: | :---: | :---: |
| Majority Baseline (`visible = 1`) | 0.52 | 0.34 | 0.00 | 1.00 |
| OpenCV 96×96 Patch + Random Forest | 0.55 | 0.41 | 0.06 | 1.00 |

* **Confusion Matrix Summary:** On the 100-frame test split (`48` not visible, `52` visible), the prototype achieves `1.00` precision on class `0` (`3/3`) and `1.00` recall on class `1` (`52/52`), but misclassifies `45/48` non-visible frames as visible.

---

## 4. Handling Uncertain Situations (Edge Cases)

| Uncertain Situation | Pipeline Behavior | Data Representation |
| :--- | :--- | :--- |
| **Motion blur during hard spikes/serves** | If the ball cannot be reliably localized, the annotator marks it as not visible (`n`) rather than guessing coordinates. | `ball_visible = 0`; `ball_x`, `ball_y`, `speed_px_per_sec = NaN`. |
| **Ball leaves the camera frame (high lob/set)** | Forward-filled (`ffill`) last-known coordinates anchor the `96×96` patch for feature extraction without fabricating positions. | `ball_visible = 0`; speed is not computed across the gap. |
| **Occlusion behind players, net, or referee** | Speed is strictly computed only when `ball_visible == 1` in both the current and previous sampled frames (`valid_step`). | `dist_px` and `speed_px_per_sec` set to `NaN` on reappearance frame. |
| **Missing feature values (`NaN`)** | Missing patch or motion features are imputed using **training-set medians only** (never full-dataset statistics). | Imputed safely at train/test time without leakage. |
| **Small sample size per clip** | Grouping by full `clip_id` ensures evaluation always tests generalization to unseen rally segments. | Strict episode-level train/test separation. |

---

## 5. Key Risks & Limitations

* **Small Sample Size & Class Bias:** With only 234 frames across 5 clips (`73.1%` visible), the Random Forest strongly favors predicting `ball_visible = 1`, resulting in low recall (`0.06`) for class `0`.
* **Prototype Feature Leakage Risk:** In the current baseline, `speed_px_per_sec`, `dx_prev`, and `dy_prev` are derived from manual `ball_x, ball_y` clicks (which only exist when `ball_visible == 1`). These features must be dropped or replaced by an automated tracker before running inference on unseen videos.
* **Pixel-Space Velocity (`px/s`):** Speed is currently measured in image pixels per second rather than real-world meters per second (`m/s`), which depends on camera distance and perspective.
* **Background Clutter:** Static patch statistics (mean, std, gradients) can confuse the ball with bright sand, players, or net tape when the ball disappears.

---

## 6. Folder Structure & How to Run

```text
ball_tracking/
├── README.md                       # Module documentation (this file)
├── scripts/
│   ├── ball_speed_video.py         # YouTube clip downloader + mouse-click OpenCV annotator
│   └── train_ball_model.py         # 96×96 OpenCV patch feature extraction + RF training & evaluation
└── weights/
    └── ball_visible_rf.pkl         # Trained Random Forest model bundle