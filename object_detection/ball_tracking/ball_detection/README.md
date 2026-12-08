# Volleyball Vision Analytics: Ball Tracking & Visibility Detection

This module implements **Goal 2** of the **Volleyball Vision Analytics** project: tracking the volleyball's frame-by-frame position, calculating pixel-level ball speed (`px/s`) during active rallies, and classifying ball visibility (`ball_visible`: `1` vs. `0`) in beach volleyball broadcasts (*Beach Volleyball World*).

---

## 1. Pipeline Architecture (How It Works)

Because a volleyball is small, fast-moving, and frequently blurred or occluded against sand and crowds, the pipeline breaks the problem into five modular steps:

1. **Clip Acquisition & Manual Annotation (`scripts/ball_speed_video.py`):**
   Short active-rally segments (2–5 seconds) are downloaded from YouTube via `yt-dlp` and `ffmpeg`, then sampled every `0.06s` in an interactive OpenCV annotator. Left-clicking records `(ball_x, ball_y)` with `ball_visible = 1`; pressing `n` marks the ball as occluded/out-of-frame (`ball_visible = 0`).

2. **Speed & Trajectory Calculation:**
   Between consecutive frames where the ball is visible in both steps (`ball_visible == 1` and `ball_visible.shift(1) == 1`), the script computes Euclidean displacement (`dist_px`) and instantaneous pixel velocity (`speed_px_per_sec = dist_px / dt`).

3. **Dual-Patch Extraction (`scripts/train_ball_model.py`):**
   For each annotated frame, two concentric patches are cropped around `(ball_x, ball_y)`: an **inner patch (`24×24`, `inner_half=12`)** focused tightly on the ball, and an **outer patch (`64×64`, `outer_half=32`)** capturing local background context (sand, net, crowd). On frames where `ball_visible = 0`, forward/backward-filled (`ffill().bfill()`) last-known coordinates anchor the crop.

4. **Leakage-Free Visual & Motion Feature Engineering:**
   From each BGR/HSV patch pair and the previous grayscale frame, we compute **11 tabular features**:
   * `rel_x`, `rel_y` — normalized patch coordinates relative to frame dimensions.
   * `inner_mean`, `inner_std` — inner patch grayscale brightness and texture variance.
   * `contrast_val`, `contrast_sat`, `inner_sat` — HSV brightness/saturation contrast between the inner ball region and surrounding background.
   * `lap_var`, `grad_mag` — Laplacian variance (sharpness/blur) and mean Sobel gradient magnitude.
   * `motion_mean`, `motion_max` — frame-to-frame pixel difference inside the inner patch (replacing coordinate-derived velocity to prevent target leakage).

5. **ML Visibility Classification (`scripts/train_ball_model.py`):**
   A regularized `RandomForestClassifier` (`n_estimators=300`, `max_depth=8`, `min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced"`) trained on the 11 features predicts whether the ball is visible (`1`) or not (`0`).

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

## 3. Dataset, Modernization & Final Results

### Key Problems Solved (Prototype -> Final Model)
* **Eliminated Coordinate Leakage:** Removed `speed_px_per_sec`, `dx_prev`, and `dy_prev` (which depended on manual clicks) and replaced them with raw pixel-level frame differences (`motion_mean`, `motion_max`).
* **Upgraded Patch Representation:** Replaced the single `96×96` grayscale crop with a dual inner/outer BGR+HSV patch design to measure ball-vs-background contrast.
* **Expanded Dataset & Reproducible Splitting:** Scaled from 5 clips (234 frames) to **19 active-rally clips** across 4 matches (`match_001`–`match_004`), split strictly at the clip level (13 train / 6 test, `seed=42`) to prevent temporal frame leakage.
* **Regularization:** Constrained tree depth (`max_depth=8`) and leaf size (`min_samples_leaf=5`) to prevent overfitting on small clip counts.

### Evaluation Progression (Test Split)

| Model Version | Clips (Train/Test) | Accuracy | Macro F1 | Class 0 Recall (not visible) | Class 1 Recall (visible) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline (`visible = 1`) | 5 total | 0.52 | 0.34 | 0.00 | 1.00 |
| Prototype (96×96 Gray Patch + RF) | 5 total | 0.55 | 0.41 | 0.06 | 1.00 |
| **Final (Dual HSV Patch + Pixel Motion + Reg. RF)** | **13 / 6 ($n = 284$)** | **0.99** | **0.98** | **1.00** | **0.98** |

* **Confusion Matrix Summary ($n = 284$):** `93/93` non-visible frames correctly rejected (`0` false positives) and `187/191` visible frames correctly detected (`1.00` precision on class `1`).
* **Top Feature Importances:** `motion_mean` (`0.356`), `motion_max` (`0.285`), `inner_mean` (`0.120`), confirming the model relies on visual motion and brightness rather than memorizing screen coordinates (`rel_x = 0.010`, `rel_y = 0.077`).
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