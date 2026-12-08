# Volleyball Vision Analytics

[![requirements.txt](https://img.shields.io/badge/requirements.txt-Open%20%2F%20Download-2EA44F?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#quick-install)
[![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF?style=for-the-badge)](#2-tools--tech-stack)
[![PyTorch](https://img.shields.io/badge/PyTorch-R3D--18-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](#2-tools--tech-stack)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](#3-how-we-classify-high-level-overview)

**Group:** F11  
**Authors:** Erik Savtšuk, Demjan Volõnski, Aleksei Voltšihhin  
**Course:** LTAT.02.002 Introduction to Data Science (University of Tartu, Autumn 2026)

> **Quick Install:** View or download [`requirements.txt`](requirements.txt) and install all project dependencies with one command:
> ```bash
> pip install -r requirements.txt
> ```

> **Status:** experimental research prototype built from a single broadcast camera (no radar, no physical sensors). It is not a production-ready system.

---

## 1. Project Goal & Motivation

Manual analysis of beach volleyball matches is slow and repetitive. **Volleyball Vision Analytics** is an end-to-end computer-vision and machine-learning pipeline that processes YouTube broadcast footage (*Beach Volleyball World*, `1920×1080`, `30/50 fps`) to automate four core analytics tasks:

1. **Goal 1 — Referee Pose & Gesture Detection (`referee_detection/`):**
   Detect and classify the referee's point-awarding arm gestures (`none`, `point_left`, `point_right`).
2. **Goal 2 — Ball Tracking, Visibility & Speed (`ball_tracking/`):**
   Track frame-by-frame ball coordinates during active rallies, calculate pixel-level ball speed (`px/s`), and classify whether the ball is visible (`1`) or occluded/blurred/out of frame (`0`).
3. **Goal 3 — Automatic Rally End Detection (`video_classification/`):**
   Automatically identify rally endings in full-length match recordings and generate structured timestamps for automated score tracking, highlight generation, and match analysis.
4. **Goal 4 — Physics-Based 3D Ball Speed Estimation:**
   Convert 2D ball coordinates into a real-world attack speed (`km/h`) by reconstructing the 3D ball trajectory on an `8×16 m` court model.

---

## 2. Tools & Tech Stack

| Stage | Tools & Libraries | Role in the Project |
| :--- | :--- | :--- |
| **Video Acquisition** | `yt-dlp`, `ffmpeg` | Download and cut specific match and rally segments directly from YouTube. |
| **Annotation & Vision** | `OpenCV` (`cv2`) | Interactive hotkey/mouse-click annotators, video preprocessing, `96×96` grayscale patch feature extraction, and camera calibration. |
| **Detection & Pose Estimation** | `Ultralytics` (`YOLO11m`, `YOLO11n-pose`) | Detect the ball on broadcast frames (`imgsz=1280`) and extract upper-body referee keypoints (shoulders, elbows, wrists). |
| **Deep Learning** | `PyTorch`, `Torchvision` (`R3D-18`) | Transfer learning with a pretrained 3D convolutional neural network for spatiotemporal feature extraction. |
| **Data & Modeling** | `pandas`, `NumPy`, `scikit-learn` | Tabular feature engineering, grouped cross-validation, `RandomForestClassifier` training, classification metrics, and model evaluation. |
| **Physics & Optimization** | `SciPy` (Savitzky–Golay, `SLSQP`) | Event detection and constrained 3D trajectory fitting for ball speed estimation. |
| **Serialization & Plots** | `joblib`, `Matplotlib` | Save/load trained `.pkl` model bundles and generate evaluation/poster visualizations. |

---

## 3. How We Classify (High-Level Overview)

The project combines **classical machine learning** (compact tabular features + Random Forests), **deep learning through transfer learning** (a frozen pretrained video network with a small trained head), and a **physics-based model** (no learning) for ball speed. We deliberately avoid training heavy end-to-end video neural networks from scratch on limited data.

1. **Data Collection & Labeling:**
   * **Referee / ball:** Match clips are sampled at fixed intervals (`0.5s` for 3-minute referee clips; `0.06s` for 2–3s ball rally clips) and labeled using custom OpenCV tools into structured `.csv` datasets.
   * **Rally end:** Six full-length matches were manually annotated with rally-ending timestamps. Each rally ending produces four overlapping `2.5s` positive clips; negative clips are randomly sampled from intervals without rally endings. Every clip contains `16` RGB frames at `112×112` resolution.
2. **Feature Extraction:**
   * **Referee signals:** A spatial heuristic isolates the referee stand in the upper-right region of the frame; `YOLO11n-pose` extracts 6 arm-geometry features (elbow angles and wrist offsets relative to shoulders).
   * **Ball visibility:** OpenCV crops a `96×96` grayscale patch around the ball position (or last known position when occluded) to compute brightness, contrast, Sobel gradient magnitude, Laplacian variance, and frame-to-frame motion deltas.
   * **Rally end:** `R3D-18` pretrained on Kinetics-400 extracts a `512`-dimensional spatiotemporal feature vector per clip. The backbone stays **frozen**, and features are **cached** to avoid repeated GPU-intensive extraction.
3. **Classification & Imbalance Handling:**
   * **Referee / ball:** **`RandomForestClassifier`** with `class_weight="balanced"` handles skewed class distributions (especially referee signals, where `none` accounts for `95.8%` of active frames). Missing feature values (`NaN`) are imputed strictly with **training-set medians**.
   * **Rally end:** Only the binary classification head (`1,026` trainable parameters) is trained, using the **Adam** optimizer and **Cross-Entropy Loss**. Hyperparameter optimization covers batch size, learning rate, and weight decay.
   * **Full-match inference (rally end):** `2.5s` sliding windows with a `0.5s` stride; **probability-weighted temporal merging** reduces duplicate predictions and **high-confidence recovery** restores additional potential events.
   * **Ball speed (physics, no ML):** the camera is calibrated to the `8×16 m` court; contact events are found with Savitzky–Golay smoothing and a combined contact score; the 3D trajectory is fitted as projectile motion under gravity (`g = 9.81 m/s²`) with constrained `SLSQP` optimization, and speed is `v = 3.6 · √(vx² + vy² + vz²)` in `km/h`. Both a CSV mode and a fully automatic video mode are supported, with optional linear interpolation for short gaps (up to 2 consecutive missing observations).
4. **Leakage-Free Evaluation:**
   To avoid temporal leakage between adjacent video frames, data is split strictly by groups—`StratifiedGroupKFold` over 30-second windows for referee clips and `GroupShuffleSplit` by `clip_id` for ball clips. For rally end detection the split is chronological: Matches 01–04 and the first half of Match 05 for training, the second half of Match 05 for validation, and Match 06 for independent testing; clips crossing the split boundary are excluded. Because accuracy alone is misleading on imbalanced classes, we evaluate classifiers using **Macro F1**, per-class **Precision/Recall**, **confusion matrices**, and a separate zero-signal intro control clip (`match_001_60_180`) to check false positives. Rally endings are scored with **Temporal F1**, **Precision**, and **Recall** using a `±3s` tolerance and one-to-one event matching. Ball speed is evaluated by **reprojection RMSE (px)**, and we report **reconstruction success rates** separately from speed accuracy (no radar ground truth is available).

---

## 4. Repository Structure
 
```text
VolleyballVisionAnalytics/
├── README.md                               # Project overview & setup guide (this file)
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Excludes raw videos, .pt weights, and cache files
├── img.png, img_1.png, img_2.png, img_3.png  # Result screenshots used in this README
├── object_detection/
│   ├── ball_tracking/
│   │   ├── ball_detection/                 # Ball detection & visibility module
│   │   │   ├── README.md                   # Ball module documentation
│   │   │   ├── ball_speed_video.py         # Clip downloader + mouse-click ball annotator
│   │   │   ├── infer_ball_video.py         # YOLO11m ball tracking + visibility inference on video
│   │   │   ├── train_ball_model.py         # OpenCV patch features + RF training
│   │   │   ├── weights/                    # Trained ball visibility model bundle
│   │   │   └── yolo11m.pt, yolo11n.pt, yolo11x.pt  # Pretrained YOLO11 detection weights
│   │   ├── ball_speed_estimation/          # Physics-based 3D ball speed module
│   │   │   ├── README_speed.md             # Speed module documentation
│   │   │   ├── camera_calibration_provisional.json  # Court calibration (image → 8×16 m court)
│   │   │   ├── event_detection.py          # Attack/impact event detection
│   │   │   ├── speed_estimation.py         # 3D trajectory fit (SLSQP) and speed in km/h
│   │   │   ├── infer_ball_speed.py         # Speed estimation from CSV / video input
│   │   │   ├── infer_ball_speed_ablation.py  # Ablation experiment (with/without Random Forest)
│   │   │   ├── interpolation_experiment.py   # Experiment with interpolating missing detections
│   │   │   └── test_batch.py               # Batch run over multiple clips
│   │   └── data/
│   │       ├── annotations/                # Annotated ball CSVs (*_ball_df.csv)
│   │       └── clips/                      # Local ball rally clips (ignored by Git)
│   └── referee_detection/
│       ├── README.md                       # Referee module documentation
│       ├── scripts/
│       │   ├── referee_df_video.py         # Clip downloader + hotkey referee annotator
│       │   ├── train_referee_model.py      # YOLO11n-pose features + RF training
│       │   ├── infer_referee_video.py      # Referee signal inference on video
│       │   ├── yolo11m-pose.pt, yolo11n-pose.pt  # Pretrained YOLO11 pose weights
│       │   └── data/
│       │       ├── annotations/            # Annotated referee CSVs (*_referee_df.csv)
│       │       ├── clips/                  # Local referee clips (ignored by Git)
│       │       └── referee_rois.json       # Referee stand ROI definitions
│       └── weights/
│           └── referee_rf.pkl              # Trained referee signal model bundle
└── video_classification/                   # Automatic rally end detection module
    ├── data/
    │   ├── raw_videos/                     # Full-length match recordings (ignored by Git)
    │   ├── labels/                         # Manual rally-ending timestamps
    │   ├── clips/                          # Generated positive/negative 2.5s clips
    │   └── predictions/                    # Predicted rally-end timestamps per match
    ├── weights/                            # Model v7 files (model_v7.csv, model_v7.json)
    └── scripts/
        ├── mark_videos.py                  # OpenCV tool for manual rally-end annotation
        ├── generate_single_video_dataset.py # Builds positive/negative clips from one match
        ├── video_tensor_dataset.py         # PyTorch dataset (16 RGB frames, 112×112)
        ├── train.py                        # Trains the classification head on cached features
        ├── predict.py                      # Sliding-window full-match inference + postprocessing
        ├── evaluate_predictions.py         # Temporal F1 / Precision / Recall (±3s matching)
        ├── video_review_prediction.py      # Visual review of detected rally endings
        ├── optimize_training.py            # Hyperparameter search (batch size, LR, weight decay)
        └── optimize_predictions.py         # Tuning of temporal merging & recovery thresholds
```

## 5. Video Sources

| # | Match / Clip           | Link                                                     |
|:--|:-----------------------|:---------------------------------------------------------|
| 1 | FRA vs SWE (Saquarema) | [Link](https://youtu.be/kgWWtrI9D-8?si=0Kpf2dkFr_Ivm5nR) |
| 2 | ARG vs GER (Adelaide)  | [Link](https://www.youtube.com/watch?v=8vfhH54ZOG0)      |
| 3 | USA vs SUI (Saquarema) | [Link](https://www.youtube.com/watch?v=oP94S0rCl8E)      |
| 4 | SWE vs NOR (Ostrava ) | [Link](https://youtu.be/OwwwaKYC4RY?si=cBnXERyg67OSBlvG)      |

## 6. Results

### Referee Gesture Detection (`YOLO11n-pose` + Random Forest)
| Point Left (`point_left`) | Point Right (`point_right`) |
|:-------------------------:|:---------------------------:|
| ![Point Left](img_2.png)  |  ![Point Right](img_1.png)  |

Accuracy **0.89**, Macro F1 **0.59** (clip-level split, `seed=42`). The gap reflects the strong class imbalance: `none` dominates the sampled frames. A `NOT VISIBLE` fallback status is used when the camera leaves the referee, so median imputation does not produce a false `none`.

### Ball Tracking & Visibility (`YOLO11m` + Random Forest)
![Ball Trajectory](img_3.png)

`19` annotated clips; visibility classifier: Macro F1 **0.98**, Accuracy **0.99**. `YOLO11m` runs at `imgsz=1280`, which was chosen over `1920` for a better speed/accuracy trade-off and fewer false detections on round objects such as players' knees.

### Automatic Rally End Detection (R3D-18 + Temporal Postprocessing)

Previous validation results of **Model v6**, obtained on one validation match containing `79` manually annotated rally endings, **before the dataset was expanded to six matches**. These are *not* independent test results and *not* results of the latest model; they will be updated.

### Automatic Rally End Detection (R3D-18 + Temporal Postprocessing)

Previous validation results of **Model v6**, obtained on one validation match containing `79` manually annotated rally endings, **before the dataset was expanded to six matches**. These are *not* independent test results and *not* results of the latest model; they will be updated.

| Metric | Value |
| :--- | :--- |
| Temporal F1-score | `0.8462` |
| Precision | `85.71%` |
| Recall | `83.54%` |
| True Positives | `66` |
| False Positives | `11` |
| False Negatives | `13` |

![Rally End](img.png)

*Example from the review tool (`review_predictions.py`): a correctly detected rally ending (**True Positive**). The model predicted the clip `34.50s – 37.00s` with `98.21%` confidence, matched to the annotated rally end at `35.46s`. Illustrative example, not a performance metric.*

### Physics-Based 3D Ball Speed Estimation

The table reports **reconstruction success rates** (an admissible 3D reconstruction was found), **not speed accuracy**.

| Input | Successful reconstructions |
| :--- | :--- |
| Manual coordinates, initial development clips | `5/5` |
| Manual coordinates, additional clips | `10/14` |
| End-to-end automatic (`YOLO11m` + Random Forest), no interpolation | `0/4` |
| End-to-end automatic, with interpolation | `1/3` |

Successful automatic case (`match_003_2437_2440`): manual estimate **39.20 km/h** (RMSE `6.64 px`) vs. automatic with interpolation **37.40 km/h** (RMSE `4.70 px`). The `1.80 km/h` (`4.59%`) difference compares two model estimates and is **not** an error against ground truth. Interpolation raised the usable observations from `14/50` to `26/50`. Removing the Random Forest did not increase detections (`14/50` either way), so **YOLO detection recall on the fast-moving ball is the main bottleneck**.

### Limitations

* **Ball / speed:** severe motion blur and net occlusion during fast spikes limit detection recall; single-camera 3D reconstruction is ambiguous, ignores aerodynamic drag, and has no radar ground truth.
* **Referee:** strong class imbalance and low contrast between the referee's hand and the sand.
* **Rally end:** limited diversity of training matches, false detections during breaks and similar player movements, and sensitivity to different camera angles and broadcast styles.