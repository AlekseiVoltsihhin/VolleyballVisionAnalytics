# Volleyball Vision Analytics

[![requirements.txt](https://img.shields.io/badge/requirements.txt-Open%20%2F%20Download-2EA44F?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#5-setup--quick-install)
[![YOLO11-Pose](https://img.shields.io/badge/YOLO11n--pose-Ultralytics-00FFFF?style=for-the-badge)](#2-tools--tech-stack)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](#3-how-we-classify-high-level-overview)

**Group:** F11  
**Authors:** Erik Savtšuk, Demjan Volõnski, Aleksei Voltšihhin  
**Course:** LTAT.02.002 Introduction to Data Science (University of Tartu, Autumn 2026)

> **Quick Install:** View or download [`requirements.txt`](requirements.txt) and install all project dependencies with one command:
> ```bash
> pip install -r requirements.txt
> ```

---

## 1. Project Goal & Motivation

Manual analysis of beach volleyball matches is slow and repetitive. **Volleyball Vision Analytics** is an end-to-end computer-vision and machine-learning pipeline that processes YouTube broadcast footage (*Beach Volleyball World*) to automate two core analytics tasks:

1. **Goal 1 — Referee Pose & Gesture Detection (`referee_detection/`):**
   Automatically locate rally endings by detecting and classifying the referee's point-awarding arm gestures (`none`, `point_left`, `point_right`).
2. **Goal 2 — Ball Tracking, Visibility & Speed (`ball_tracking/`):**
   Track frame-by-frame ball coordinates during active rallies, calculate pixel-level ball speed (`px/s`), and classify whether the ball is visible (`1`) or occluded/blurred/out of frame (`0`).

---

## 2. Tools & Tech Stack

| Stage | Tools & Libraries | Role in the Project |
| :--- | :--- | :--- |
| **Video Acquisition** | `yt-dlp`, `ffmpeg` | Download and cut specific match and rally segments directly from YouTube. |
| **Annotation & Vision** | `OpenCV` (`cv2`) | Interactive hotkey/mouse-click annotators and `96×96` grayscale patch feature extraction. |
| **Pose Estimation** | `Ultralytics` (`YOLO11n-pose`) | Detect upper-body referee keypoints (shoulders, elbows, wrists) on broadcast frames. |
| **Data & Modeling** | `pandas`, `NumPy`, `scikit-learn` | Tabular feature engineering, grouped cross-validation, and `RandomForestClassifier` training. |
| **Serialization & Plots** | `joblib`, `Matplotlib` | Save/load trained `.pkl` model bundles and generate evaluation/poster visualizations. |

---

## 3. How We Classify (High-Level Overview)

Rather than training heavy end-to-end video neural networks from scratch on limited data, both modules convert video frames into compact tabular features and apply classical supervised learning:

1. **Data Collection & Labeling:**
   Match clips are sampled at fixed intervals (`0.5s` for 3-minute referee clips; `0.06s` for 2–3s ball rally clips) and labeled using custom OpenCV tools into structured `.csv` datasets.
2. **Feature Extraction:**
   * **Referee signals:** A spatial heuristic isolates the referee stand in the upper-right region of the frame; `YOLO11n-pose` extracts 6 arm-geometry features (elbow angles and wrist offsets relative to shoulders).
   * **Ball visibility:** OpenCV crops a `96×96` grayscale patch around the ball position (or last known position when occluded) to compute brightness, contrast, Sobel gradient magnitude, Laplacian variance, and frame-to-frame motion deltas.
3. **Classification & Imbalance Handling:**
   Both tasks use **`RandomForestClassifier`** with `class_weight="balanced"` to handle skewed class distributions (especially referee signals, where `none` accounts for `95.8%` of active frames). Missing feature values (`NaN`) are imputed strictly with **training-set medians**.
4. **Leakage-Free Evaluation:**
   To avoid temporal leakage between adjacent video frames, data is split strictly by groups—`StratifiedGroupKFold` over 30-second windows for referee clips and `GroupShuffleSplit` by `clip_id` for ball clips. Because accuracy alone is misleading on imbalanced classes, we evaluate models using **Macro F1**, per-class **Precision/Recall**, **confusion matrices**, and a separate zero-signal intro control clip (`match_001_60_180`) to check false positives.

---

## 4. Repository Structure

```text
VolleyballVisionAnalytics/
├── README.md                               # Project overview & setup guide (this file)
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Excludes raw videos, .pt weights, and cache files
├── data/
│   ├── ball/                               # Annotated ball CSVs (*_ball_df.csv)
│   ├── referee/                            # Annotated referee CSVs (*_referee_df.csv)
│   └── raw_videos/                         # Local .mp4 clips (ignored by Git)
└── object_detection/
    ├── README.md                           # Overview of vision modules
    ├── ball_tracking/
    │   ├── README.md                       # Ball module documentation
    │   ├── scripts/
    │   │   ├── ball_speed_video.py         # Clip downloader + mouse-click ball annotator
    │   │   └── train_ball_model.py         # OpenCV patch features + RF training
    │   └── weights/
    │       └── ball_visible_rf.pkl         # Trained ball visibility model bundle
    ├── referee_detection/
    │   ├── README.md                       # Referee module documentation
    │   ├── scripts/
    │   │   ├── referee_df_video.py         # Clip downloader + hotkey referee annotator
    │   │   └── train_referee_model.py      # YOLO11n-pose features + RF training
    │   └── weights/
    │       └── referee_rf.pkl              # Trained referee signal model bundle
    ├── ready_models/                       # Pretrained / finalized models for inference
    └── tests/
        └── yolo_tests.ipynb.py             # YOLO verification & testing script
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
| ![Point Left](img_2.png)  |   ![Point Right](img.png)   |

### Ball Tracking & Visibility (`YOLO11m` + Random Forest)
![Ball Trajectory](img_1.png)