import random
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


def extract_patch_features(
    frame_bgr: np.ndarray,
    prev_gray: np.ndarray | None,
    cx: float,
    cy: float,
    outer_half: int = 32,
    inner_half: int = 12,
) -> dict:
    """
    Extracts color, contrast, texture, and pixel-level motion features
    around the candidate ball coordinates (cx, cy).
    """
    h, w = frame_bgr.shape[:2]
    if np.isnan(cx) or np.isnan(cy):
        cx, cy = w * 0.5, h * 0.5

    ix, iy = int(round(cx)), int(round(cy))

    # Outer patch captures local background context (sand, net, crowd)
    x1, y1 = max(0, ix - outer_half), max(0, iy - outer_half)
    x2, y2 = min(w, ix + outer_half), min(h, iy + outer_half)
    outer_bgr = frame_bgr[y1:y2, x1:x2]

    # Inner patch focuses tightly on the expected ball size
    in_x1, in_y1 = max(0, ix - inner_half), max(0, iy - inner_half)
    in_x2, in_y2 = min(w, ix + inner_half), min(h, iy + inner_half)
    inner_bgr = frame_bgr[in_y1:in_y2, in_x1:in_x2]

    if outer_bgr.size == 0 or inner_bgr.size == 0:
        return {}

    outer_gray = cv2.cvtColor(outer_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    inner_gray = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Edge strength (Sobel) and sharpness/blur (Laplacian variance) inside the inner patch
    gx = cv2.Sobel(inner_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inner_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = float(np.mean(np.hypot(gx, gy)))
    lap_var = float(np.var(cv2.Laplacian(inner_gray, cv2.CV_32F)))

    # HSV color statistics: beach volleyballs typically stand out in saturation and brightness
    inner_hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    outer_hsv = cv2.cvtColor(outer_bgr, cv2.COLOR_BGR2HSV)

    inner_sat = float(np.mean(inner_hsv[:, :, 1]))
    outer_sat = float(np.mean(outer_hsv[:, :, 1]))
    inner_val = float(np.mean(inner_hsv[:, :, 2]))
    outer_val = float(np.mean(outer_hsv[:, :, 2]))

    # Frame-to-frame pixel difference to detect real visual motion without coordinate leakage
    if prev_gray is not None:
        prev_inner = prev_gray[in_y1:in_y2, in_x1:in_x2].astype(np.float32)
        if prev_inner.shape == inner_gray.shape:
            diff = np.abs(inner_gray - prev_inner)
            motion_mean = float(np.mean(diff))
            motion_max = float(np.max(diff))
        else:
            motion_mean, motion_max = 0.0, 0.0
    else:
        motion_mean, motion_max = 0.0, 0.0

    return {
        "rel_x": float(cx / max(w, 1)),
        "rel_y": float(cy / max(h, 1)),
        "inner_mean": float(np.mean(inner_gray)),
        "inner_std": float(np.std(inner_gray)),
        "contrast_val": inner_val - outer_val,  # Brightness contrast vs. local background
        "contrast_sat": inner_sat - outer_sat,  # Color saturation contrast vs. local background
        "inner_sat": inner_sat,
        "lap_var": lap_var,
        "grad_mag": grad_mag,
        "motion_mean": motion_mean,
        "motion_max": motion_max,
    }


def extract_ball_features(df: pd.DataFrame, video_path: Path) -> pd.DataFrame:
    """
    Reads annotated frames from a clip and extracts visual features around
    the ball (or last known position when the ball is not visible).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    target_frames = set(df["frame_idx"].astype(int).tolist())
    max_frame = max(target_frames) if target_frames else -1

    # Forward/backward fill missing coordinates so negative samples still have a valid crop region
    last_x = df["ball_x"].ffill().bfill()
    last_y = df["ball_y"].ffill().bfill()
    hint_map = {
        int(row["frame_idx"]): (
            float(row["ball_x"]) if pd.notna(row["ball_x"]) else float(last_x.loc[idx]),
            float(row["ball_y"]) if pd.notna(row["ball_y"]) else float(last_y.loc[idx]),
        )
        for idx, row in df.iterrows()
    }

    feat_rows = {}
    frame_idx = 0
    prev_gray = None

    try:
        while frame_idx <= max_frame:
            ret, frame = cap.read()
            if not ret:
                break

            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame_idx in target_frames:
                hx, hy = hint_map.get(frame_idx, (np.nan, np.nan))
                feat_rows[frame_idx] = extract_patch_features(frame, prev_gray, hx, hy)

            prev_gray = curr_gray
            frame_idx += 1
    finally:
        cap.release()

    feat_df = pd.DataFrame.from_dict(feat_rows, orient="index")
    feat_df.index.name = "frame_idx"
    return df.merge(feat_df.reset_index(), on="frame_idx", how="left")


def get_random_clip_splits(
    annotations_dir: Path,
    clips_dir: Path,
    test_ratio: float = 0.3,
    seed: int | None = None,
) -> tuple[list[tuple[str, Path, Path]], list[tuple[str, Path, Path]]]:
    """
    Automatically discovers all valid CSV + MP4 pairs and splits unique clips
    into train and test sets to prevent temporal data leakage between frames.
    Set seed=None for a fresh random split on every run, or an int (e.g. 42) for reproducibility.
    """
    valid_clips = []
    for csv_path in sorted(annotations_dir.glob("*_ball_df.csv")):
        clip_id = csv_path.name.replace("_ball_df.csv", "")
        vid_path = clips_dir / f"{clip_id}.mp4"
        if vid_path.exists():
            valid_clips.append((clip_id, csv_path, vid_path))
        else:
            print(f"[SKIP] {clip_id}: missing video file {vid_path.name}")

    if len(valid_clips) < 2:
        raise RuntimeError("At least 2 valid CSV + MP4 pairs are required for train/test split.")

    rng = random.Random(seed)
    rng.shuffle(valid_clips)

    test_count = max(1, int(round(len(valid_clips) * test_ratio)))
    test_clips = valid_clips[:test_count]
    train_clips = valid_clips[test_count:]

    return train_clips, test_clips


def load_clips_df(clips: list[tuple[str, Path, Path]], split_name: str) -> pd.DataFrame:
    """Loads and extracts features for a list of clips and concatenates them into one DataFrame."""
    dfs = []
    for clip_id, csv_path, vid_path in clips:
        d = pd.read_csv(csv_path)
        f = extract_ball_features(d, vid_path)
        f["clip_id"] = clip_id
        dfs.append(f)
        print(f"[{split_name}] {clip_id}: {len(f)} rows | visible={f['ball_visible'].value_counts().to_dict()}")

    df = pd.concat(dfs, ignore_index=True).dropna(subset=["ball_visible"]).copy()
    df["ball_visible"] = df["ball_visible"].astype(int)
    return df


def main():
    scripts_dir = Path(__file__).resolve().parent
    data_dir = scripts_dir.parent / "data"
    annotations_dir = data_dir / "annotations"
    clips_dir = data_dir / "clips"

    # Split unique clips randomly (70% train / 30% test) with fixed seed for reproducibility
    train_clips, test_clips = get_random_clip_splits(
        annotations_dir, clips_dir, test_ratio=0.3, seed=42
    )

    train_df = load_clips_df(train_clips, "TRAIN")
    test_df = load_clips_df(test_clips, "TEST")

    feature_cols = [
        "rel_x",
        "rel_y",
        "inner_mean",
        "inner_std",
        "contrast_val",
        "contrast_sat",
        "inner_sat",
        "lap_var",
        "grad_mag",
        "motion_mean",
        "motion_max",
    ]

    # Compute medians strictly on train_df to avoid leaking test set statistics
    medians = train_df[feature_cols].median()
    X_train, y_train = train_df[feature_cols].fillna(medians), train_df["ball_visible"]
    X_test, y_test = test_df[feature_cols].fillna(medians), test_df["ball_visible"]

    # Regularized Random Forest to reduce overfitting on small clip counts
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("\nConfusion Matrix (test):")
    print(confusion_matrix(y_test, preds, labels=[0, 1]))
    print("\nClassification Report (test):")
    print(classification_report(y_test, preds, labels=[0, 1], zero_division=0))

    # Inspect which visual cues contribute most to the classifier's decisions
    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop Feature Importances:")
    print(importances.round(4))

    # Save model bundle inside ball_detection/weights/
    model_out = scripts_dir / "weights" / "ball_visible_rf.pkl"
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "medians": medians.to_dict(), "features": feature_cols}, model_out)
    print(f"\nModel saved to {model_out}")


if __name__ == "__main__":
    main()