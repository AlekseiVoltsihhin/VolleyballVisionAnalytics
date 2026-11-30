from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit


# Extracts basic grayscale visual statistics (intensity, contrast, gradients, blur) from a square patch around (cx, cy).
def patch_features(gray: np.ndarray, cx: float, cy: float, half_size: int = 48) -> dict:
    h, w = gray.shape[:2]
    if np.isnan(cx) or np.isnan(cy):
        cx, cy = w * 0.5, h * 0.5

    x1 = max(0, int(round(cx)) - half_size)
    y1 = max(0, int(round(cy)) - half_size)
    x2 = min(w, int(round(cx)) + half_size)
    y2 = min(h, int(round(cy)) + half_size)

    patch = gray[y1:y2, x1:x2]
    if patch.size == 0:
        return {
            "rel_x": np.nan,
            "rel_y": np.nan,
            "patch_mean": np.nan,
            "patch_std": np.nan,
            "lap_var": np.nan,
            "grad_mag": np.nan,
        }

    patch_f = patch.astype(np.float32)
    gx = cv2.Sobel(patch_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    lap = cv2.Laplacian(patch_f, cv2.CV_32F)

    return {
        "rel_x": float(cx / max(w, 1)),
        "rel_y": float(cy / max(h, 1)),
        "patch_mean": float(np.mean(patch_f)),
        "patch_std": float(np.std(patch_f)),
        "lap_var": float(np.var(lap)),
        "grad_mag": float(np.mean(grad)),
    }


# Reads annotated frames from a video clip, extracts patch features around the ball position, and adds motion deltas.
def extract_ball_features(df: pd.DataFrame, video_path: Path) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    target_frames = set(df["frame_idx"].astype(int).tolist())
    max_frame = max(target_frames) if target_frames else -1

    # For frames where the ball is not visible (NaN), use the last known position as a reference
    last_x = df["ball_x"].ffill()
    last_y = df["ball_y"].ffill()
    hint_map = {}
    for idx, row in df.iterrows():
        f_idx = int(row["frame_idx"])
        hx = row["ball_x"] if pd.notna(row["ball_x"]) else last_x.iloc[idx]
        hy = row["ball_y"] if pd.notna(row["ball_y"]) else last_y.iloc[idx]
        hint_map[f_idx] = (float(hx) if pd.notna(hx) else np.nan, float(hy) if pd.notna(hy) else np.nan)

    feat_rows = {}
    frame_idx = 0
    try:
        while frame_idx <= max_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx in target_frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hx, hy = hint_map.get(frame_idx, (np.nan, np.nan))
                feat_rows[frame_idx] = patch_features(gray, hx, hy, half_size=48)

            frame_idx += 1
    finally:
        cap.release()

    feat_df = pd.DataFrame.from_dict(feat_rows, orient="index")
    feat_df.index.name = "frame_idx"
    feat_df = feat_df.reset_index()
    out = df.merge(feat_df, on="frame_idx", how="left")

    # Add coordinate deltas and speed if not already present
    if "speed_px_per_sec" not in out.columns:
        dt = out["timestamp_sec"].diff()
        dist = np.hypot(out["ball_x"].diff(), out["ball_y"].diff())
        out["speed_px_per_sec"] = np.where(dt > 0, dist / dt, np.nan)

    out["dx_prev"] = out["ball_x"].diff()
    out["dy_prev"] = out["ball_y"].diff()
    return out


# Loads all annotated ball clips, trains a Random Forest visibility classifier, prints test metrics, and saves the model.
def main():
    annotations_dir = Path(__file__).resolve().parent  # ...\data\annotations
    clips_dir = annotations_dir.parent / "clips"  # ...\data\clips

    fragments = [
        (
            "match_001_283_286",
            annotations_dir / "match_001_283_286_ball_df.csv",
            clips_dir / "match_001_283_286.mp4",
        ),
        (
            "match_001_361_364",
            annotations_dir / "match_001_361_364_ball_df.csv",
            clips_dir / "match_001_361_364.mp4",
        ),
        (
            "match_001_423_425",
            annotations_dir / "match_001_423_425_ball_df.csv",
            clips_dir / "match_001_423_425.mp4",
        ),
        (
            "match_001_487_490",
            annotations_dir / "match_001_487_490_ball_df.csv",
            clips_dir / "match_001_487_490.mp4",
        ),
        (
            "match_001_644_647",
            annotations_dir / "match_001_644_647_ball_df.csv",
            clips_dir / "match_001_644_647.mp4",
        ),
    ]

    dfs = []
    for clip_id, csv_path, vid_path in fragments:
        if csv_path.exists() and vid_path.exists():
            d = pd.read_csv(csv_path)
            f = extract_ball_features(d, vid_path)
            f["clip_id"] = clip_id
            dfs.append(f)
            print(f"[OK] {clip_id}: {len(f)} rows | visible={f['ball_visible'].value_counts().to_dict()}")
        else:
            print(f"[SKIP] {clip_id}: check that both CSV and MP4 exist")

    if not dfs:
        raise RuntimeError("No valid ball clip fragments were loaded.")

    full_df = pd.concat(dfs, ignore_index=True).dropna(subset=["ball_visible"]).copy()
    full_df["ball_visible"] = full_df["ball_visible"].astype(int)

    feature_cols = [
        "rel_x",
        "rel_y",
        "patch_mean",
        "patch_std",
        "lap_var",
        "grad_mag",
        "speed_px_per_sec",
        "dx_prev",
        "dy_prev",
    ]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, test_idx = next(splitter.split(full_df, full_df["ball_visible"], groups=full_df["clip_id"]))

    train_df = full_df.iloc[train_idx].copy()
    test_df = full_df.iloc[test_idx].copy()

    medians = train_df[feature_cols].median()
    X_train = train_df[feature_cols].fillna(medians)
    y_train = train_df["ball_visible"]

    X_test = test_df[feature_cols].fillna(medians)
    y_test = test_df["ball_visible"]

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("\nConfusion Matrix (test):")
    print(confusion_matrix(y_test, preds, labels=[0, 1]))
    print("\nClassification Report (test):")
    print(classification_report(y_test, preds, labels=[0, 1], zero_division=0))

    model_out = annotations_dir / "models" / "ball_visible_rf.pkl"
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "medians": medians.to_dict(), "features": feature_cols}, model_out)
    print(f"\nModel saved to {model_out}")


if __name__ == "__main__":
    main()