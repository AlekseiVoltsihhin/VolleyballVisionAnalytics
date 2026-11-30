from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from ultralytics import YOLO


# Computes the angle (in degrees) at vertex b formed by segments ba and bc.
def angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    if np.any(np.isnan(a)) or np.any(np.isnan(b)) or np.any(np.isnan(c)):
        return np.nan
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return np.nan
    cos_val = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


# Runs YOLO-Pose on annotated frames to extract upper-body arm geometry features for the referee.
def extract_pose_features(df: pd.DataFrame, video_path: Path, model: YOLO) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    target_frames = set(df["frame_idx"].astype(int).tolist())
    max_frame = max(target_frames) if target_frames else -1

    # COCO keypoints: 5/6 shoulders, 7/8 elbows, 9/10 wrists
    feats_by_frame = {}
    frame_idx = 0

    try:
        while frame_idx <= max_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx in target_frames:
                results = model(frame, verbose=False)[0]
                row_feat = {
                    "l_elbow_deg": np.nan,
                    "r_elbow_deg": np.nan,
                    "l_wrist_above_sh": np.nan,
                    "r_wrist_above_sh": np.nan,
                    "l_wrist_dx_sh": np.nan,
                    "r_wrist_dx_sh": np.nan,
                }

                if results.keypoints is not None and len(results.keypoints.xy) > 0:
                    kps_all = results.keypoints.xy.cpu().numpy()
                    if results.boxes is not None and len(results.boxes.xyxy) > 0:
                        boxes = results.boxes.xyxy.cpu().numpy()
                        h, w = frame.shape[:2]
                        centers_x = 0.5 * (boxes[:, 0] + boxes[:, 2])
                        centers_y = 0.5 * (boxes[:, 1] + boxes[:, 3])
                        right_mask = centers_x > (w * 0.55)
                        if np.any(right_mask):
                            cand_indices = np.where(right_mask)[0]
                            best_idx = cand_indices[int(np.argmin(centers_y[cand_indices]))]
                        else:
                            best_idx = int(np.argmax(results.boxes.conf.cpu().numpy()))
                    else:
                        best_idx = 0

                    kps = kps_all[best_idx]
                    if kps.shape[0] >= 11:
                        l_sh, r_sh = kps[5], kps[6]
                        l_el, r_el = kps[7], kps[8]
                        l_wr, r_wr = kps[9], kps[10]

                        row_feat["l_elbow_deg"] = angle_3pts(l_sh, l_el, l_wr)
                        row_feat["r_elbow_deg"] = angle_3pts(r_sh, r_el, r_wr)

                        if not np.isnan(l_sh[1]) and not np.isnan(l_wr[1]):
                            row_feat["l_wrist_above_sh"] = float(l_sh[1] - l_wr[1])
                            row_feat["l_wrist_dx_sh"] = float(l_wr[0] - l_sh[0])
                        if not np.isnan(r_sh[1]) and not np.isnan(r_wr[1]):
                            row_feat["r_wrist_above_sh"] = float(r_sh[1] - r_wr[1])
                            row_feat["r_wrist_dx_sh"] = float(r_wr[0] - r_sh[0])

                feats_by_frame[frame_idx] = row_feat

            frame_idx += 1
    finally:
        cap.release()

    feat_df = pd.DataFrame.from_dict(feats_by_frame, orient="index")
    feat_df.index.name = "frame_idx"
    feat_df = feat_df.reset_index()
    return df.merge(feat_df, on="frame_idx", how="left")


# Loads multiple annotated clips, extracts pose features for each, and merges them into one DataFrame.
def build_merged_dataset(fragments: list[tuple[str, Path, Path]], model: YOLO) -> pd.DataFrame:
    dfs = []
    for clip_id, csv_path, video_path in fragments:
        if not csv_path.exists():
            print(f"[SKIP] CSV not found: {csv_path}")
            continue
        if not video_path.exists():
            print(f"[SKIP] Video not found: {video_path}")
            continue

        df = pd.read_csv(csv_path)
        df_feat = extract_pose_features(df, video_path, model)
        df_feat["clip_id"] = clip_id
        dfs.append(df_feat)
        print(f"[OK] {clip_id}: {len(df_feat)} rows | {df_feat['signal'].value_counts().to_dict()}")

    if not dfs:
        raise RuntimeError("Failed to load any valid clip fragments.")

    merged = pd.concat(dfs, ignore_index=True)
    print("\nCombined class distribution (active clips):")
    print(merged["signal"].value_counts())
    return merged


# Trains and evaluates the referee signal Random Forest classifier, checks false positives on the intro clip, and saves the model.
def main():
    base_dir = Path(__file__).resolve().parent  # ...\data\annotations
    clips_dir = base_dir.parent / "clips"
    yolo_model = YOLO("yolo11n-pose.pt")

    # Active gameplay fragments for training and testing
    active_fragments = [
        ("match_001_300_480",   base_dir / "match_001_300_480_referee_df.csv",   clips_dir / "match_001_300_480.mp4"),
        ("match_001_900_1080",  base_dir / "match_001_900_1080_referee_df.csv",  clips_dir / "match_001_900_1080.mp4"),
        ("match_001_1320_1500", base_dir / "match_001_1320_1500_referee_df.csv", clips_dir / "match_001_1320_1500.mp4"),
        ("match_001_1500_1680", base_dir / "match_001_1500_1680_referee_df.csv", clips_dir / "match_001_1500_1680.mp4"),
        ("match_001_1800_1980", base_dir / "match_001_1800_1980_referee_df.csv", clips_dir / "match_001_1800_1980.mp4"),
    ]

    full_df = build_merged_dataset(active_fragments, yolo_model)

    feature_cols = [
        "l_elbow_deg",
        "r_elbow_deg",
        "l_wrist_above_sh",
        "r_wrist_above_sh",
        "l_wrist_dx_sh",
        "r_wrist_dx_sh",
    ]

    # Diagnostic: share of frames where YOLO-Pose failed to detect elbow angles
    print("\nMissing value (NaN) rate for key pose features by class:")
    print(full_df.groupby("signal")[["l_elbow_deg", "r_elbow_deg"]].apply(lambda g: g.isna().mean().round(2)))

    # Stratified group split by 30-second windows to prevent adjacent-frame leakage
    full_df["split_group"] = full_df["clip_id"] + "_" + (full_df["timestamp_sec"] // 30).astype(int).astype(str)
    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(full_df, full_df["signal"], groups=full_df["split_group"]))

    train_df = full_df.iloc[train_idx].copy()
    test_df = full_df.iloc[test_idx].copy()

    medians = train_df[feature_cols].median()
    X_train = train_df[feature_cols].fillna(medians)
    y_train = train_df["signal"]

    X_test = test_df[feature_cols].fillna(medians)
    y_test = test_df["signal"]

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("\nConfusion Matrix (test):")
    print(f"Classes order: {list(clf.classes_)}")
    print(confusion_matrix(y_test, preds, labels=clf.classes_))
    print("\nClassification Report (test):")
    print(classification_report(y_test, preds, zero_division=0))

    # Separate false-positive check on the intro clip 60_180 (all 'none' expected)
    intro_csv = base_dir / "match_001_60_180_referee_df.csv"
    intro_vid = clips_dir / "match_001_60_180.mp4"
    if intro_csv.exists() and intro_vid.exists():
        intro_df = extract_pose_features(pd.read_csv(intro_csv), intro_vid, yolo_model)
        X_intro = intro_df[feature_cols].fillna(medians)
        intro_preds = pd.Series(clf.predict(X_intro))
        print("\nControl check on intro clip 60_180 (all 'none' expected):")
        print(intro_preds.value_counts())

    model_out = base_dir / "models" / "referee_rf.pkl"
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "medians": medians.to_dict(),
            "features": feature_cols,
            "clips": [f[0] for f in active_fragments],
        },
        model_out,
    )
    print(f"\nModel saved to {model_out}")


if __name__ == "__main__":
    main()