import json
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


# Extracts match_id from clip_id (e.g. "match_001_300_480" -> "match_001").
def get_match_id(clip_id: str) -> str:
    parts = clip_id.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else clip_id


# Loads cached ROI [x1, y1, x2, y2] from JSON or lets the user scrub to a clean frame and draw it once per match.
def get_or_select_roi(
    match_id: str,
    video_path: Path,
    roi_file: Path,
    sample_frame_idx: int = 0,
) -> tuple[int, int, int, int]:
    roi_file.parent.mkdir(parents=True, exist_ok=True)
    rois = json.loads(roi_file.read_text(encoding="utf-8")) if roi_file.exists() else {}

    if match_id in rois:
        return tuple(rois[match_id])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for ROI selection: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step_frames = max(1, int(round(fps * 2.0)))  # Jump 2 seconds per key press
    cur_frame = min(max(0, sample_frame_idx), max(0, total_frames - 1))

    try:
        # Step 1: Scrub frames until the referee is clearly visible
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, cur_frame)
            ret, frame = cap.read()
            if not ret:
                cur_frame = 0
                continue

            preview = frame.copy()
            t_sec = round(cur_frame / fps, 1)
            cv2.putText(
                preview,
                f"{match_id} | t={t_sec}s | d: +2s | a: -2s | SPACE/ENTER: select ROI | q: quit",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Find Referee Frame", preview)
            key = cv2.waitKey(0) & 0xFF

            if key == ord("d"):
                cur_frame = min(total_frames - 1, cur_frame + step_frames)
            elif key == ord("a"):
                cur_frame = max(0, cur_frame - step_frames)
            elif key in (13, 32):  # Enter or Space
                cv2.destroyWindow("Find Referee Frame")
                break
            elif key == ord("q"):
                cv2.destroyWindow("Find Referee Frame")
                raise SystemExit(f"ROI selection cancelled for {match_id}.")

        # Step 2: Draw ROI on the chosen frame
        win_name = f"Select Referee ROI for {match_id} (leave space for arms) -> ENTER"
        x, y, w, h = cv2.selectROI(win_name, frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow(win_name)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if w <= 0 or h <= 0:
        raise RuntimeError(f"Empty ROI selected for {match_id}.")

    roi = [int(x), int(y), int(x + w), int(y + h)]
    rois[match_id] = roi
    roi_file.write_text(json.dumps(rois, indent=2), encoding="utf-8")
    print(f"[ROI] Saved new ROI for {match_id}: {roi}")
    return tuple(roi)


# Runs YOLO-Pose on the cropped referee ROI and extracts scale-invariant arm geometry features.
def extract_pose_features(
    df: pd.DataFrame,
    video_path: Path,
    model: YOLO,
    roi: tuple[int, int, int, int],
    kp_conf_thresh: float = 0.35,
) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    target_frames = set(df["frame_idx"].astype(int).tolist())
    max_frame = max(target_frames) if target_frames else -1
    x1, y1, x2, y2 = roi

    # COCO keypoints: 5/6 shoulders, 7/8 elbows, 9/10 wrists
    feats_by_frame = {}
    frame_idx = 0

    try:
        while frame_idx <= max_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx in target_frames:
                h, w = frame.shape[:2]
                crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

                row_feat = {
                    "l_elbow_deg": np.nan,
                    "r_elbow_deg": np.nan,
                    "l_wrist_above_sh": np.nan,
                    "r_wrist_above_sh": np.nan,
                    "l_wrist_dx_sh": np.nan,
                    "r_wrist_dx_sh": np.nan,
                    "l_elbow_above_sh": np.nan,
                    "r_elbow_above_sh": np.nan,
                    "wrists_dist": np.nan,
                    "wrist_asym_y": np.nan,
                }

                if crop.size > 0:
                    results = model(crop, verbose=False)[0]

                    if results.keypoints is not None and len(results.keypoints.xy) > 0:
                        kps_all = results.keypoints.xy.cpu().numpy()
                        conf_all = (
                            results.keypoints.conf.cpu().numpy()
                            if results.keypoints.conf is not None
                            else np.ones(kps_all.shape[:2], dtype=np.float32)
                        )

                        # Inside the referee ROI, pick the person with the largest bounding box area
                        if results.boxes is not None and len(results.boxes.xyxy) > 0:
                            boxes = results.boxes.xyxy.cpu().numpy()
                            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                            best_idx = int(np.argmax(areas))
                        else:
                            best_idx = 0

                        kps = kps_all[best_idx].copy()
                        confs = conf_all[best_idx]

                        # Replace low-confidence or missing (0, 0) keypoints with NaN
                        kps[confs < kp_conf_thresh] = np.nan

                        if kps.shape[0] >= 11:
                            l_sh, r_sh = kps[5], kps[6]
                            l_el, r_el = kps[7], kps[8]
                            l_wr, r_wr = kps[9], kps[10]

                            row_feat["l_elbow_deg"] = angle_3pts(l_sh, l_el, l_wr)
                            row_feat["r_elbow_deg"] = angle_3pts(r_sh, r_el, r_wr)

                            # Normalize all distances by shoulder width to stay invariant to camera zoom
                            sh_width = float(np.linalg.norm(l_sh - r_sh)) if (
                                not np.any(np.isnan(l_sh)) and not np.any(np.isnan(r_sh))
                            ) else np.nan

                            if pd.notna(sh_width) and sh_width > 5.0:
                                if not np.any(np.isnan(l_wr)):
                                    row_feat["l_wrist_above_sh"] = float((l_sh[1] - l_wr[1]) / sh_width)
                                    row_feat["l_wrist_dx_sh"] = float((l_wr[0] - l_sh[0]) / sh_width)
                                if not np.any(np.isnan(r_wr)):
                                    row_feat["r_wrist_above_sh"] = float((r_sh[1] - r_wr[1]) / sh_width)
                                    row_feat["r_wrist_dx_sh"] = float((r_wr[0] - r_sh[0]) / sh_width)
                                if not np.any(np.isnan(l_el)):
                                    row_feat["l_elbow_above_sh"] = float((l_sh[1] - l_el[1]) / sh_width)
                                if not np.any(np.isnan(r_el)):
                                    row_feat["r_elbow_above_sh"] = float((r_sh[1] - r_el[1]) / sh_width)
                                if not np.any(np.isnan(l_wr)) and not np.any(np.isnan(r_wr)):
                                    row_feat["wrists_dist"] = float(np.linalg.norm(l_wr - r_wr) / sh_width)
                                    row_feat["wrist_asym_y"] = (
                                        row_feat["l_wrist_above_sh"] - row_feat["r_wrist_above_sh"]
                                    )

                feats_by_frame[frame_idx] = row_feat

            frame_idx += 1
    finally:
        cap.release()

    feat_df = pd.DataFrame.from_dict(feats_by_frame, orient="index")
    feat_df.index.name = "frame_idx"
    return df.merge(feat_df.reset_index(), on="frame_idx", how="left")


def main():
    scripts_dir = Path(__file__).resolve().parent
    annotations_dir = scripts_dir / "data" / "annotations"
    clips_dir = scripts_dir / "data" / "clips"
    roi_file = scripts_dir / "data" / "referee_rois.json"

    yolo_model = YOLO("yolo11n-pose.pt")
    intro_clip_id = "match_001_60_180"

    # Auto-discover all annotated clips sorted by name (match_001 first, then match_002, etc.)
    dfs = []
    loaded_clips = []

    for csv_path in sorted(annotations_dir.glob("*_referee_df.csv")):
        clip_id = csv_path.name.replace("_referee_df.csv", "")
        if clip_id == intro_clip_id:
            continue

        video_path = clips_dir / f"{clip_id}.mp4"
        if not video_path.exists():
            print(f"[SKIP] {clip_id}: missing video {video_path.name}")
            continue

        df = pd.read_csv(csv_path)

        # Pick the first frame where the referee is visible for clean ROI selection
        vis_rows = df[df["referee_visible"] == 1] if "referee_visible" in df.columns else df
        sample_frame = int(vis_rows["frame_idx"].iloc[0]) if not vis_rows.empty else 0

        match_id = get_match_id(clip_id)
        roi = get_or_select_roi(match_id, video_path, roi_file, sample_frame_idx=sample_frame)

        # Train only on frames where the referee is actually visible
        if "referee_visible" in df.columns:
            df = df[df["referee_visible"] == 1].copy()

        df_feat = extract_pose_features(df, video_path, yolo_model, roi)
        df_feat["clip_id"] = clip_id
        dfs.append(df_feat)
        loaded_clips.append(clip_id)
        print(f"[OK] {clip_id}: {len(df_feat)} visible rows | {df_feat['signal'].value_counts().to_dict()}")

    if not dfs:
        raise RuntimeError("No valid referee CSV + MP4 pairs were loaded.")

    full_df = pd.concat(dfs, ignore_index=True).dropna(subset=["signal"]).copy()
    full_df = full_df.dropna(subset=["l_elbow_deg", "r_elbow_deg"], how="all").copy()

    feature_cols = [
        "l_elbow_deg",
        "r_elbow_deg",
        "l_wrist_above_sh",
        "r_wrist_above_sh",
        "l_wrist_dx_sh",
        "r_wrist_dx_sh",
        "l_elbow_above_sh",
        "r_elbow_above_sh",
        "wrists_dist",
        "wrist_asym_y",
    ]

    print("\nCombined class distribution:")
    print(full_df["signal"].value_counts())

    print("\nMissing value (NaN) rate for key pose features by class:")
    print(full_df.groupby("signal")[["l_elbow_deg", "r_elbow_deg"]].apply(lambda g: g.isna().mean().round(2)))

    # Stratified group split by 30-second windows to prevent adjacent-frame leakage
    full_df["split_group"] = full_df["clip_id"] + "_" + (full_df["timestamp_sec"] // 30).astype(int).astype(str)
    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(full_df, full_df["signal"], groups=full_df["split_group"]))

    train_df = full_df.iloc[train_idx].copy()
    test_df = full_df.iloc[test_idx].copy()

    medians = train_df[feature_cols].median()
    X_train, y_train = train_df[feature_cols].fillna(medians), train_df["signal"]
    X_test, y_test = test_df[feature_cols].fillna(medians), test_df["signal"]

    unique_classes = y_train.unique()
    custom_weights = {cls: (1.0 if cls == "none" else 8.0) for cls in unique_classes}

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight=custom_weights,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)
    classes = clf.classes_
    conf_thresh = 0.40

    preds = []
    for p in probs:
        best_idx = int(np.argmax(p))
        if classes[best_idx] != "none" and p[best_idx] < conf_thresh:
            preds.append("none")
        else:
            preds.append(classes[best_idx])
    print("\nConfusion Matrix (test):")
    print(f"Classes order: {list(clf.classes_)}")
    print(confusion_matrix(y_test, preds, labels=clf.classes_))
    print("\nClassification Report (test):")
    print(classification_report(y_test, preds, zero_division=0))

    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop Feature Importances:")
    print(importances.round(4))

    # Separate false-positive check on the intro clip (all 'none' expected)
    intro_csv = annotations_dir / f"{intro_clip_id}_referee_df.csv"
    intro_vid = clips_dir / f"{intro_clip_id}.mp4"
    if intro_csv.exists() and intro_vid.exists():
        intro_roi = get_or_select_roi(get_match_id(intro_clip_id), intro_vid, roi_file)
        intro_df = extract_pose_features(pd.read_csv(intro_csv), intro_vid, yolo_model, intro_roi)
        X_intro = intro_df[feature_cols].fillna(medians)
        print(f"\nControl check on intro clip {intro_clip_id} (all 'none' expected):")
        print(pd.Series(clf.predict(X_intro)).value_counts())

    model_out = scripts_dir.parent / "weights" / "referee_rf.pkl"
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "medians": medians.to_dict(),
            "features": feature_cols,
            "clips": loaded_clips,
        },
        model_out,
    )
    print(f"\nModel saved to {model_out}")


if __name__ == "__main__":
    main()