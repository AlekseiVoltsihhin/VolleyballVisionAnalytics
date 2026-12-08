import json
from collections import deque
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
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


# Smooths frame-by-frame class probabilities over a sliding window to suppress single-frame flicker.
class SignalSmoother:
    def __init__(self, classes: np.ndarray, window_size: int = 10, conf_thresh: float = 0.55):
        self.classes = list(classes)
        self.prob_history = deque(maxlen=window_size)
        self.conf_thresh = conf_thresh

    def update(self, probs: np.ndarray) -> tuple[str, float]:
        self.prob_history.append(probs)
        avg_probs = np.mean(self.prob_history, axis=0)

        best_idx = int(np.argmax(avg_probs))
        best_cls = self.classes[best_idx]
        best_conf = float(avg_probs[best_idx])

        if best_cls != "none" and best_conf < self.conf_thresh:
            return "none", best_conf
        return best_cls, best_conf


# Loads cached ROI for match_id or lets the user draw one on the first frame.
def get_roi(match_id: str, video_path: Path, roi_file: Path) -> tuple[int, int, int, int]:
    if roi_file.exists():
        rois = json.loads(roi_file.read_text(encoding="utf-8"))
        if match_id in rois:
            print(f"[ROI] Loaded cached ROI for {match_id}: {rois[match_id]}")
            return tuple(rois[match_id])

    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Failed to read first frame from {video_path}")

    win_name = f"Select Referee ROI for {match_id} -> ENTER"
    x, y, w, h = cv2.selectROI(win_name, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(win_name)
    return (int(x), int(y), int(x + w), int(y + h))


# Extracts the exact same 10 scale-invariant pose features as in train_referee_model.py.
def extract_single_frame_features(
    frame: np.ndarray,
    yolo_model: YOLO,
    roi: tuple[int, int, int, int],
    kp_conf_thresh: float = 0.35,
) -> tuple[dict, np.ndarray | None]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi
    crop_x1, crop_y1 = max(0, x1), max(0, y1)
    crop = frame[crop_y1:min(h, y2), crop_x1:min(w, x2)]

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
    full_kps = None

    if crop.size == 0:
        return row_feat, full_kps

    results = yolo_model(crop, verbose=False)[0]
    if results.keypoints is None or len(results.keypoints.xy) == 0:
        return row_feat, full_kps

    kps_all = results.keypoints.xy.cpu().numpy()
    conf_all = (
        results.keypoints.conf.cpu().numpy()
        if results.keypoints.conf is not None
        else np.ones(kps_all.shape[:2], dtype=np.float32)
    )

    # Pick the largest person inside the referee ROI
    if results.boxes is not None and len(results.boxes.xyxy) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best_idx = int(np.argmax(areas))
    else:
        best_idx = 0

    kps = kps_all[best_idx].copy()
    confs = conf_all[best_idx]
    kps[confs < kp_conf_thresh] = np.nan

    # Shift keypoints back to full-frame coordinates for visualization
    full_kps = kps.copy()
    full_kps[:, 0] += crop_x1
    full_kps[:, 1] += crop_y1

    if kps.shape[0] >= 11:
        l_sh, r_sh = kps[5], kps[6]
        l_el, r_el = kps[7], kps[8]
        l_wr, r_wr = kps[9], kps[10]

        row_feat["l_elbow_deg"] = angle_3pts(l_sh, l_el, l_wr)
        row_feat["r_elbow_deg"] = angle_3pts(r_sh, r_el, r_wr)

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
                row_feat["wrist_asym_y"] = row_feat["l_wrist_above_sh"] - row_feat["r_wrist_above_sh"]

    return row_feat, full_kps


# Draws upper-body arm skeleton (shoulders, elbows, wrists) on the frame.
def draw_arms(frame: np.ndarray, kps: np.ndarray | None) -> None:
    if kps is None or kps.shape[0] < 11:
        return

    edges = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10)]
    for i, j in edges:
        if not np.any(np.isnan(kps[i])) and not np.any(np.isnan(kps[j])):
            p1 = (int(kps[i][0]), int(kps[i][1]))
            p2 = (int(kps[j][0]), int(kps[j][1]))
            cv2.line(frame, p1, p2, (255, 255, 0), 2)

    for idx in (5, 6, 7, 8, 9, 10):
        if not np.any(np.isnan(kps[idx])):
            pt = (int(kps[idx][0]), int(kps[idx][1]))
            cv2.circle(frame, pt, 4, (0, 165, 255), -1)


def main():
    scripts_dir = Path(__file__).resolve().parent
    model_path = scripts_dir.parent / "weights" / "referee_rf.pkl"
    roi_file = scripts_dir / "data" / "referee_rois.json"

    # Choose any clip from data/clips to test
    video_path = scripts_dir / "data" / "clips" / "match_002_180_360.mp4"
    match_id = "_".join(video_path.stem.split("_")[:2])

    bundle = joblib.load(model_path)
    clf = bundle["model"]
    medians = bundle["medians"]
    feature_cols = bundle["features"]

    yolo_model = YOLO("yolo11s-pose.pt")
    roi = get_roi(match_id, video_path, roi_file)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Smooth over ~0.4 seconds of video (e.g. 12 frames at 30 FPS)
    smoother = SignalSmoother(
        classes=clf.classes_,
        window_size=max(3, int(round(fps * 0.4))),
        conf_thresh=0.4,
    )

    paused = False
    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break

                feat_dict, full_kps = extract_single_frame_features(frame, yolo_model, roi)
                X_row = pd.DataFrame([feat_dict])[feature_cols].fillna(medians)
                probs = clf.predict_proba(X_row)[0]
                signal, conf = smoother.update(probs)

                vis = frame.copy()
                x1, y1, x2, y2 = roi
                box_color = (0, 255, 0) if signal == "none" else (0, 0, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
                draw_arms(vis, full_kps)

                label = f"Signal: {signal} ({conf:.2f}) | SPACE: pause | q: quit"
                cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, box_color, 2)
                cv2.imshow("Referee Signal Test", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == 32:  # Spacebar to pause/resume
                paused = not paused
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()