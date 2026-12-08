from collections import deque
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
from ultralytics import YOLO


# Exact same 11 visual & motion features as in train_ball_model.py
def extract_patch_features(
    frame_bgr: np.ndarray,
    prev_gray: np.ndarray | None,
    cx: float,
    cy: float,
    outer_half: int = 32,
    inner_half: int = 12,
) -> dict:
    h, w = frame_bgr.shape[:2]
    if np.isnan(cx) or np.isnan(cy):
        cx, cy = w * 0.5, h * 0.5

    ix, iy = int(round(cx)), int(round(cy))

    x1, y1 = max(0, ix - outer_half), max(0, iy - outer_half)
    x2, y2 = min(w, ix + outer_half), min(h, iy + outer_half)
    outer_bgr = frame_bgr[y1:y2, x1:x2]

    in_x1, in_y1 = max(0, ix - inner_half), max(0, iy - inner_half)
    in_x2, in_y2 = min(w, ix + inner_half), min(h, iy + inner_half)
    inner_bgr = frame_bgr[in_y1:in_y2, in_x1:in_x2]

    if outer_bgr.size == 0 or inner_bgr.size == 0:
        return {}

    inner_gray = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    gx = cv2.Sobel(inner_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inner_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = float(np.mean(np.hypot(gx, gy)))
    lap_var = float(np.var(cv2.Laplacian(inner_gray, cv2.CV_32F)))

    inner_hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    outer_hsv = cv2.cvtColor(outer_bgr, cv2.COLOR_BGR2HSV)

    inner_sat = float(np.mean(inner_hsv[:, :, 1]))
    outer_sat = float(np.mean(outer_hsv[:, :, 1]))
    inner_val = float(np.mean(inner_hsv[:, :, 2]))
    outer_val = float(np.mean(outer_hsv[:, :, 2]))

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
        "contrast_val": inner_val - outer_val,
        "contrast_sat": inner_sat - outer_sat,
        "inner_sat": inner_sat,
        "lap_var": lap_var,
        "grad_mag": grad_mag,
        "motion_mean": motion_mean,
        "motion_max": motion_max,
    }


def main():
    scripts_dir = Path(__file__).resolve().parent
    data_dir = scripts_dir.parent / "data"

    model_path = scripts_dir / "weights" / "ball_visible_rf.pkl"
    # Choose any clip from data/clips to test
    video_path = data_dir / "clips" / "match_004_110_113.mp4"

    bundle = joblib.load(model_path)
    clf = bundle["model"]
    medians = bundle["medians"]
    feature_cols = bundle["features"]

    # COCO class 32 = sports ball
    yolo_model = YOLO(str(scripts_dir / "yolo11m.pt"))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dt = 1.0 / fps

    prev_gray = None
    last_pos = None
    prev_vis_pos = None
    trail = deque(maxlen=15)
    paused = False

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break

                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # 1. Detect candidate ball with YOLO (low conf since volleyballs are small/fast)
                results = yolo_model(frame, classes=[32], conf=0.05, imgsz=1920, verbose=False)[0]
                detected_pos = None
                if results.boxes is not None and len(results.boxes.xyxy) > 0:
                    confs = results.boxes.conf.cpu().numpy()
                    best_idx = int(np.argmax(confs))
                    x1, y1, x2, y2 = results.boxes.xyxy.cpu().numpy()[best_idx]
                    detected_pos = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
                    last_pos = detected_pos

                # 2. Validate visibility with Random Forest
                cx, cy = detected_pos if detected_pos is not None else (last_pos if last_pos else (np.nan, np.nan))
                feat_dict = extract_patch_features(frame, prev_gray, cx, cy)
                X_row = pd.DataFrame([feat_dict]).reindex(columns=feature_cols).fillna(medians)

                prob_vis = float(clf.predict_proba(X_row)[0][1])
                is_visible = (detected_pos is not None) and (prob_vis >= 0.50)

                # 3. Compute instantaneous speed (px/s)
                speed_px = 0.0
                if is_visible:
                    if prev_vis_pos is not None:
                        dist = float(np.hypot(cx - prev_vis_pos[0], cy - prev_vis_pos[1]))
                        speed_px = dist / dt
                    prev_vis_pos = (cx, cy)
                    trail.append((int(cx), int(cy)))
                else:
                    prev_vis_pos = None

                # 4. Draw overlay
                vis = frame.copy()
                for i in range(1, len(trail)):
                    cv2.line(vis, trail[i - 1], trail[i], (0, 255, 255), 2)

                if is_visible:
                    cv2.circle(vis, (int(cx), int(cy)), 14, (0, 255, 0), 2)
                    cv2.circle(vis, (int(cx), int(cy)), 3, (0, 0, 255), -1)
                    color = (0, 255, 0)
                    status = f"Ball: VISIBLE ({prob_vis:.2f}) | Speed: {speed_px:.0f} px/s"
                else:
                    color = (0, 165, 255)
                    status = f"Ball: NOT VISIBLE ({prob_vis:.2f})"
                cv2.putText(
                    vis,
                    f"{status} | SPACE: pause | q: quit",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                )
                cv2.imshow("Ball Tracking Test", vis)
                prev_gray = curr_gray

            key = cv2.waitKey(25) & 0xFF
            if key == ord("q"):
                break
            elif key == 32:  # Spacebar to pause/resume
                paused = not paused
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()