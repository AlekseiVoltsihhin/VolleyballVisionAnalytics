"""Estimate attack speed from a calibrated 50 FPS, 1920x1080 clip."""
import argparse
import json
import sys
from pathlib import Path

# Shared tracking code remains in the parent ball_detection directory.
BASE_DIR = Path(__file__).resolve().parent.parent
DETECTION_DIR = BASE_DIR / "ball_detection"
if str(DETECTION_DIR) not in sys.path:
    sys.path.insert(1, str(DETECTION_DIR))

import cv2
import joblib
import numpy as np
import pandas as pd
from ultralytics import YOLO

from infer_ball_video import extract_patch_features
from speed_estimation import SpeedEstimator, load_calibration


def collect_coordinates(video_path, model_path, use_rf=True):
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not np.isclose(fps, 50, atol=0.01) or size != (1920, 1080):
            raise ValueError(f"Expected 50 FPS and 1920x1080; got {fps} FPS, {size}")

        if use_rf:
            bundle = joblib.load(model_path)
            clf = bundle['model']
            medians = bundle['medians']
            feature_cols = bundle['features']
        yolo_model = YOLO(str(DETECTION_DIR / "yolo11m.pt"))
        prev_gray = None
        last_pos = None
        rows = []
        frame_idx = 0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = yolo_model(frame, classes=[32], conf=0.05,
                                imgsz=1920, verbose=False)[0]
            detected_pos = None
            yolo_conf = np.nan
            if result.boxes is not None and len(result.boxes.xyxy) > 0:
                best_idx = int(np.argmax(result.boxes.conf.cpu().numpy()))
                yolo_conf = float(result.boxes.conf.cpu().numpy()[best_idx])
                x1, y1, x2, y2 = result.boxes.xyxy.cpu().numpy()[best_idx]
                detected_pos = ((x1+x2)*0.5, (y1+y2)*0.5)
                last_pos = detected_pos
            cx, cy = detected_pos if detected_pos is not None else (
                last_pos if last_pos is not None else (np.nan, np.nan))
            prob_vis = np.nan
            if use_rf:
                features = extract_patch_features(frame, prev_gray, cx, cy)
                X = pd.DataFrame([features]).reindex(columns=feature_cols).fillna(medians)
                prob_vis = float(clf.predict_proba(X)[0][1])
            visible = detected_pos is not None and (not use_rf or prob_vis >= 0.50)
            if frame_idx % 3 == 0:
                rows.append(dict(frame_idx=frame_idx, timestamp_sec=frame_idx/50,
                                 ball_visible=int(visible),
                                 ball_x=float(cx) if visible else np.nan,
                                 ball_y=float(cy) if visible else np.nan,
                                 prob_vis=prob_vis,
                                 yolo_detected=int(detected_pos is not None),
                                 yolo_conf=yolo_conf,
                                 yolo_x=float(cx) if detected_pos is not None else np.nan,
                                 yolo_y=float(cy) if detected_pos is not None else np.nan))
            prev_gray = curr_gray
            frame_idx += 1
            if frame_idx % 10 == 0:
                print(f'Processed {frame_idx}/{total} frames', flush=True)
        if not rows:
            raise RuntimeError('No video frames decoded')
        return pd.DataFrame(rows)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--match-id', required=True, choices=['001','002','003','004'],
                        help='Calibration for the actual camera view')
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR / 'speed_outputs')
    parser.add_argument('--no-rf', action='store_true', help='Experimental YOLO-only mode')
    args = parser.parse_args()
    mode = 'yolo_only' if args.no_rf else 'yolo_rf'
    args.output_dir = args.output_dir / 'ablation' / mode
    print(f'Mode: {mode}', flush=True)
    estimator = SpeedEstimator(load_calibration(args.match_id))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    csv_path = args.output_dir / f'{stem}_predictions.csv'
    json_path = args.output_dir / f'{stem}_speed.json'
    df = collect_coordinates(args.video, DETECTION_DIR / 'weights' / 'ball_visible_rf.pkl', use_rf=not args.no_rf)
    df.to_csv(csv_path, index=False)
    print(f'YOLO detections: {df.yolo_detected.sum()}/{len(df)}', flush=True)
    print(f'Visible samples: {df.ball_visible.sum()}/{len(df)}', flush=True)
    print(f'Coordinates saved: {csv_path}', flush=True)
    print('Estimating speed...', flush=True)
    result = estimator.analyze(df, clip_id=stem, max_pairs=3)
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    json_path.write_text(json.dumps(result, indent=2, default=convert), encoding='utf-8')
    if result is None:
        print('No valid reconstruction. Inspect predicted coordinates.')
    else:
        print(f"Estimated hit speed: {result['hit_speed_kmh']:.2f} km/h")
        print(f"RMSE: {result['rmse_px']:.2f} px")
        print(f"Hit frame: {result['hit_frame']}; impact frame: {result['impact_frame']}")
    print(f'Result saved: {json_path}')


if __name__ == '__main__':
    main()
