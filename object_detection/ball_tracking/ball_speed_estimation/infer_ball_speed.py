"""Estimate attack speed from a calibrated clip or sampled coordinates."""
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
from interpolation_experiment import interpolate_short_gaps
from speed_estimation import SpeedEstimator, load_calibration


def collect_coordinates(video_path, model_path):
    from ultralytics import YOLO
    from infer_ball_video import extract_patch_features
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not np.isclose(fps, 50, atol=0.01) or size != (1920, 1080):
            raise ValueError(f"Expected 50 FPS and 1920x1080; got {fps} FPS, {size}")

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
            if result.boxes is not None and len(result.boxes.xyxy) > 0:
                best_idx = int(np.argmax(result.boxes.conf.cpu().numpy()))
                x1, y1, x2, y2 = result.boxes.xyxy.cpu().numpy()[best_idx]
                detected_pos = ((x1+x2)*0.5, (y1+y2)*0.5)
                last_pos = detected_pos
            cx, cy = detected_pos if detected_pos is not None else (
                last_pos if last_pos is not None else (np.nan, np.nan))
            features = extract_patch_features(frame, prev_gray, cx, cy)
            X = pd.DataFrame([features]).reindex(columns=feature_cols).fillna(medians)
            prob_vis = float(clf.predict_proba(X)[0][1])
            visible = detected_pos is not None and prob_vis >= 0.50
            if frame_idx % 3 == 0:
                rows.append(dict(frame_idx=frame_idx, timestamp_sec=frame_idx/50,
                                 ball_visible=int(visible),
                                 ball_x=float(cx) if visible else np.nan,
                                 ball_y=float(cy) if visible else np.nan,
                                 prob_vis=prob_vis))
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
    parser.add_argument('video', type=Path, help='MP4 clip or CSV of sampled coordinates')
    parser.add_argument('--max-gap', type=int, choices=[0, 1, 2], default=0,
                        help='Optional maximum number of consecutive missing samples to interpolate')
    parser.add_argument('--match-id', required=True, choices=['001','002','003','004'],
                        help='Calibration for the actual camera view')
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR / 'speed_outputs')
    args = parser.parse_args()
    estimator = SpeedEstimator(load_calibration(args.match_id))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    csv_input = args.video.suffix.lower() == '.csv'
    if csv_input:
        df = pd.read_csv(args.video)
    else:
        df = collect_coordinates(args.video, DETECTION_DIR / 'weights' / 'ball_visible_rf.pkl')
        csv_path = args.output_dir / f'{stem}_predictions.csv'
        df.to_csv(csv_path, index=False)
        print(f'Coordinates saved: {csv_path}', flush=True)
    print(f'Visible samples: {df.ball_visible.sum()}/{len(df)}', flush=True)
    suffix = f'_interp{args.max_gap}' if args.max_gap else ''
    json_path = args.output_dir / f'{stem}{suffix}_speed.json'
    if args.max_gap:
        df = interpolate_short_gaps(df, args.max_gap)
        interp_path = args.output_dir / f'{stem}{suffix}_coordinates.csv'
        df.to_csv(interp_path, index=False)
        print(f'Interpolated samples: {int(df.is_interpolated.sum())}; saved: {interp_path}', flush=True)
    print('Estimating speed...', flush=True)
    result = estimator.analyze(df, clip_id=stem, max_pairs=3)
    if result is not None:
        fit = df[(df.frame_idx >= result['start_frame']) &
                 (df.frame_idx <= result['end_frame']) & (df.ball_visible == 1)]
        result['interpolated_observations'] = int(fit.is_interpolated.sum()) if 'is_interpolated' in fit else 0
        result['observed_fit_samples'] = len(fit) - result['interpolated_observations']
        result['max_gap'] = args.max_gap
        print(f"Fit observations: {len(fit)}; interpolated: {result['interpolated_observations']}")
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
