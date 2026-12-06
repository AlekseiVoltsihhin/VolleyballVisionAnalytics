"""Offline experiment: fill only complete internal gaps of at most two samples."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from speed_estimation import SpeedEstimator, load_calibration
from event_detection import smooth_trajectory, calculate_motion_features, calculate_contact_score, detect_event_pairs


def interpolate_short_gaps(df, max_gap=2):
    out = df.sort_values('frame_idx').reset_index(drop=True).copy()
    valid = (out.ball_visible == 1) & np.isfinite(out.ball_x) & np.isfinite(out.ball_y)
    out['is_interpolated'] = False
    cols = ['ball_x', 'ball_y']
    out.loc[~valid, cols] = np.nan
    out.loc[~valid, 'ball_visible'] = 0
    indices = np.flatnonzero(valid.to_numpy())
    for left, right in zip(indices[:-1], indices[1:]):
        gap = right - left - 1
        if 0 < gap <= max_gap:
            t = out.loc[left:right, 'timestamp_sec'].to_numpy()
            for col in cols:
                out.loc[left+1:right-1, col] = np.interp(t[1:-1], t[[0,-1]], out.loc[[left,right], col])
            out.loc[left+1:right-1, 'ball_visible'] = 1
            out.loc[left+1:right-1, 'is_interpolated'] = True
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('--match-id', required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    for gap in (0, 1, 2):
        data = interpolate_short_gaps(df, gap)
        scored = calculate_contact_score(calculate_motion_features(smooth_trajectory(data, 'savgol')))
        pairs = detect_event_pairs(scored)
        result = SpeedEstimator(load_calibration(args.match_id)).analyze(data, max_pairs=3)
        print(f'Max gap: {gap} | Observed: {int((df.ball_visible == 1).sum())} | Interpolated: {int(data.is_interpolated.sum())} | Available: {int(data.ball_visible.sum())}/{len(data)} | Pairs: {len(pairs)}')
        if result is None:
            print('No valid reconstruction')
        else:
            print(f"Speed: {result['hit_speed_kmh']:.2f} km/h | RMSE: {result['rmse_px']:.2f} px | Hit: {result['hit_frame']} | Impact: {result['impact_frame']}")
            real = data[(data.frame_idx >= result['start_frame']) & (data.frame_idx <= result['end_frame']) & (data.ball_visible == 1)]
            print(f"Fit observations: {len(real)}; interpolated: {int(real.is_interpolated.sum())}")
        if gap:
            output = args.csv.with_name(args.csv.stem + f'_interp{gap}.csv')
            data.to_csv(output, index=False)
            print('Saved:', output)

if __name__ == '__main__':
    main()
