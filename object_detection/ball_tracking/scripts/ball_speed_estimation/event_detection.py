"""Motion features and candidate event pairs; no camera required."""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, find_peaks

def calculate_motion_features(df):
    df = df.copy()
    df.loc[df['ball_visible'] != 1, ['ball_x', 'ball_y']] = np.nan
    df['dt'] = df['timestamp_sec'].diff()
    df['dx'] = df['ball_x'].diff()
    df['dy'] = df['ball_y'].diff()
    dt = df['dt'].where(df['dt'] > 0)
    df['vx'] = df['dx'] / dt
    df['vy'] = df['dy'] / dt
    df['speed'] = np.hypot(df['vx'], df['vy'])
    df['ax'] = df['vx'].diff() / dt
    df['ay'] = df['vy'].diff() / dt
    df['acceleration'] = np.hypot(df['ax'], df['ay'])
    dot_product = df['vx'] * df['vx'].shift(1) + df['vy'] * df['vy'].shift(1)
    magnitude_product = df['speed'] * df['speed'].shift(1)
    cosine = dot_product / magnitude_product.where(magnitude_product > 0)
    df['angle_change'] = np.degrees(np.arccos(cosine.clip(-1, 1)))
    return df

def smooth_trajectory(df, method):
    df = df.copy()
    valid = (df['ball_visible'] == 1) & df['ball_x'].notna() & df['ball_y'].notna()
    groups = (valid != valid.shift()).cumsum()
    for _, segment in df[valid].groupby(groups):
        indices = segment.index
        for column in ['ball_x', 'ball_y']:
            values = segment[column].to_numpy(dtype=float)
            if method == 'median':
                smoothed = pd.Series(values).rolling(window=3, center=True, min_periods=3).median().fillna(pd.Series(values)).to_numpy()
            elif method == 'savgol' and len(values) >= 5:
                smoothed = savgol_filter(values, window_length=5, polyorder=2)
            else:
                smoothed = values
            df.loc[indices, column] = smoothed
    return df

def calculate_contact_score(df):
    df = df.copy()
    for feature in ['acceleration', 'angle_change']:
        scale = df[feature].quantile(0.95)
        if pd.notna(scale) and scale > 0:
            df[f'{feature}_norm'] = (df[feature] / scale).clip(0, 1)
        else:
            df[f'{feature}_norm'] = np.nan
    df['contact_score'] = 0.5 * df['acceleration_norm'] + 0.5 * df['angle_change_norm']
    return df

def detect_event_pairs(df, min_duration=0.25, max_duration=1.2, min_score=0.35, penalty=0.5):
    pairs = []
    valid = df['contact_score'].notna()
    groups = (valid != valid.shift()).cumsum()
    for _, segment in df[valid].groupby(groups):
        scores = segment['contact_score'].to_numpy()
        frames = segment['frame_idx'].to_numpy()
        times = segment['timestamp_sec'].to_numpy()
        peaks, _ = find_peaks(scores, height=min_score)
        for i in peaks:
            for j in peaks:
                if j <= i:
                    continue
                duration = times[j] - times[i]
                if not min_duration <= duration <= max_duration:
                    continue
                inside = scores[i + 1:j]
                if len(inside) < 3:
                    continue
                inside_score = inside.mean()
                pair_score = (scores[i] + scores[j]) / 2 - penalty * inside_score
                pairs.append({'hit_peak': frames[i], 'impact_peak': frames[j], 'duration_s': duration, 'hit_score': scores[i], 'impact_score': scores[j], 'inside_score': inside_score, 'pair_score': pair_score})
    columns = ['hit_peak', 'impact_peak', 'duration_s', 'hit_score', 'impact_score', 'inside_score', 'pair_score']
    return pd.DataFrame(pairs, columns=columns).sort_values('pair_score', ascending=False).reset_index(drop=True)
