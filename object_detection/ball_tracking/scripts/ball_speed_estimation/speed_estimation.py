"""Offline physics-based speed estimation from sampled ball coordinates."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize
try:
    from .event_detection import smooth_trajectory, calculate_motion_features, calculate_contact_score, detect_event_pairs
except ImportError:
    from event_detection import smooth_trajectory, calculate_motion_features, calculate_contact_score, detect_event_pairs

class SpeedEstimator:
    def __init__(self, calibration):
        self.K = np.asarray(calibration['K'], dtype=float)
        self.rvec = np.asarray(calibration['rvec'], dtype=float).reshape(3, 1)
        self.tvec = np.asarray(calibration['tvec'], dtype=float).reshape(3, 1)
        self.R = cv2.Rodrigues(self.rvec)[0]
        self.net_height = float(calibration['net_height_m'])
        self.FPS = 50
        self.g = 9.81
        self.ball_radius = 0.105
        self.initial_constrained = np.array([4., 8., -10., 5., 8.])
        self.all_clips = {}

    def trajectory_3d(self, params, times):
        x0, y0, z0, vx, vy, vz = params
        x = x0 + vx * times
        y = y0 + vy * times
        z = z0 + vz * times + 0.5 * self.g * times ** 2
        return np.column_stack([x, y, z])

    def project_trajectory(self, params, times):
        points_3d = self.trajectory_3d(params, times)
        points_2d, _ = cv2.projectPoints(points_3d, self.rvec, self.tvec, self.K, np.zeros(5))
        return points_2d.reshape(-1, 2)

    def trajectory_error(self, params, times, observed_points):
        predicted_points = self.project_trajectory(params, times)
        residuals = predicted_points - observed_points
        return residuals.flatten()

    def constrained_params(self, params, impact_time):
        x0, y0, vx, vy, vz = params
        z0 = -self.ball_radius - vz * impact_time - 0.5 * self.g * impact_time ** 2
        return np.array([x0, y0, z0, vx, vy, vz])

    def constrained_error(self, params, times, observed_points, impact_time):
        full_params = self.constrained_params(params, impact_time)
        return self.trajectory_error(full_params, times, observed_points)

    def estimate_ball_speed_dual(self, clip_id, start_frame, end_frame, hit_frame, impact_frame, hit_side='far', max_net_distance=None):
        clip_df = self.all_clips[clip_id]
        segment = clip_df[clip_df['frame_idx'].between(start_frame, end_frame) & (clip_df['ball_visible'] == 1)].dropna(subset=['ball_x', 'ball_y']).copy()
        if len(segment) < 5:
            raise ValueError('Not enough observations')
        first_frame = segment['frame_idx'].iloc[0]
        times = (segment['timestamp_sec'] - segment['timestamp_sec'].iloc[0]).to_numpy()
        observed = segment[['ball_x', 'ball_y']].to_numpy(dtype=np.float64)
        t_hit = (hit_frame - first_frame) / self.FPS
        t_impact = (impact_frame - first_frame) / self.FPS
        if t_hit > 0 or t_impact <= times[-1]:
            raise ValueError('Invalid event timing')
    
        def objective(params):
            residuals = self.constrained_error(params, times, observed, t_impact)
            return np.mean(residuals ** 2)
    
        def hit_constraint(params):
            full_params = self.constrained_params(params, t_impact)
            hit_position = self.trajectory_3d(full_params, np.array([t_hit]))[0]
            if hit_side == 'far':
                return 8 - hit_position[1]
            elif hit_side == 'near':
                return hit_position[1] - 8
            else:
                raise ValueError('Invalid hit side')
        constraints = [{'type': 'ineq', 'fun': hit_constraint}]
        if max_net_distance is not None:
            constraints.append({'type': 'ineq', 'fun': lambda p: max_net_distance - hit_constraint(p)})
        fit = minimize(objective, x0=self.initial_constrained, method='SLSQP', constraints=constraints, options={'maxiter': 2000, 'ftol': 1e-10})
        params = self.constrained_params(fit.x, t_impact)
        vx, vy, vz = params[3:]
        return {'clip_id': clip_id, 'start_frame': start_frame, 'end_frame': end_frame, 'hit_frame': hit_frame, 'impact_frame': impact_frame, 'observations': len(segment), 'hit_time_s': t_hit, 'flight_duration_s': t_impact, 'initial_height_m': -params[2], 'initial_speed_kmh': np.linalg.norm([vx, vy, vz]) * 3.6, 'hit_speed_kmh': np.linalg.norm([vx, vy, vz + self.g * t_hit]) * 3.6, 'impact_speed_kmh': np.linalg.norm([vx, vy, vz + self.g * t_impact]) * 3.6, 'rmse_px': np.sqrt(2 * fit.fun), 'constraint_value': hit_constraint(fit.x), 'success': fit.success, 'params': params}

    def prepare_automatic_config(self, clip_id, pairs):
        if pairs.empty:
            return None
        best = pairs.iloc[0]
        hit_frame = float(best['hit_peak'])
        impact_frame = float(best['impact_peak'] - 3)
        df = self.all_clips[clip_id]
        segment = df[(df['frame_idx'] > hit_frame) & (df['frame_idx'] < impact_frame) & (df['ball_visible'] == 1)].dropna(subset=['ball_x', 'ball_y'])
        return {'clip_id': clip_id, 'hit_frame': hit_frame, 'impact_frame': impact_frame, 'start_frame': segment['frame_idx'].min() if not segment.empty else np.nan, 'end_frame': segment['frame_idx'].max() if not segment.empty else np.nan, 'observations': len(segment), 'flight_duration_s': (impact_frame - hit_frame) / 50, 'enough_observations': len(segment) >= 5}

    def estimate_automatic_speed(self, config):
        results = []
        for side in ['far', 'near']:
            result = self.estimate_ball_speed_dual(clip_id=config['clip_id'], start_frame=config['start_frame'], end_frame=config['end_frame'], hit_frame=config['hit_frame'], impact_frame=config['impact_frame'], hit_side=side, max_net_distance=2)
            result['hit_side'] = side
            times = np.linspace(result['hit_time_s'], result['flight_duration_s'], 100)
            trajectory = self.trajectory_3d(result['params'], times)
            hit_position = trajectory[0]
            landing_position = trajectory[-1]
            result['hit_height_m'] = -hit_position[2]
            result['above_ground'] = bool(np.all(-trajectory[:, 2] >= self.ball_radius - 1e-06))
            result['crosses_net'] = bool((hit_position[1] - 8) * (landing_position[1] - 8) <= 0 and abs(landing_position[1] - 8) > 1e-06)
            result['constraints_met'] = bool(-1e-06 <= result['constraint_value'] <= 2 + 1e-06)
            camera_points = (self.R @ trajectory.T + self.tvec.reshape(3, 1)).T
            result['in_front_of_camera'] = bool(np.all(camera_points[:, 2] > 0))
            result['valid'] = result['success'] and result['above_ground'] and result['crosses_net'] and result['constraints_met'] and result['in_front_of_camera'] and np.isfinite(result['rmse_px'])
            results.append(result)
        return results

    def refine_automatic_config(self, config, search_radius=3):
        candidates = []
        clip_id = config['clip_id']
        df = self.all_clips[clip_id]
        for hit_offset in range(-search_radius, search_radius + 1):
            for impact_offset in range(-search_radius, search_radius + 1):
                hit = config['hit_frame'] + hit_offset
                impact = config['impact_frame'] + impact_offset
                if hit < df['frame_idx'].min():
                    continue
                if impact > df['frame_idx'].max():
                    continue
                if impact <= hit:
                    continue
                segment = df[(df['frame_idx'] > hit) & (df['frame_idx'] < impact) & (df['ball_visible'] == 1)].dropna(subset=['ball_x', 'ball_y'])
                if len(segment) < 5:
                    continue
                new_config = {'clip_id': clip_id, 'hit_frame': hit, 'impact_frame': impact, 'start_frame': segment['frame_idx'].min(), 'end_frame': segment['frame_idx'].max()}
                results = self.estimate_automatic_speed(new_config)
                for result in results:
                    result['hit_offset'] = hit_offset
                    result['impact_offset'] = impact_offset
                    candidates.append(result)
        return pd.DataFrame(candidates)

    def rank_reconstructions(self, candidates):
        valid = candidates[candidates['valid']].copy()
        if valid.empty:
            return valid
        max_observations = valid['observations'].max()
        valid['observation_penalty'] = 2 * (max_observations - valid['observations'])
        valid['timing_penalty'] = 0.5 * (valid['hit_offset'].abs() + valid['impact_offset'].abs())
        valid['selection_score'] = valid['rmse_px'] + valid['observation_penalty'] + valid['timing_penalty']
        return valid.sort_values('selection_score').reset_index(drop=True)

    def check_net_clearance(self, result):
        params = result['params']
        x0, y0, z0, vx, vy, vz = params
        if abs(vy) < 1e-09:
            return np.nan
        t_net = (8 - y0) / vy
        if not result['hit_time_s'] - 1e-06 <= t_net <= result['flight_duration_s'] + 1e-06:
            return np.nan
        position = self.trajectory_3d(params, np.array([t_net]))[0]
        return -position[2] - self.net_height - self.ball_radius

    def analyze(self, coordinates, clip_id="clip", max_pairs=1):
        """Return best reconstruction or None. max_pairs=3 enables experimental fallback.

        Input must include every third frame at 50 FPS, including invisible rows.
        Camera must be calibrated for the clip's actual view (1920x1080).
        Assumes a near-net attack crossing the net and landing without another contact.
        """
        if max_pairs not in (1, 3):
            raise ValueError("max_pairs must be 1 (baseline) or 3 (experimental fallback)")
        required = ['frame_idx', 'timestamp_sec', 'ball_visible', 'ball_x', 'ball_y']
        df = coordinates[required].copy().sort_values('frame_idx').reset_index(drop=True)
        if df.empty:
            return None
        if not np.all(np.isfinite(df[['frame_idx','timestamp_sec']])) or not np.allclose(df.timestamp_sec, df.frame_idx / self.FPS, atol=.001, rtol=0):
            raise ValueError('Expected timestamps relative to clip at 50 FPS')
        if not np.all(df.frame_idx.diff().dropna() == 3):
            raise ValueError('Expected every third frame, including invisible rows')
        if not df.ball_visible.isin([0,1]).all():
            raise ValueError('ball_visible must be 0 or 1')
        df[['ball_x','ball_y']] = df[['ball_x','ball_y']].astype(float)
        visible = df.loc[df.ball_visible == 1, ['ball_x','ball_y']].to_numpy()
        if not np.isfinite(visible).all() or not ((visible >= 0) & (visible < [1920,1080])).all():
            raise ValueError('Visible coordinates must be finite and inside 1920x1080 image')
        self.all_clips = {clip_id: df}
        scored = calculate_contact_score(calculate_motion_features(smooth_trajectory(df, 'savgol')))
        pairs = detect_event_pairs(scored)
        for rank in range(min(max_pairs, len(pairs))):
            config = self.prepare_automatic_config(clip_id, pairs.iloc[[rank]])
            candidates = self.refine_automatic_config(config, search_radius=3)
            if candidates.empty:
                continue
            ranked = self.rank_reconstructions(candidates)
            if ranked.empty:
                continue
            ranked['net_clearance_m'] = ranked.apply(self.check_net_clearance, axis=1)
            valid = ranked[ranked.net_clearance_m >= 0].sort_values('selection_score')
            if not valid.empty:
                result = valid.iloc[0].to_dict()
                result['pair_rank'] = rank + 1
                result['pair_score'] = float(pairs.iloc[rank].pair_score)
                result['observed_start_to_impact_s'] = result['flight_duration_s']
                result['attack_to_impact_s'] = result['flight_duration_s'] - result['hit_time_s']
                return result
        return None


def load_calibration(match_id, path=None):
    """Load provisional, manually calibrated broadcast-specific parameters."""
    path = Path(path) if path else Path(__file__).with_name('camera_calibration_provisional.json')
    return json.loads(path.read_text(encoding='utf-8'))[str(match_id).removeprefix('match_')]
