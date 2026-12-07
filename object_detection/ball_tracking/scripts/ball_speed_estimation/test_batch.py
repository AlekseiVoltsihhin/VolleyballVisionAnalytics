"""Run the estimator on annotation CSV files and export a batch summary."""
import argparse
from pathlib import Path
import pandas as pd
from speed_estimation import SpeedEstimator, load_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, default=Path(__file__).resolve().parent.parent/'data'/'annotations')
    parser.add_argument('--output', type=Path, default=Path('speed_results.csv'))
    parser.add_argument('--max-pairs', type=int, choices=[1,3], default=1)
    args = parser.parse_args()
    rows = []
    paths = sorted(args.annotations.glob('*_ball_df.csv'))
    if not paths:
        parser.error(f'No annotation CSVs in {args.annotations}')
    for path in paths:
        clip_id = path.stem.removesuffix('_ball_df')
        match_id = clip_id.split('_')[1]
        row = {'clip_id':clip_id, 'status':'no_valid_reconstruction'}
        try:
            r = SpeedEstimator(load_calibration(match_id)).analyze(pd.read_csv(path), clip_id, args.max_pairs)
            if r is not None:
                row.update(status='reconstructed', **{k:r[k] for k in ('hit_frame','impact_frame','hit_side','hit_speed_kmh','impact_speed_kmh','rmse_px','net_clearance_m','observations','pair_rank','pair_score','attack_to_impact_s')})
        except (ValueError, KeyError) as e:
            row.update(status='invalid_input', error=str(e))
        rows.append(row)
        print(clip_id, row['status'], row.get('hit_speed_kmh',''), flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
