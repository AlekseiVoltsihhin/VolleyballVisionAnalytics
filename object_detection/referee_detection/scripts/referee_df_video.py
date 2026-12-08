import subprocess
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


# Downloads a specific time segment from a YouTube video using yt-dlp.
def download_clip(url: str, start_sec: int, end_sec: int, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    section = f"*{start_sec}-{end_sec}"

    cmd = [
        "yt-dlp",
        "--download-sections", section,
        "--force-keyframes-at-cuts",
        "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "-o", str(out_path),
        url,
    ]
    subprocess.run(cmd, check=True)
    return out_path


# Opens an interactive OpenCV window to manually label referee hand signals with undo support.
def collect_referee_df(
    video_path: Path,
    match_id: str,
    clip_start_sec: float,
    clip_end_sec: float,
    step_sec: float = 0.5,
) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(round(fps * step_sec)))
    target_frames = list(range(0, total_frames, frame_step))

    key_to_signal = {
        ord("0"): "none",
        ord("1"): "point_left",
        ord("2"): "point_right",
        ord("3"): "fault",
        ord("4"): "timeout",
    }
    valid_keys = set(key_to_signal.keys()) | {ord("n"), ord("b"), ord("q")}

    rows = []
    idx = 0

    try:
        while idx < len(target_frames):
            frame_idx = target_frames[idx]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            timestamp_sec = round(frame_idx / fps, 3)
            vis_frame = frame.copy()
            cv2.putText(
                vis_frame,
                f"{match_id} | {idx + 1}/{len(target_frames)} | t={timestamp_sec}s | 0-4, n-not vis, b-back, q-stop",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv2.imshow("referee_annotator", vis_frame)

            # Ignore any accidental key presses
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key in valid_keys:
                    break

            if key == ord("q"):
                break

            # Step back one frame and remove the last recorded label
            if key == ord("b"):
                if idx > 0 and rows:
                    rows.pop()
                    idx -= 1
                continue

            signal = key_to_signal.get(key, "none")
            visible = 0 if key == ord("n") else 1

            rows.append({
                "match_id": match_id,
                "clip_start_sec": clip_start_sec,
                "clip_end_sec": clip_end_sec,
                "frame_idx": frame_idx,
                "timestamp_sec": timestamp_sec,
                "referee_visible": visible,
                "x1": np.nan,
                "y1": np.nan,
                "x2": np.nan,
                "y2": np.nan,
                "signal": signal,
            })
            idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return pd.DataFrame(rows)

if __name__ == "__main__":
    YOUTUBE_URL = "https://www.youtube.com/watch?v=oP94S0rCl8E"
    match_id = "match_003"
    start_sec, end_sec = 2437, 2440  # 3-minute active gameplay segment with referee signals
    clip_path = Path(f"data/clips/{match_id}_{start_sec}_{end_sec}.mp4")

    if not clip_path.exists():
        print("Downloading clip...")
        download_clip(YOUTUBE_URL, start_sec, end_sec, clip_path)

    print("Starting annotation. Press keys while the video window is active:")
    print("0 - none | 1 - point left | 2 - point right | 3 - fault | 4 - timeout | n - referee not visible | q - quit")

    referee_df = collect_referee_df(
        video_path=clip_path,
        match_id=match_id,
        clip_start_sec=start_sec,
        clip_end_sec=end_sec,
        step_sec=0.5,
    )

    out_csv = Path(f"data/annotations/{match_id}_{start_sec}_{end_sec}_referee_df.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    referee_df.to_csv(out_csv, index=False)
    print(f"Saved {len(referee_df)} rows to {out_csv}")
    print(referee_df["signal"].value_counts())

