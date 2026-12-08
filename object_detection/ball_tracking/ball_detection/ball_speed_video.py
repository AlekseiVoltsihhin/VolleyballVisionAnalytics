import shutil
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


# Downloads a specific time segment from a YouTube video using yt-dlp and ffmpeg.
def download_clip(url: str, start_sec: int, end_sec: int, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    section = f"*{start_sec}-{end_sec}"

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH. Restart PyCharm or check your system PATH.")

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--download-sections", section,
        "--force-keyframes-at-cuts",
        "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "-o", str(out_path),
        url,
    ]
    subprocess.run(cmd, check=True)
    return out_path


# Opens an interactive OpenCV window to manually annotate ball coordinates/visibility and compute pixel speed.
def collect_ball_df(
    video_path: Path,
    match_id: str,
    clip_start_sec: float,
    clip_end_sec: float,
    step_sec: float = 0.06,
) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(fps * step_sec)))

    clicked_pt = {"x": np.nan, "y": np.nan, "clicked": False}
    window_name = "ball_annotator"

    # Mouse callback to record left-click coordinates of the ball.
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_pt["x"] = float(x)
            clicked_pt["y"] = float(y)
            clicked_pt["clicked"] = True

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    rows = []
    frame_idx = 0
    stop_all = False

    try:
        while not stop_all:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                timestamp_sec = round(frame_idx / fps, 3)
                clicked_pt["x"] = np.nan
                clicked_pt["y"] = np.nan
                clicked_pt["clicked"] = False

                while True:
                    vis = frame.copy()
                    cv2.putText(
                        vis,
                        f"{match_id} | t={timestamp_sec}s | LMB: click ball | n: not visible | q: quit",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                    if not np.isnan(clicked_pt["x"]):
                        cx, cy = int(clicked_pt["x"]), int(clicked_pt["y"])
                        cv2.circle(vis, (cx, cy), 8, (0, 255, 0), 2)

                    cv2.imshow(window_name, vis)
                    key = cv2.waitKey(30) & 0xFF

                    if clicked_pt["clicked"]:
                        rows.append({
                            "match_id": match_id,
                            "clip_start_sec": clip_start_sec,
                            "clip_end_sec": clip_end_sec,
                            "frame_idx": frame_idx,
                            "timestamp_sec": timestamp_sec,
                            "ball_visible": 1,
                            "ball_x": clicked_pt["x"],
                            "ball_y": clicked_pt["y"],
                        })
                        break

                    if key == ord("n"):
                        rows.append({
                            "match_id": match_id,
                            "clip_start_sec": clip_start_sec,
                            "clip_end_sec": clip_end_sec,
                            "frame_idx": frame_idx,
                            "timestamp_sec": timestamp_sec,
                            "ball_visible": 0,
                            "ball_x": np.nan,
                            "ball_y": np.nan,
                        })
                        break

                    if key == ord("q"):
                        stop_all = True
                        break

            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    df = pd.DataFrame(rows)
    if not df.empty:
        dt = df["timestamp_sec"].diff()
        dx = df["ball_x"].diff()
        dy = df["ball_y"].diff()
        dist_px = np.hypot(dx, dy)
        # Compute speed only between consecutive frames where the ball is visible in both frames
        valid_step = (df["ball_visible"] == 1) & (df["ball_visible"].shift(1) == 1) & (dt > 0)
        df["dist_px"] = np.where(valid_step, dist_px, np.nan)
        df["speed_px_per_sec"] = np.where(valid_step, dist_px / dt, np.nan)

    return df


if __name__ == "__main__":
    scripts_dir = Path(__file__).resolve().parent
    data_dir = scripts_dir.parent / "data"

    YOUTUBE_URL = "https://www.youtube.com/watch?v=oP94S0rCl8E"
    match_id = "match_003"
    # Select a short active rally segment for frame-by-frame ball annotation
    start_sec, end_sec = 694, 697

    clip_path = data_dir / "clips" / f"{match_id}_{start_sec}_{end_sec}.mp4"

    if not clip_path.exists():
        print("Downloading clip for ball annotation...")
        download_clip(YOUTUBE_URL, start_sec, end_sec, clip_path)

    ball_df = collect_ball_df(
        video_path=clip_path,
        match_id=match_id,
        clip_start_sec=start_sec,
        clip_end_sec=end_sec,
        step_sec=0.06,
    )

    out_csv = data_dir / "annotations" / f"{match_id}_{start_sec}_{end_sec}_ball_df.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ball_df.to_csv(out_csv, index=False)
    print(f"Saved {len(ball_df)} rows to {out_csv}")
    print(ball_df[["timestamp_sec", "ball_visible", "ball_x", "ball_y", "speed_px_per_sec"]].head(10))