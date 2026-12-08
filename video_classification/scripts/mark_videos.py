
import cv2
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = ROOT / "video_classification/data/raw_videos/match_06.mp4"
LABELS_PATH = ROOT / "video_classification/data/labels/match_06_timestamps.csv"

MAX_WIDTH = 1280
MAX_HEIGHT = 720

# Open video
video = cv2.VideoCapture(str(VIDEO_PATH))

if not video.isOpened():
    raise RuntimeError("Could not open video")

fps = video.get(cv2.CAP_PROP_FPS)
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    video.release()
    raise RuntimeError("Invalid video FPS")

timestamps = []
paused = False
speed = 1.0

# Load previously saved timestamps
if LABELS_PATH.exists():
    with open(LABELS_PATH, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            timestamps.append(float(row["timestamp"]))


# Save timestamps to CSV
def save_labels():
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(LABELS_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["timestamp"])

        for timestamp in sorted(timestamps):
            writer.writerow([timestamp])


# Move video forward or backward
def seek(seconds):
    global frame

    current_frame = video.get(cv2.CAP_PROP_POS_FRAMES) - 1
    target_frame = int(current_frame + seconds * fps)

    target_frame = max(
        0, min(target_frame, total_frames - 1)
    )

    video.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    success, new_frame = video.read()

    if success:
        frame = new_frame


# Resize video for display only
def resize_for_display(frame):
    height, width = frame.shape[:2]

    scale = min(
        MAX_WIDTH / width,
        MAX_HEIGHT / height,
        1.0
    )

    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA
        )

    return frame


# Create resizable window
cv2.namedWindow("Rally Annotation", cv2.WINDOW_NORMAL)

frame_start = time.perf_counter()
success, frame = video.read()

if success:
    preview = resize_for_display(frame)
    height, width = preview.shape[:2]

    cv2.resizeWindow(
        "Rally Annotation", width, height
    )

try:
    while success:

        # Get current timestamp in seconds
        frame_number = video.get(cv2.CAP_PROP_POS_FRAMES) - 1
        timestamp = frame_number / fps

        display = resize_for_display(frame).copy()

        # Display playback information
        cv2.putText(
            display,
            f"Time: {timestamp:.2f}s | "
            f"Marks: {len(timestamps)} | "
            f"Speed: {speed}x",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Rally Annotation", display)

        # Compensate for frame processing time
        elapsed = (time.perf_counter() - frame_start) * 1000

        delay = 30 if paused else max(
            1, round(1000 / (fps * speed) - elapsed)
        )

        key = cv2.waitKeyEx(delay)

        # Enter: mark rally end
        if key in (13, 10):
            timestamps.append(round(timestamp, 3))
            save_labels()

            print(f"Rally end: {timestamp:.2f}s")

        # Space: pause or resume
        elif key == ord(" "):
            paused = not paused

        # Left arrow: rewind 5 seconds
        elif key == 2424832:
            seek(-5)
            frame_start = time.perf_counter()
            continue

        # Right arrow: forward 5 seconds
        elif key == 2555904:
            seek(5)
            frame_start = time.perf_counter()
            continue

        # Increase playback speed
        elif key in (ord("+"), ord("=")):
            speed = min(3.0, speed + 0.25)

        # Decrease playback speed
        elif key == ord("-"):
            speed = max(0.25, speed - 0.25)

        # Backspace: remove last annotation
        elif key == 8:
            if timestamps:
                removed = timestamps.pop()
                save_labels()

                print(f"Removed: {removed:.2f}s")

        # Q: quit
        elif key == ord("q"):
            break

        # Check if the window was closed
        if cv2.getWindowProperty(
            "Rally Annotation",
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

        frame_start = time.perf_counter()

        if not paused:
            success, frame = video.read()

finally:
    save_labels()
    video.release()
    cv2.destroyAllWindows()

print(f"Saved {len(timestamps)} rally ends")
