
import cv2
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MATCH = "match_06"
REGENERATE = False

VIDEO_PATH = ROOT / f"video_classification/data/raw_videos/{MATCH}.mp4"
LABELS_PATH = ROOT / f"video_classification/data/labels/{MATCH}_timestamps.csv"
OUTPUT_DIR = ROOT / f"video_classification/data/clips/{MATCH}"
DATASET_PATH = OUTPUT_DIR / "dataset.csv"

CLIP_DURATION = 2.5
NEGATIVE_RATIO = 2
SAFETY_MARGIN = 0.5


OFFSETS = [2.0, 1.5, 1.0, 0.5]

random.seed(42)

if DATASET_PATH.exists() and not REGENERATE:
    raise SystemExit(f"Dataset already exists: {DATASET_PATH}. Set REGENERATE=True to replace it.")

# Create output directories
positive_dir = OUTPUT_DIR / "rally_end"
negative_dir = OUTPUT_DIR / "no_rally_end"

positive_dir.mkdir(parents=True, exist_ok=True)
negative_dir.mkdir(parents=True, exist_ok=True)

# Load rally end timestamps
timestamps = []

with open(LABELS_PATH, "r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        timestamp = float(row["timestamp"])
        timestamps.append(timestamp)

timestamps = sorted(set(timestamps))

# Open original video
video = cv2.VideoCapture(str(VIDEO_PATH))

if not video.isOpened():
    raise RuntimeError("Could not open video")

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    raise RuntimeError("Invalid video FPS")

frames_per_clip = round(fps * CLIP_DURATION)

# Use the entire video
annotated_frames = total_frames

fourcc = cv2.VideoWriter_fourcc(*"mp4v")


dataset = []

print(f"Video duration: {total_frames / fps:.2f}s")
print(f"Total rally ends: {len(timestamps)}")


# Check clip boundaries; match-level split is assigned in train.py
def get_split(start_frame):
    end_frame = start_frame + frames_per_clip

    if 0 <= start_frame and end_frame <= annotated_frames:
        return "all"

    return None


# Extract and save video clip
def save_clip(start_frame, output_path):
    video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []

    for _ in range(frames_per_clip):
        success, frame = video.read()

        if not success:
            return False

        frames.append(frame)

    writer = cv2.VideoWriter(
        str(output_path), fourcc, fps, (width, height)
    )

    if not writer.isOpened():
        writer.release()
        raise RuntimeError("Could not create clip")

    for frame in frames:
        writer.write(frame)

    writer.release()
    return True


# Add clip information to dataset
def add_sample(output_path, start_frame, label, split):
    dataset.append({
        "filename": output_path.relative_to(
            OUTPUT_DIR
        ).as_posix(),
        "start_time": round(start_frame / fps, 3),
        "end_time": round(
            (start_frame + frames_per_clip) / fps, 3
        ),
        "label": label,
        "split": split
    })


# Count positive samples in each split
positive_counts = {
    "all": 0
}

positive_count = 0

# Generate positive samples
print("\nGenerating positive samples...")

for timestamp in timestamps:
    for offset in OFFSETS:

        start_frame = round((timestamp - offset) * fps)

        split = get_split(start_frame)

        if split is None:
            continue

        output_path = positive_dir / (
            f"positive_{positive_count:04d}.mp4"
        )

        if save_clip(start_frame, output_path):
            add_sample(output_path, start_frame, 1, split)

            positive_count += 1
            positive_counts[split] += 1

print(f"Generated {positive_count} positive samples")


# Check if a clip can be a negative sample
def is_negative(start_frame):
    start = start_frame / fps
    end = (start_frame + frames_per_clip) / fps

    for timestamp in timestamps:
        if start - SAFETY_MARGIN <= timestamp <= end + SAFETY_MARGIN:
            return False

    return True


# Find negative candidates for each split
negative_candidates = {
    "all": []
}

stride_frames = max(1, round(0.5 * fps))

for start_frame in range(
    0,
    annotated_frames - frames_per_clip + 1,
    stride_frames
):
    split = get_split(start_frame)

    if split is not None and is_negative(start_frame):
        negative_candidates[split].append(start_frame)


# Generate negative samples
print("\nGenerating negative samples...")

negative_count = 0

for split in ["all"]:

    target_count = positive_counts[split] * NEGATIVE_RATIO

    candidates = negative_candidates[split]

    selected = random.sample(
        candidates,
        min(target_count, len(candidates))
    )

    for start_frame in sorted(selected):

        output_path = negative_dir / (
            f"negative_{negative_count:04d}.mp4"
        )

        if save_clip(start_frame, output_path):
            add_sample(output_path, start_frame, 0, split)

            negative_count += 1

video.release()

print(f"Generated {negative_count} negative samples")

# Save dataset information to CSV
with open(DATASET_PATH, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "start_time",
            "end_time",
            "label",
            "split"
        ]
    )

    writer.writeheader()
    writer.writerows(dataset)


# Print dataset statistics
print("\nDataset statistics:")

for split in ["all"]:

    positives = sum(
        row["label"] == 1 and row["split"] == split
        for row in dataset
    )

    negatives = sum(
        row["label"] == 0 and row["split"] == split
        for row in dataset
    )

    print(
        f"{split}: {positives} positive, "
        f"{negatives} negative, "
        f"{positives + negatives} total"
    )

print(f"\nTotal clips: {len(dataset)}")
print(f"Dataset saved to: {DATASET_PATH}")
