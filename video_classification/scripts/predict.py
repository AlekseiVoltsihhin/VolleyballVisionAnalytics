import cv2
import csv
import hashlib
import os
import tempfile
import sys
import torch
import torch.nn as nn
import numpy as np
import torchvision

from collections import deque
from pathlib import Path
from torchvision.models.video import r3d_18, R3D_18_Weights
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]

MATCH = "match_06"
MODEL_NAME = "model_v7"

CLIP_DURATION = 2.5
STRIDE = 0.5
NUM_FRAMES = 16
THRESHOLD = 0.55
BATCH_SIZE = 4

MERGING_METHOD = "weighted_middle"
MAX_NEGATIVE_GAP = 8
WEIGHT_POWER = 4

HIGH_CONFIDENCE_OVERRIDE = True
HIGH_CONFIDENCE_THRESHOLD = 0.97
MIN_PEAK_DISTANCE = 8

START_TIME = 0
END_TIME = float("inf")

VIDEO_PATH = ROOT / f"video_classification/data/raw_videos/{MATCH}.mp4"
MODEL_PATH = ROOT / f"video_classification/weights/{MODEL_NAME}.pth"

CACHE_DIR = ROOT / "video_classification/features/predictions"
REBUILD_CACHE = False

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

transform = R3D_18_Weights.DEFAULT.transforms()


def get_experiment_name(
    match, model_name, stride, threshold,
    merging_method, max_negative_gap, weight_power,
    high_confidence_override=False,
    high_confidence_threshold=0.98,
    min_peak_distance=3
):

    name = (
        f"{match}_{model_name}"
        f"_stride_{stride}"
        f"_{merging_method}"
        f"_gap_{max_negative_gap}"
        f"_threshold_{threshold:.2f}"
    )

    if merging_method == "weighted_middle":
        name += f"_power_{weight_power}"

    if high_confidence_override:

        name += (
            f"_override_{high_confidence_threshold:g}"
            f"_distance_{min_peak_distance}"
        )

    return name


def get_output_path():

    name = get_experiment_name(
        MATCH,
        MODEL_NAME,
        STRIDE,
        THRESHOLD,
        MERGING_METHOD,
        MAX_NEGATIVE_GAP,
        WEIGHT_POWER,
        HIGH_CONFIDENCE_OVERRIDE,
        HIGH_CONFIDENCE_THRESHOLD,
        MIN_PEAK_DISTANCE
    )

    return ROOT / f"video_classification/data/predictions/{name}_segments.csv"


def load_model():

    model = r3d_18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model


def cache_signature(backbone, signature_path=None):

    # Detect changes to the video and preprocessing settings
    stat = VIDEO_PATH.stat()

    settings = (
        str((VIDEO_PATH if signature_path is None else signature_path).resolve()),
        stat.st_size,
        stat.st_mtime_ns,
        CLIP_DURATION,
        STRIDE,
        NUM_FRAMES,
        START_TIME,
        END_TIME,
        str(transform),
        torch.__version__,
        torchvision.__version__,
        cv2.__version__,
        np.__version__
    )

    digest = hashlib.sha256(str(settings).encode())

    # Detect changes to backbone weights
    for name, tensor in backbone.state_dict().items():

        digest.update(name.encode())
        digest.update(
            tensor.cpu().contiguous().numpy().tobytes()
        )

    return digest.hexdigest()


def preprocess(frames):

    indices = np.linspace(
        0, len(frames) - 1, NUM_FRAMES
    ).astype(int)

    selected_frames = [
        cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
        for i in indices
    ]

    clip = torch.from_numpy(np.stack(selected_frames))
    clip = clip.permute(0, 3, 1, 2)
    clip = transform(clip)

    return clip


def extract_batch_features(backbone, clips):

    batch = torch.stack(clips).to(DEVICE)

    with torch.inference_mode():

        features = backbone(batch)

    return features.cpu()


def extract_features(backbone):

    video = cv2.VideoCapture(str(VIDEO_PATH))

    if not video.isOpened():
        raise RuntimeError("Could not open video")

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:

        video.release()
        raise RuntimeError("Invalid FPS")

    frames_per_clip = round(CLIP_DURATION * fps)
    stride_frames = round(STRIDE * fps)

    if not 0 < stride_frames <= frames_per_clip:

        video.release()
        raise ValueError("Invalid stride")

    start_frame = round(START_TIME * fps)

    if END_TIME == float("inf"):
        end_frame = total_frames
    else:
        end_frame = min(
            round(END_TIME * fps),
            total_frames
        )

    video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Store frames belonging to the current sliding window
    frames = deque(maxlen=frames_per_clip)

    features_list = []
    segments = []
    batch = []

    backbone = backbone.to(DEVICE)
    backbone.eval()

    print(
        f"Analyzing: {start_frame / fps:.2f}s - "
        f"{end_frame / fps:.2f}s",
        flush=True
    )

    print(f"Clip duration: {CLIP_DURATION}s", flush=True)
    print(f"Stride: {STRIDE}s", flush=True)

    try:

        # Fill the initial window
        for _ in range(frames_per_clip):

            success, frame = video.read()

            if not success:
                break

            frames.append(frame)

        for clip_start in tqdm(
            range(
                start_frame,
                end_frame - frames_per_clip + 1,
                stride_frames
            ),
            desc="Extracting video features",
            file=sys.stdout
        ):

            if len(frames) < frames_per_clip:
                break

            batch.append(preprocess(frames))

            segments.append({
                "start_time": round(clip_start / fps, 3),
                "end_time": round(
                    (clip_start + frames_per_clip) / fps, 3
                )
            })

            # Extract features from a full batch
            if len(batch) == BATCH_SIZE:

                features = extract_batch_features(
                    backbone, batch
                )

                features_list.append(features)
                batch = []

            # Check if another complete window exists
            if clip_start + stride_frames + frames_per_clip > end_frame:
                continue

            # Move the sliding window forward
            success = True

            for _ in range(stride_frames):

                success, frame = video.read()

                if not success:
                    break

                frames.append(frame)

            if not success:
                break

        # Process the remaining clips
        if batch:

            features = extract_batch_features(
                backbone, batch
            )

            features_list.append(features)

    finally:

        video.release()

    if not features_list:
        raise RuntimeError("No complete video clips found")

    features = torch.cat(features_list)

    return features, segments


def migrate_prediction_cache(backbone, cache_path, signature):

    # Reconstruct the original absolute path while reading metadata
    # from the video in its new location.
    try:
        relative_path = VIDEO_PATH.resolve().relative_to(
            (ROOT / "video_classification/data").resolve()
        )
    except ValueError:
        return None

    old_video_path = ROOT / "data" / relative_path
    old_signature = cache_signature(backbone, old_video_path)
    old_cache_path = CACHE_DIR / (
        f"{MATCH}_{old_signature[:16]}_features.pt"
    )

    if not old_cache_path.is_file() or old_cache_path == cache_path:
        return None

    cached = torch.load(old_cache_path, map_location="cpu", weights_only=True)

    if cached.get("signature") != old_signature:
        return None

    # Keep the original cache and atomically create the new cache file.
    updated = dict(cached, signature=signature)

    with tempfile.NamedTemporaryFile(
        dir=CACHE_DIR, suffix=".tmp", delete=False
    ) as file:
        temp_path = Path(file.name)

    try:
        torch.save(updated, temp_path)
        os.replace(temp_path, cache_path)
    finally:
        temp_path.unlink(missing_ok=True)

    print(f"Migrated cached features: {MATCH}")
    return cached["features"], cached["segments"]


def load_or_extract_features(backbone):

    signature = cache_signature(backbone)

    cache_path = CACHE_DIR / (
        f"{MATCH}_{signature[:16]}_features.pt"
    )

    # Reuse previously extracted features
    if cache_path.exists() and not REBUILD_CACHE:

        cached = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True
        )

        if cached["signature"] == signature:

            print(f"Loading cached features: {MATCH}")

            return cached["features"], cached["segments"]

    if not REBUILD_CACHE:
        migrated = migrate_prediction_cache(backbone, cache_path, signature)
        if migrated is not None:
            return migrated

    # Extract new features
    features, segments = extract_features(backbone)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    torch.save({
        "features": features,
        "segments": segments,
        "signature": signature
    }, cache_path)

    print(f"Saved features: {features.shape}")
    print(f"Cache saved to: {cache_path}")

    return features, segments


def predict_features(classifier, features, segments):

    classifier = classifier.to(DEVICE)
    classifier.eval()

    with torch.inference_mode():

        outputs = classifier(features.to(DEVICE))
        probabilities = torch.softmax(outputs, dim=1)
        probabilities = probabilities[:, 1].cpu().tolist()

    predictions = []

    for segment, probability in zip(segments, probabilities):

        predictions.append({
            "start_time": segment["start_time"],
            "end_time": segment["end_time"],
            "probability": probability,
            "label": int(probability >= THRESHOLD)
        })

    return predictions


def get_center(prediction):

    return (
        prediction["start_time"] +
        prediction["end_time"]
    ) / 2


def select_group_prediction(group):

    # Select the temporal middle of the group
    if MERGING_METHOD == "middle":

        group_center = (
            group[0]["start_time"] +
            group[-1]["end_time"]
        ) / 2

        return min(
            group,
            key=lambda p: (
                abs(get_center(p) - group_center),
                -get_center(p)
            )
        )

    # Select the prediction with the highest probability
    elif MERGING_METHOD == "max_probability":

        return max(
            group,
            key=lambda p: p["probability"]
        )

    # Calculate the probability-weighted temporal center
    elif MERGING_METHOD == "weighted_middle":

        weights = [
            p["probability"] ** WEIGHT_POWER
            for p in group
        ]

        total_weight = sum(weights)

        if total_weight == 0:
            return group[len(group) // 2]

        weighted_center = sum(
            get_center(p) * weight
            for p, weight in zip(group, weights)
        ) / total_weight

        return min(
            group,
            key=lambda p: (
                abs(get_center(p) - weighted_center),
                -p["probability"],
                -get_center(p)
            )
        )

    else:

        raise ValueError(
            f"Unknown merging method: {MERGING_METHOD}"
        )


def merge_predictions(predictions):

    group = []
    negative_gap = 0

    for prediction in predictions:

        prediction["merged_label"] = 0

        if prediction["label"] == 1:

            # Add the positive prediction to the current group
            group.append(prediction)
            negative_gap = 0

        elif group:

            # Count consecutive negative predictions
            negative_gap += 1

            # Finish the group if the gap is too large
            if negative_gap > MAX_NEGATIVE_GAP:

                best = select_group_prediction(group)
                best["merged_label"] = 1

                group = []
                negative_gap = 0

    # Process the final group
    if group:

        best = select_group_prediction(group)
        best["merged_label"] = 1

    return predictions


def apply_high_confidence_override(predictions):

    # Find predictions already selected by merging
    selected_times = [
        get_center(p)
        for p in predictions
        if p["merged_label"] == 1
    ]

    # Find high-confidence predictions
    candidates = [
        p for p in predictions
        if p["probability"] >= HIGH_CONFIDENCE_THRESHOLD
        and p["label"] == 1
        and p["merged_label"] == 0
    ]

    # Process the strongest candidates first
    candidates.sort(
        key=lambda p: p["probability"],
        reverse=True
    )

    min_distance = MIN_PEAK_DISTANCE * STRIDE

    for prediction in candidates:

        center = get_center(prediction)

        # Check the distance to every selected prediction
        sufficiently_far = all(
            abs(center - selected_time) > min_distance
            for selected_time in selected_times
        )

        # Add a new prediction if no selected event is nearby
        if sufficiently_far:

            prediction["merged_label"] = 1

            selected_times.append(center)

    return predictions


def postprocess_predictions(predictions):

    # Apply standard merging
    predictions = merge_predictions(predictions)

    # Add sufficiently distant high-confidence predictions
    if HIGH_CONFIDENCE_OVERRIDE:

        predictions = apply_high_confidence_override(
            predictions
        )

    return predictions


def save_predictions(predictions, output_path):

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "start_time",
                "end_time",
                "probability",
                "label",
                "merged_label"
            ]
        )

        writer.writeheader()
        writer.writerows(predictions)


def main():

    if MERGING_METHOD not in (
        "middle",
        "max_probability",
        "weighted_middle"
    ):
        raise ValueError("Invalid merging method")

    if MAX_NEGATIVE_GAP < 0:
        raise ValueError("Invalid maximum negative gap")

    if WEIGHT_POWER <= 0:
        raise ValueError("Invalid weight power")

    if not 0 <= THRESHOLD <= 1:
        raise ValueError("Invalid threshold")

    if not 0 <= HIGH_CONFIDENCE_THRESHOLD <= 1:
        raise ValueError("Invalid high-confidence threshold")

    if MIN_PEAK_DISTANCE < 0:
        raise ValueError("Invalid minimum peak distance")

    print(f"Device: {DEVICE}", flush=True)
    print(f"Match: {MATCH}", flush=True)
    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"Threshold: {THRESHOLD}", flush=True)
    print(f"Stride: {STRIDE}s", flush=True)
    print(f"Merging method: {MERGING_METHOD}", flush=True)
    print(f"Maximum negative gap: {MAX_NEGATIVE_GAP}")

    if MERGING_METHOD == "weighted_middle":
        print(f"Weight power: {WEIGHT_POWER}")

    print(f"High confidence override: {HIGH_CONFIDENCE_OVERRIDE}")

    if HIGH_CONFIDENCE_OVERRIDE:

        print(
            f"High confidence threshold: "
            f"{HIGH_CONFIDENCE_THRESHOLD:.2%}"
        )

        print(
            f"Minimum peak distance: "
            f"{MIN_PEAK_DISTANCE} strides "
            f"({MIN_PEAK_DISTANCE * STRIDE:.2f}s)"
        )

    model = load_model()

    # Separate the classifier from the backbone
    classifier = model.fc
    model.fc = nn.Identity()
    backbone = model

    # Load or extract features for the entire video
    features, segments = load_or_extract_features(backbone)

    # Classify the extracted features
    predictions = predict_features(
        classifier, features, segments
    )

    # Apply merging and high-confidence override
    predictions = postprocess_predictions(predictions)

    output_path = get_output_path()

    save_predictions(
        predictions,
        output_path
    )

    positive_predictions = [
        p for p in predictions
        if p["label"] == 1
    ]

    merged_predictions = [
        p for p in predictions
        if p["merged_label"] == 1
    ]

    print("\nPrediction results:")
    print(f"Analyzed clips: {len(predictions)}")
    print(f"Positive clips: {len(positive_predictions)}")
    print(f"After postprocessing: {len(merged_predictions)}")

    for p in merged_predictions:

        print(
            f"Rally end: {p['start_time']:.2f}s - "
            f"{p['end_time']:.2f}s | "
            f"Probability: {p['probability']:.2%}"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()