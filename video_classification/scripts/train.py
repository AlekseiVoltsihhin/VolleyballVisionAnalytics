import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import csv
import hashlib
import json
import random
import tempfile
import cv2
import numpy as np
import torchvision
import video_tensor_dataset
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from torchvision.models.video import r3d_18, R3D_18_Weights
from sklearn.metrics import f1_score, average_precision_score

from video_tensor_dataset import VolleyballDataset


ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "model_v7"

MODEL_PATH = ROOT / f"video_classification/weights/{MODEL_NAME}.pth"
HISTORY_PATH = MODEL_PATH.with_suffix(".csv")
CONFIG_PATH = MODEL_PATH.with_suffix(".json")

TRAIN_MATCHES = [
    "match_01",
    "match_02",
    "match_03",
    "match_04"

]

SPLIT_MATCH = "match_05"
TRAIN_RATIO = 0.5

TEST_MATCHES = [
    "match_06"
]

SEED = 42
DETERMINISTIC = True

CACHE_DIR = ROOT / "video_classification/features"
REBUILD_CACHE = False

FEATURE_BATCH_SIZE = 4
BATCH_SIZE = 24

EPOCHS = 50
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.0

EARLY_STOPPING = False
PATIENCE = 15

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed():

    # Reset all random number generators
    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = DETERMINISTIC
    torch.backends.cudnn.benchmark = not DETERMINISTIC

    torch.use_deterministic_algorithms(DETERMINISTIC)


def create_generator():

    # Create an independent random number generator
    generator = torch.Generator()
    generator.manual_seed(SEED)

    return generator


def cache_signature(dataset, loader_source=None):

    # Detect changes to metadata, clips and preprocessing
    digest = hashlib.sha256(dataset.csv_path.read_bytes())

    if loader_source is None:
        loader_source = Path(video_tensor_dataset.__file__).read_bytes()

    digest.update(loader_source)

    digest.update(str((
        torch.__version__,
        torchvision.__version__,
        video_tensor_dataset.cv2.__version__,
        video_tensor_dataset.np.__version__,
        str(R3D_18_Weights.DEFAULT)
    )).encode())

    for sample in dataset.samples:

        path = dataset.dataset_dir / sample["filename"]
        stat = path.stat()

        digest.update(str((
            sample["filename"],
            stat.st_size,
            stat.st_mtime_ns
        )).encode())

    return digest.hexdigest()


def legacy_cache_matches(dataset, signature):

    # Reconstruct the old loader source by reversing only the path change.
    source = Path(video_tensor_dataset.__file__).read_bytes()
    new_line = b'CLIPS_DIR = ROOT / "video_classification/data/clips"'
    old_line = b'CLIPS_DIR = ROOT / "data/clips"'

    if source.count(new_line) != 1:
        return False

    legacy_source = source.replace(new_line, old_line, 1)

    # Git or an editor may have converted line endings during migration.
    lf_source = legacy_source.replace(b"\r\n", b"\n")
    candidates = (legacy_source, lf_source, lf_source.replace(b"\n", b"\r\n"))

    return any(
        cache_signature(dataset, candidate) == signature
        for candidate in dict.fromkeys(candidates)
    )


def migrate_cached_features(cached, cache_path, signature):

    # Replace the cache only after the new file is fully written.
    updated = dict(cached, signature=signature)

    with tempfile.NamedTemporaryFile(
        dir=cache_path.parent, suffix=".tmp", delete=False
    ) as file:
        temp_path = Path(file.name)

    try:
        torch.save(updated, temp_path)
        os.replace(temp_path, cache_path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_or_extract_features(model, match):

    dataset = VolleyballDataset(match=match)

    if len(dataset) == 0:
        raise RuntimeError(f"Empty dataset: {match}")

    cache_path = CACHE_DIR / f"{match}_features.pt"
    signature = cache_signature(dataset)

    # Reuse cached features
    if cache_path.exists() and not REBUILD_CACHE:

        cached = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True
        )

        if cached.get("signature") == signature:

            print(f"Loading cached features: {match}")

            return TensorDataset(
                cached["features"],
                cached["labels"]
            )

        # Accept the previous signature only if all its original inputs match.
        if legacy_cache_matches(dataset, cached.get("signature")):

            migrate_cached_features(cached, cache_path, signature)
            print(f"Migrated cached features: {match}")

            return TensorDataset(
                cached["features"],
                cached["labels"]
            )

    loader = DataLoader(
        dataset,
        batch_size=FEATURE_BATCH_SIZE,
        shuffle=False,
        generator=create_generator()
    )

    features_list = []
    labels_list = []

    # Extract features using the frozen backbone
    model.eval()

    with torch.no_grad():

        for clips, labels in tqdm(
            loader,
            desc=f"Extracting {match} features"
        ):

            features = model(clips.to(DEVICE))

            features_list.append(features.cpu())
            labels_list.append(labels.cpu().long())

    features = torch.cat(features_list)
    labels = torch.cat(labels_list)

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save({
        "features": features,
        "labels": labels,
        "signature": signature
    }, cache_path)

    print(f"Saved {match} features: {features.shape}")

    return TensorDataset(features, labels)


def combine_datasets(datasets):

    # Combine multiple feature datasets
    return TensorDataset(

        torch.cat([
            dataset.tensors[0]
            for dataset in datasets
        ]),

        torch.cat([
            dataset.tensors[1]
            for dataset in datasets
        ])
    )


def combine_features(model, matches):

    datasets = [
        load_or_extract_features(model, match)
        for match in matches
    ]

    return combine_datasets(datasets)


def get_video_duration(match):

    # Calculate the duration of the original match video
    video_path = ROOT / f"video_classification/data/raw_videos/{match}.mp4"

    video = cv2.VideoCapture(str(video_path))

    try:

        if not video.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        fps = video.get(cv2.CAP_PROP_FPS)

        frame_count = video.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        if fps <= 0 or frame_count <= 0:
            raise RuntimeError(
                f"Invalid video metadata: {match}"
            )

        return frame_count / fps

    finally:

        video.release()


def split_match_features(model, match):

    # Load features of the entire match
    dataset = VolleyballDataset(match=match)

    feature_dataset = load_or_extract_features(
        model,
        match
    )

    features, labels = feature_dataset.tensors

    if len(dataset.samples) != len(features):
        raise RuntimeError(
            "Feature count does not match dataset size"
        )

    # Split the match chronologically
    video_duration = get_video_duration(match)

    split_time = video_duration * TRAIN_RATIO

    train_indices = []
    val_indices = []

    excluded_clips = 0

    for index, sample in enumerate(dataset.samples):

        start_time = float(sample["start_time"])
        end_time = float(sample["end_time"])

        # Use clips from the first half for training
        if end_time <= split_time:

            train_indices.append(index)

        # Use clips from the second half for validation
        elif start_time >= split_time:

            val_indices.append(index)

        # Exclude clips overlapping the split boundary
        else:

            excluded_clips += 1

    if not train_indices or not val_indices:

        raise RuntimeError(
            f"Invalid chronological split: {match}"
        )

    train_dataset = TensorDataset(
        features[train_indices],
        labels[train_indices]
    )

    val_dataset = TensorDataset(
        features[val_indices],
        labels[val_indices]
    )

    print(f"\n--- Chronological split: {match} ---")

    print(f"Video duration: {video_duration:.2f}s")
    print(f"Split timestamp: {split_time:.2f}s")

    print(f"Training clips: {len(train_dataset)}")
    print(f"Validation clips: {len(val_dataset)}")
    print(f"Excluded overlapping clips: {excluded_clips}")

    split_information = {
        "match": match,
        "train_ratio": TRAIN_RATIO,
        "video_duration": video_duration,
        "split_time": split_time,
        "training_clips": len(train_dataset),
        "validation_clips": len(val_dataset),
        "excluded_clips": excluded_clips
    }

    return (
        train_dataset,
        val_dataset,
        split_information
    )


def validate_configuration():

    matches = (
        TRAIN_MATCHES
        + [SPLIT_MATCH]
        + TEST_MATCHES
    )

    if len(set(matches)) != len(matches):

        raise ValueError(
            "Matches must not appear in multiple splits"
        )

    if not TRAIN_MATCHES:

        raise ValueError(
            "Training matches are required"
        )

    if not 0 < TRAIN_RATIO < 1:

        raise ValueError(
            "TRAIN_RATIO must be between 0 and 1"
        )

    # Only training and validation clips are required
    for match in TRAIN_MATCHES + [SPLIT_MATCH]:

        dataset_path = ROOT / (
            f"video_classification/data/clips/{match}/dataset.csv"
        )

        if not dataset_path.is_file():

            raise FileNotFoundError(
                f"Generate dataset for {match} first"
            )

    # Prevent overwriting previous experiments
    if any(
        path.exists()
        for path in (
            MODEL_PATH,
            HISTORY_PATH,
            CONFIG_PATH
        )
    ):

        raise FileExistsError(
            "Choose a new MODEL_NAME to preserve previous runs"
        )

    if BATCH_SIZE <= 0 or FEATURE_BATCH_SIZE <= 0:
        raise ValueError("Batch sizes must be positive")

    if LEARNING_RATE <= 0:
        raise ValueError("Learning rate must be positive")

    if WEIGHT_DECAY < 0:
        raise ValueError("Weight decay cannot be negative")

    if EPOCHS <= 0:
        raise ValueError("Epochs must be positive")

    if EARLY_STOPPING and PATIENCE <= 0:
        raise ValueError("Patience must be positive")


def save_configuration(split_information):

    matches = TRAIN_MATCHES + [SPLIT_MATCH]

    config = {
        "model_name": MODEL_NAME,

        "train_matches": TRAIN_MATCHES,
        "split_match": SPLIT_MATCH,
        "test_matches": TEST_MATCHES,

        "split_information": split_information,

        "feature_batch_size": FEATURE_BATCH_SIZE,
        "batch_size": BATCH_SIZE,

        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,

        "early_stopping": EARLY_STOPPING,
        "patience": PATIENCE,

        "seed": SEED,
        "deterministic": DETERMINISTIC,

        "selection_metric": "clip_f1",

        "weights": str(R3D_18_Weights.DEFAULT),

        "dataset_signatures": {
            match: cache_signature(
                VolleyballDataset(match=match)
            )
            for match in matches
        }
    }

    CONFIG_PATH.write_text(
        json.dumps(config, indent=2)
    )


def save_history(history):

    with HISTORY_PATH.open(
        "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0])
        )

        writer.writeheader()
        writer.writerows(history)


def print_dataset_information(name, dataset):

    labels = dataset.tensors[1]

    positive_count = (
        labels == 1
    ).sum().item()

    negative_count = (
        labels == 0
    ).sum().item()

    print(f"\n--- {name} dataset ---")

    print(f"Total samples: {len(dataset)}")
    print(f"Positive samples: {positive_count}")
    print(f"Negative samples: {negative_count}")

    print(
        f"Positive ratio: "
        f"{positive_count / len(dataset):.2%}"
    )


def train_epoch(
    model,
    train_loader,
    criterion,
    optimizer
):

    # Train only the classification head
    model.eval()
    model.fc.train()

    train_loss = 0
    train_correct = 0

    for features, labels in train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model.fc(features)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == labels
        ).sum().item()

    train_loss /= len(train_loader.dataset)

    train_accuracy = (
        train_correct / len(train_loader.dataset)
    )

    return train_loss, train_accuracy


def validate_epoch(
    model,
    val_loader,
    criterion
):

    model.eval()

    val_loss = 0
    val_correct = 0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model.fc(features)

            loss = criterion(outputs, labels)

            probabilities = torch.softmax(
                outputs, dim=1
            )[:, 1]

            predictions = outputs.argmax(dim=1)

            val_loss += loss.item() * labels.size(0)

            val_correct += (
                predictions == labels
            ).sum().item()

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

    val_loss /= len(val_loader.dataset)

    val_accuracy = (
        val_correct / len(val_loader.dataset)
    )

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    average_precision = average_precision_score(
        all_labels,
        all_probabilities
    )

    return (
        val_loss,
        val_accuracy,
        val_f1,
        average_precision
    )


def main():

    validate_configuration()

    set_seed()

    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_NAME}")

    print(f"Training matches: {TRAIN_MATCHES}")
    print(f"Split match: {SPLIT_MATCH}")
    print(f"Training ratio: {TRAIN_RATIO:.0%}")
    print(f"Test matches: {TEST_MATCHES}")

    print(f"Seed: {SEED}")
    print(f"Deterministic: {DETERMINISTIC}")

    print(f"Feature batch size: {FEATURE_BATCH_SIZE}")
    print(f"Training batch size: {BATCH_SIZE}")

    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")

    print(f"Epochs: {EPOCHS}")
    print(f"Early stopping: {EARLY_STOPPING}")

    # Load and freeze the pretrained backbone
    model = r3d_18(
        weights=R3D_18_Weights.DEFAULT
    )

    for param in model.parameters():
        param.requires_grad = False

    # Temporarily remove the classification head
    num_features = model.fc.in_features
    model.fc = nn.Identity()

    model = model.to(DEVICE)

    # Load full training matches
    full_train_dataset = combine_features(
        model,
        TRAIN_MATCHES
    )

    # Split Match 05 into training and validation
    (
        partial_train_dataset,
        val_dataset,
        split_information
    ) = split_match_features(
        model,
        SPLIT_MATCH
    )

    # Combine full training matches with the first half
    # of Match 05
    train_dataset = combine_datasets([
        full_train_dataset,
        partial_train_dataset
    ])

    print_dataset_information(
        "Training",
        train_dataset
    )

    print_dataset_information(
        "Validation",
        val_dataset
    )

    # Reset the seed after feature extraction
    set_seed()

    # Initialize a new classification head
    model.fc = nn.Linear(
        num_features,
        2
    ).to(DEVICE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=create_generator()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        generator=create_generator()
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    save_configuration(split_information)

    history = []

    best_f1 = -1.0
    best_epoch = 0

    epochs_without_improvement = 0

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"\nTrainable parameters: {trainable_parameters}")

    for epoch in range(EPOCHS):

        # Training
        train_loss, train_accuracy = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Validation
        (
            val_loss,
            val_accuracy,
            val_f1,
            average_precision
        ) = validate_epoch(
            model,
            val_loader,
            criterion
        )

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        print(f"Train loss: {train_loss:.4f}")
        print(f"Train accuracy: {train_accuracy:.2%}")

        print(f"Val loss: {val_loss:.4f}")
        print(f"Val accuracy: {val_accuracy:.2%}")
        print(f"Val F1-score: {val_f1:.4f}")

        print(
            f"Val Average Precision: "
            f"{average_precision:.4f}"
        )

        history.append({
            "epoch": epoch + 1,

            "train_loss": train_loss,
            "train_accuracy": train_accuracy,

            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_f1": val_f1,

            "average_precision": average_precision
        })

        save_history(history)

        # Save the model with the highest validation F1
        if val_f1 > best_f1:

            best_f1 = val_f1
            best_epoch = epoch + 1

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("Best model saved!")

        else:

            epochs_without_improvement += 1

        # Stop training if validation F1 stops improving
        if EARLY_STOPPING:

            if epochs_without_improvement >= PATIENCE:

                print(
                    f"\nEarly stopping at epoch {epoch + 1}"
                )

                break

    print("\n--- Training completed ---")

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1: {best_f1:.4f}")

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"History saved to: {HISTORY_PATH}")
    print(f"Configuration saved to: {CONFIG_PATH}")

    print(f"\nReserved test matches: {TEST_MATCHES}")


if __name__ == "__main__":
    main()