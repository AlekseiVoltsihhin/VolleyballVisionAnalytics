import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import csv
import json
import torch
import torch.nn as nn

import train
import predict
import evaluate_predictions

from itertools import product
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.models.video import r3d_18, R3D_18_Weights
from sklearn.metrics import f1_score, average_precision_score
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "model_v6_optimized"

TRAIN_MATCHES = [
    "match_01",
    "match_02",
    "match_03"
]

VAL_MATCH = "match_04"

SEED = 42
DETERMINISTIC = True

FEATURE_BATCH_SIZE = 4

BATCH_SIZES = [
    4, 8, 12, 16, 24, 32
]

LEARNING_RATES = [
    0.0005,
    0.001,
    0.002,
    0.003
]

WEIGHT_DECAYS = [
    0.0
]

EPOCHS = 10

EARLY_STOPPING = False
PATIENCE = 15

TOP_RESULTS = 12

# Prediction parameters
CLIP_DURATION = 2.5
STRIDE = 0.5
NUM_FRAMES = 16
THRESHOLD = 0.55

MERGING_METHOD = "weighted_middle"
MAX_NEGATIVE_GAP = 8
WEIGHT_POWER = 4

HIGH_CONFIDENCE_OVERRIDE = True
HIGH_CONFIDENCE_THRESHOLD = 0.97
MIN_PEAK_DISTANCE = 8

TEMPORAL_TOLERANCE = 3.0

MODEL_PATH = ROOT / (
    f"video_classification/weights/{MODEL_NAME}.pth"
)

CONFIG_PATH = MODEL_PATH.with_suffix(".json")

OUTPUT_PATH = ROOT / (
    f"video_classification/weights/{MODEL_NAME}_optimization.csv"
)

HISTORY_PATH = ROOT / (
    f"video_classification/weights/{MODEL_NAME}_history.csv"
)

DEVICE = train.DEVICE


def configure_scripts():

    # Configure the training script
    train.SEED = SEED
    train.DETERMINISTIC = DETERMINISTIC
    train.FEATURE_BATCH_SIZE = FEATURE_BATCH_SIZE
    train.REBUILD_CACHE = False

    # Configure the prediction script
    predict.MATCH = VAL_MATCH
    predict.MODEL_NAME = MODEL_NAME

    predict.CLIP_DURATION = CLIP_DURATION
    predict.STRIDE = STRIDE
    predict.NUM_FRAMES = NUM_FRAMES
    predict.THRESHOLD = THRESHOLD
    predict.BATCH_SIZE = FEATURE_BATCH_SIZE

    predict.MERGING_METHOD = MERGING_METHOD
    predict.MAX_NEGATIVE_GAP = MAX_NEGATIVE_GAP
    predict.WEIGHT_POWER = WEIGHT_POWER

    predict.HIGH_CONFIDENCE_OVERRIDE = (
        HIGH_CONFIDENCE_OVERRIDE
    )

    predict.HIGH_CONFIDENCE_THRESHOLD = (
        HIGH_CONFIDENCE_THRESHOLD
    )

    predict.MIN_PEAK_DISTANCE = MIN_PEAK_DISTANCE

    predict.START_TIME = 0
    predict.END_TIME = float("inf")

    predict.REBUILD_CACHE = False

    predict.VIDEO_PATH = ROOT / (
        f"video_classification/data/raw_videos/{VAL_MATCH}.mp4"
    )

    # Configure the evaluation script
    evaluate_predictions.MATCH = VAL_MATCH

    evaluate_predictions.LABELS_PATH = ROOT / (
        f"video_classification/data/labels/{VAL_MATCH}_timestamps.csv"
    )

    evaluate_predictions.TEMPORAL_TOLERANCE = (
        TEMPORAL_TOLERANCE
    )


def load_datasets():

    train.set_seed()

    # Load and freeze the pretrained backbone
    model = r3d_18(
        weights=R3D_18_Weights.DEFAULT
    )

    for param in model.parameters():
        param.requires_grad = False

    num_features = model.fc.in_features

    model.fc = nn.Identity()
    model = model.to(DEVICE)
    model.eval()

    # Load features for training
    train_dataset = train.combine_features(
        model,
        TRAIN_MATCHES
    )

    # Load features for clip-level validation
    val_dataset = train.combine_features(
        model,
        [VAL_MATCH]
    )

    # Load sliding-window features for temporal validation
    video_features, segments = (
        predict.load_or_extract_features(model)
    )

    if len(segments) == 0:
        raise RuntimeError("No validation segments found")

    timestamps = evaluate_predictions.load_timestamps()

    # Evaluate only the analyzed part of the match
    start = min(
        segment["start_time"]
        for segment in segments
    )

    end = max(
        segment["end_time"]
        for segment in segments
    )

    timestamps = [
        timestamp
        for timestamp in timestamps
        if start <= timestamp < end
    ]

    if not timestamps:
        raise RuntimeError("No validation annotations found")

    return (
        model,
        num_features,
        train_dataset,
        val_dataset,
        video_features,
        segments,
        timestamps
    )


def evaluate_clips(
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

    with torch.inference_mode():

        for features, labels in val_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model.fc(features)

            loss = criterion(outputs, labels)

            probabilities = torch.softmax(
                outputs, dim=1
            )[:, 1]

            predictions = outputs.argmax(dim=1)

            val_loss += (
                loss.item() * labels.size(0)
            )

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

    return {
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "clip_f1": val_f1,
        "average_precision": average_precision
    }


def evaluate_video(
    model,
    video_features,
    segments,
    timestamps
):

    # Calculate sliding-window probabilities
    predictions = predict.predict_features(
        model.fc,
        video_features,
        segments
    )

    # Apply the fixed postprocessing configuration
    predictions = predict.postprocess_predictions(
        predictions
    )

    tp, fp, fn = evaluate_predictions.evaluate_temporal(
        timestamps,
        predictions,
        "merged_label"
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0.0
    )

    return {
        "temporal_precision": precision,
        "temporal_recall": recall,
        "temporal_f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn
    }


def copy_classifier_weights(model):

    # Copy classifier weights independently of the model
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.fc.state_dict().items()
    }


def run_experiment(
    model,
    num_features,
    train_dataset,
    val_dataset,
    video_features,
    segments,
    timestamps,
    batch_size,
    learning_rate,
    weight_decay
):

    # Reset the seed before every experiment
    train.set_seed()

    # Initialize a new classifier for every configuration
    model.fc = nn.Linear(
        num_features, 2
    ).to(DEVICE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=train.create_generator()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=256,
        shuffle=False,
        generator=train.create_generator()
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    best_f1 = -1.0
    best_result = None
    best_weights = None

    best_clip_f1 = 0.0
    best_average_precision = 0.0

    epochs_without_improvement = 0

    history = []

    for epoch in range(EPOCHS):

        # Train the classification head
        train_loss, train_accuracy = train.train_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Evaluate individual clips
        clip_metrics = evaluate_clips(
            model,
            val_loader,
            criterion
        )

        # Evaluate rally-end detection on the full match
        temporal_metrics = evaluate_video(
            model,
            video_features,
            segments,
            timestamps
        )

        result = {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            **clip_metrics,
            **temporal_metrics
        }

        history.append(result)

        best_clip_f1 = max(
            best_clip_f1,
            clip_metrics["clip_f1"]
        )

        best_average_precision = max(
            best_average_precision,
            clip_metrics["average_precision"]
        )

        current_f1 = temporal_metrics["temporal_f1"]

        # Select the best epoch using temporal F1
        if current_f1 > best_f1:

            best_f1 = current_f1
            best_result = result.copy()

            best_weights = copy_classifier_weights(
                model
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # Stop if temporal F1 does not improve
        if EARLY_STOPPING:

            if epochs_without_improvement >= PATIENCE:
                break

    best_result["epochs_trained"] = len(history)

    best_result["max_clip_f1"] = (
        best_clip_f1
    )

    best_result["max_average_precision"] = (
        best_average_precision
    )

    return best_result, best_weights, history


def save_csv(results, output_path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path, "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)


def save_best_model(model, best_weights, best_result):

    # Restore the classifier from the best experiment
    model.fc.load_state_dict(
        best_weights
    )

    model.eval()

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the full model for compatibility with predict.py
    torch.save(
        model.state_dict(),
        MODEL_PATH
    )

    config = {
        "model_name": MODEL_NAME,

        "train_matches": TRAIN_MATCHES,
        "val_matches": [VAL_MATCH],

        "seed": SEED,
        "deterministic": DETERMINISTIC,

        "feature_batch_size": FEATURE_BATCH_SIZE,

        "max_epochs": EPOCHS,
        "early_stopping": EARLY_STOPPING,
        "patience": PATIENCE,

        "selection_metric": "temporal_f1",

        "best_result": best_result,

        "postprocessing": {
            "clip_duration": CLIP_DURATION,
            "stride": STRIDE,
            "num_frames": NUM_FRAMES,
            "threshold": THRESHOLD,

            "merging_method": MERGING_METHOD,
            "max_negative_gap": MAX_NEGATIVE_GAP,
            "weight_power": WEIGHT_POWER,

            "high_confidence_override":
                HIGH_CONFIDENCE_OVERRIDE,

            "high_confidence_threshold":
                HIGH_CONFIDENCE_THRESHOLD,

            "min_peak_distance": MIN_PEAK_DISTANCE,

            "temporal_tolerance": TEMPORAL_TOLERANCE
        }
    }

    CONFIG_PATH.write_text(
        json.dumps(config, indent=2)
    )

    print(f"\nBest model saved to: {MODEL_PATH}")


def print_results(results):

    print("\n--- Best training configurations ---\n")

    print(
        f"{'Rank':<6}"
        f"{'Batch':<8}"
        f"{'LR':<12}"
        f"{'Decay':<12}"
        f"{'Epoch':<8}"
        f"{'Clip F1':<10}"
        f"{'AP':<10}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'Temp F1':<10}"
    )

    print("-" * 100)

    for i, result in enumerate(
        results[:TOP_RESULTS]
    ):

        print(
            f"{i + 1:<6}"
            f"{result['batch_size']:<8}"
            f"{result['learning_rate']:<12g}"
            f"{result['weight_decay']:<12g}"
            f"{result['epoch']:<8}"
            f"{result['clip_f1']:<10.4f}"
            f"{result['average_precision']:<10.4f}"
            f"{result['temporal_precision']:<12.2%}"
            f"{result['temporal_recall']:<12.2%}"
            f"{result['temporal_f1']:<10.4f}"
        )


def main():

    # Prevent overwriting previous experiments
    if any(
        path.exists()
        for path in (
            MODEL_PATH,
            CONFIG_PATH,
            OUTPUT_PATH,
            HISTORY_PATH
        )
    ):

        raise FileExistsError(
            "Choose a new MODEL_NAME to preserve previous runs"
        )

    if VAL_MATCH in TRAIN_MATCHES:

        raise ValueError(
            "Validation match must not be used for training"
        )

    configure_scripts()

    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_NAME}")
    print(f"Training matches: {TRAIN_MATCHES}")
    print(f"Validation match: {VAL_MATCH}")
    print(f"Seed: {SEED}")

    (
        model,
        num_features,
        train_dataset,
        val_dataset,
        video_features,
        segments,
        timestamps
    ) = load_datasets()

    combinations = list(product(
        BATCH_SIZES,
        LEARNING_RATES,
        WEIGHT_DECAYS
    ))

    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Validation video clips: {len(segments)}")
    print(f"Manual annotations: {len(timestamps)}")

    print(f"Total experiments: {len(combinations)}")
    print(f"Maximum epochs: {EPOCHS}")
    print(f"Early stopping: {EARLY_STOPPING}")
    print(f"Patience: {PATIENCE}")

    results = []
    full_history = []

    best_f1 = -1.0
    best_result = None
    best_weights = None

    progress = tqdm(
        combinations,
        desc="Optimizing training"
    )

    for batch_size, learning_rate, weight_decay in progress:

        result, weights, history = run_experiment(
            model,
            num_features,
            train_dataset,
            val_dataset,
            video_features,
            segments,
            timestamps,
            batch_size,
            learning_rate,
            weight_decay
        )

        results.append(result)
        full_history.extend(history)

        # Save intermediate optimization results
        results.sort(
            key=lambda r: r["temporal_f1"],
            reverse=True
        )

        save_csv(results, OUTPUT_PATH)
        save_csv(full_history, HISTORY_PATH)

        # Track the best configuration
        if result["temporal_f1"] > best_f1:

            best_f1 = result["temporal_f1"]
            best_result = result.copy()
            best_weights = weights

            save_best_model(
                model,
                best_weights,
                best_result
            )

            tqdm.write(
                f"\nNew best configuration: "
                f"Batch={batch_size}, "
                f"LR={learning_rate}, "
                f"Decay={weight_decay}, "
                f"Epoch={result['epoch']}, "
                f"F1={best_f1:.4f}"
            )

        progress.set_postfix({
            "batch": batch_size,
            "lr": learning_rate,
            "f1": f"{result['temporal_f1']:.4f}",
            "best": f"{best_f1:.4f}"
        })

    print_results(results)

    print("\n--- Best overall configuration ---")

    print(
        f"BATCH_SIZE = {best_result['batch_size']}"
    )

    print(
        f"LEARNING_RATE = {best_result['learning_rate']}"
    )

    print(
        f"WEIGHT_DECAY = {best_result['weight_decay']}"
    )

    print(
        f"Best epoch: {best_result['epoch']}"
    )

    print(
        f"Epochs trained: {best_result['epochs_trained']}"
    )

    print(
        f"\nClip F1: "
        f"{best_result['clip_f1']:.4f}"
    )

    print(
        f"Average Precision: "
        f"{best_result['average_precision']:.4f}"
    )

    print(
        f"\nTemporal Precision: "
        f"{best_result['temporal_precision']:.2%}"
    )

    print(
        f"Temporal Recall: "
        f"{best_result['temporal_recall']:.2%}"
    )

    print(
        f"Temporal F1: "
        f"{best_result['temporal_f1']:.4f}"
    )

    print(f"\nTP: {best_result['tp']}")
    print(f"FP: {best_result['fp']}")
    print(f"FN: {best_result['fn']}")

    # Compare against the previous best model
    baseline_f1 = 0.8333333333333334

    improvement = (
        best_result["temporal_f1"] - baseline_f1
    )

    print("\n--- Comparison with Model v3 ---")

    print(f"Model v3 F1: {baseline_f1:.4f}")
    print(f"Optimized F1: {best_f1:.4f}")

    print(
        f"Improvement: "
        f"{improvement * 100:+.2f} percentage points"
    )

    # Restore the best model and save its predictions
    model.fc.load_state_dict(best_weights)

    predictions = predict.predict_features(
        model.fc,
        video_features,
        segments
    )

    predictions = predict.postprocess_predictions(
        predictions
    )

    prediction_path = predict.get_output_path()

    predict.save_predictions(
        predictions,
        prediction_path
    )

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Configuration saved to: {CONFIG_PATH}")
    print(f"Optimization results saved to: {OUTPUT_PATH}")
    print(f"Training history saved to: {HISTORY_PATH}")
    print(f"Predictions saved to: {prediction_path}")


if __name__ == "__main__":
    main()