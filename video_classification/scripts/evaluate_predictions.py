import csv

from pathlib import Path
from predict import get_experiment_name

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

MATCH = "match_06"
MODEL_NAME = "model_v7"

STRIDE = 0.5
THRESHOLD = 0.55

MERGING_METHOD = "weighted_middle"
MAX_NEGATIVE_GAP = 8
WEIGHT_POWER = 4

HIGH_CONFIDENCE_OVERRIDE = True
HIGH_CONFIDENCE_THRESHOLD = 0.97
MIN_PEAK_DISTANCE = 8

TEMPORAL_TOLERANCE = 3.0

EXPERIMENT_NAME = get_experiment_name(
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

PREDICTIONS_PATH = ROOT / (
    f"video_classification/data/predictions/{EXPERIMENT_NAME}_segments.csv"
)

LABELS_PATH = ROOT / f"video_classification/data/labels/{MATCH}_timestamps.csv"

OUTPUT_PATH = ROOT / (
    f"video_classification/data/predictions/{EXPERIMENT_NAME}_evaluation.csv"
)


def load_timestamps():

    with open(LABELS_PATH, "r", newline="") as file:

        reader = csv.DictReader(file)

        return [
            float(row["timestamp"])
            for row in reader
        ]


def load_predictions():

    with open(PREDICTIONS_PATH, "r", newline="") as file:

        reader = csv.DictReader(file)

        return [
            {
                "start_time": float(row["start_time"]),
                "end_time": float(row["end_time"]),
                "probability": float(row["probability"]),
                "label": int(row["label"]),
                "merged_label": int(row["merged_label"])
            }
            for row in reader
        ]


def evaluate(timestamps, predictions):

    results = []

    for prediction in predictions:

        start = prediction["start_time"]
        end = prediction["end_time"]

        # Determine the actual class
        true_label = int(any(
            start <= timestamp < end
            for timestamp in timestamps
        ))

        results.append({
            **prediction,
            "true_label": true_label,
            "correct": prediction["label"] == true_label,
            "merged_correct":
                prediction["merged_label"] == true_label
        })

    return results


def save_results(results):

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(OUTPUT_PATH, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "start_time",
                "end_time",
                "probability",
                "label",
                "merged_label",
                "true_label",
                "correct",
                "merged_correct"
            ]
        )

        writer.writeheader()
        writer.writerows(results)


def print_metrics(title, y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    print(f"\n--- {title} ---")

    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-score:  {f1:.4f}")

    print("\nConfusion Matrix:")
    print(f"True Positives:  {tp}")
    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")


def evaluate_temporal(timestamps, predictions, label_key):

    timestamps = sorted(timestamps)

    # Calculate the center of each positive clip
    predicted_times = sorted(
        (p["start_time"] + p["end_time"]) / 2
        for p in predictions
        if p[label_key] == 1
    )

    index = 0
    tp = 0

    for predicted_time in predicted_times:

        # Define the acceptable time interval
        start = predicted_time - TEMPORAL_TOLERANCE
        end = predicted_time + TEMPORAL_TOLERANCE

        # Skip events outside the acceptable interval
        while index < len(timestamps) and timestamps[index] < start:
            index += 1

        # Match each annotation and prediction only once
        if index < len(timestamps) and timestamps[index] <= end:

            tp += 1
            index += 1

    fp = len(predicted_times) - tp
    fn = len(timestamps) - tp

    return tp, fp, fn


def print_temporal_metrics(
    title, timestamps, predictions, label_key
):

    tp, fp, fn = evaluate_temporal(
        timestamps,
        predictions,
        label_key
    )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0.0
    )

    print(f"\n--- {title} ---")

    print(
        f"Tolerance: +/- {TEMPORAL_TOLERANCE}s "
        f"from clip center"
    )

    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-score:  {f1:.4f}")

    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")


def main():

    if not PREDICTIONS_PATH.is_file():

        raise FileNotFoundError(
            f"Predictions file not found: {PREDICTIONS_PATH}"
        )

    timestamps = load_timestamps()
    predictions = load_predictions()

    if not predictions:
        raise RuntimeError("No predictions to evaluate")

    # Evaluate only the analyzed part of the match
    start = min(
        p["start_time"] for p in predictions
    )

    end = max(
        p["end_time"] for p in predictions
    )

    timestamps = [
        t for t in timestamps
        if start <= t < end
    ]

    results = evaluate(timestamps, predictions)

    save_results(results)

    y_true = [
        row["true_label"] for row in results
    ]

    y_pred = [
        row["label"] for row in results
    ]

    y_merged = [
        row["merged_label"] for row in results
    ]

    baseline = [0] * len(y_true)

    print("--- Dataset information ---")

    print(f"Match: {MATCH}")
    print(f"Model: {MODEL_NAME}")
    print(f"Stride: {STRIDE}s")
    print(f"Threshold: {THRESHOLD}")
    print(f"Merging method: {MERGING_METHOD}")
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

    print(f"Temporal tolerance: +/- {TEMPORAL_TOLERANCE}s")
    print(f"Manual annotations: {len(timestamps)}")
    print(f"Total clips: {len(results)}")
    print(f"Actual positive clips: {sum(y_true)}")
    print(f"Actual negative clips: {len(y_true) - sum(y_true)}")
    print(f"Predicted positives: {sum(y_pred)}")
    print(f"After postprocessing: {sum(y_merged)}")

    print_metrics(
        "Majority Class Baseline",
        y_true,
        baseline
    )

    print_metrics(
        "Strict: R3D-18 without merging",
        y_true,
        y_pred
    )

    print_metrics(
        "Strict: R3D-18 after postprocessing",
        y_true,
        y_merged
    )

    print_temporal_metrics(
        "Temporal: R3D-18 without merging",
        timestamps,
        predictions,
        "label"
    )

    print_temporal_metrics(
        "Temporal: R3D-18 after postprocessing",
        timestamps,
        predictions,
        "merged_label"
    )

    print(f"\nStrict evaluation results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()