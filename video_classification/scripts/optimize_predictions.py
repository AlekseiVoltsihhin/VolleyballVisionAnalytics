import csv
import sys
import torch
import torch.nn as nn

import predict
import evaluate_predictions

from itertools import product
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]

MATCH = "match_03"
MODEL_NAME = "model_v2"

STRIDE = 0.5
TEMPORAL_TOLERANCE = 3.0

THRESHOLD = 0.55
MERGING_METHOD = "weighted_middle"
MAX_NEGATIVE_GAP = 8
WEIGHT_POWER = 4

HIGH_CONFIDENCE_THRESHOLDS = [
    0.95, 0.97, 0.98, 0.99, 0.995
]

MIN_PEAK_DISTANCES = [
    3, 5, 8, 10, 12
]

TOP_RESULTS = 20

OUTPUT_PATH = ROOT / (
    f"video_classification/data/predictions/{MATCH}_{MODEL_NAME}"
    f"_stride_{STRIDE}_override_optimization.csv"
)


def configure_scripts():

    # Configure the prediction script
    predict.MATCH = MATCH
    predict.MODEL_NAME = MODEL_NAME
    predict.STRIDE = STRIDE
    predict.THRESHOLD = THRESHOLD

    predict.MERGING_METHOD = MERGING_METHOD
    predict.MAX_NEGATIVE_GAP = MAX_NEGATIVE_GAP
    predict.WEIGHT_POWER = WEIGHT_POWER

    predict.REBUILD_CACHE = False

    predict.VIDEO_PATH = ROOT / (
        f"video_classification/data/raw_videos/{MATCH}.mp4"
    )

    predict.MODEL_PATH = ROOT / (
        f"video_classification/weights/{MODEL_NAME}.pth"
    )

    # Configure the evaluation script
    evaluate_predictions.MATCH = MATCH

    evaluate_predictions.LABELS_PATH = ROOT / (
        f"video_classification/data/labels/{MATCH}_timestamps.csv"
    )

    evaluate_predictions.TEMPORAL_TOLERANCE = (
        TEMPORAL_TOLERANCE
    )


def get_predictions():

    model = predict.load_model()

    # Separate the classifier from the backbone
    classifier = model.fc
    model.fc = nn.Identity()
    backbone = model

    # Load cached features
    features, segments = predict.load_or_extract_features(
        backbone
    )

    # Calculate probabilities only once
    predictions = predict.predict_features(
        classifier,
        features,
        segments
    )

    del model, backbone, classifier, features

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions


def calculate_metrics(timestamps, predictions):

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
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn
    }


def apply_configuration(
    base_predictions,
    enabled,
    confidence_threshold,
    min_peak_distance
):

    # Configure high-confidence override
    predict.HIGH_CONFIDENCE_OVERRIDE = enabled
    predict.HIGH_CONFIDENCE_THRESHOLD = confidence_threshold
    predict.MIN_PEAK_DISTANCE = min_peak_distance

    # Create an independent copy for each experiment
    predictions = [
        p.copy() for p in base_predictions
    ]

    return predict.postprocess_predictions(predictions)


def run_experiment(
    base_predictions,
    timestamps,
    enabled,
    confidence_threshold,
    min_peak_distance
):

    predictions = apply_configuration(
        base_predictions,
        enabled,
        confidence_threshold,
        min_peak_distance
    )

    metrics = calculate_metrics(
        timestamps,
        predictions
    )

    return {
        "threshold": THRESHOLD,
        "merging_method": MERGING_METHOD,
        "max_negative_gap": MAX_NEGATIVE_GAP,
        "weight_power": WEIGHT_POWER,
        "override_enabled": enabled,
        "confidence_threshold": confidence_threshold,
        "min_peak_distance": min_peak_distance,
        "distance_seconds": min_peak_distance * STRIDE,
        "merged_predictions": sum(
            p["merged_label"] for p in predictions
        ),
        **metrics
    }


def create_combinations():

    # Include the original configuration as a baseline
    combinations = [
        (False, 0.98, 3)
    ]

    for threshold, distance in product(
        HIGH_CONFIDENCE_THRESHOLDS,
        MIN_PEAK_DISTANCES
    ):

        combinations.append((
            True,
            threshold,
            distance
        ))

    return combinations


def save_results(results):

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(OUTPUT_PATH, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)


def print_results(results):

    print("\n--- Best configurations ---\n")

    print(
        f"{'Rank':<6}"
        f"{'Override':<12}"
        f"{'Confidence':<14}"
        f"{'Distance':<11}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<10}"
        f"{'TP':<6}"
        f"{'FP':<6}"
        f"{'FN':<6}"
    )

    print("-" * 95)

    for i, result in enumerate(results[:TOP_RESULTS]):

        enabled = result["override_enabled"]

        confidence = (
            f"{result['confidence_threshold']:.2%}"
            if enabled else "-"
        )

        distance = (
            result["min_peak_distance"]
            if enabled else "-"
        )

        print(
            f"{i + 1:<6}"
            f"{str(enabled):<12}"
            f"{confidence:<14}"
            f"{distance:<11}"
            f"{result['precision']:<12.2%}"
            f"{result['recall']:<12.2%}"
            f"{result['f1']:<10.4f}"
            f"{result['tp']:<6}"
            f"{result['fp']:<6}"
            f"{result['fn']:<6}"
        )


def save_best_predictions(base_predictions, best):

    predictions = apply_configuration(
        base_predictions,
        best["override_enabled"],
        best["confidence_threshold"],
        best["min_peak_distance"]
    )

    output_path = predict.get_output_path()

    predict.save_predictions(
        predictions,
        output_path
    )

    print(f"\nBest predictions saved to: {output_path}")


def main():

    configure_scripts()

    print(f"Match: {MATCH}", flush=True)
    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"Stride: {STRIDE}s", flush=True)
    print(f"Device: {predict.DEVICE}", flush=True)

    print(f"Threshold: {THRESHOLD}")
    print(f"Merging method: {MERGING_METHOD}")
    print(f"Maximum negative gap: {MAX_NEGATIVE_GAP}")
    print(f"Weight power: {WEIGHT_POWER}")

    print(
        f"Temporal tolerance: +/- {TEMPORAL_TOLERANCE}s",
        flush=True
    )

    # Load predictions and manual annotations
    base_predictions = get_predictions()

    if not base_predictions:
        raise RuntimeError("No predictions found")

    timestamps = evaluate_predictions.load_timestamps()

    # Evaluate only the analyzed part of the match
    start = min(
        p["start_time"] for p in base_predictions
    )

    end = max(
        p["end_time"] for p in base_predictions
    )

    timestamps = [
        t for t in timestamps
        if start <= t < end
    ]

    combinations = create_combinations()

    print(f"Manual annotations: {len(timestamps)}")
    print(f"Total clips: {len(base_predictions)}")
    print(f"Total experiments: {len(combinations)}", flush=True)

    results = []

    # Test every parameter combination
    for enabled, threshold, distance in tqdm(
        combinations,
        desc="Optimizing high-confidence override",
        file=sys.stdout
    ):

        result = run_experiment(
            base_predictions,
            timestamps,
            enabled,
            threshold,
            distance
        )

        results.append(result)

    # Sort configurations by F1-score
    results.sort(
        key=lambda r: r["f1"],
        reverse=True
    )

    save_results(results)
    print_results(results)

    best = results[0]

    baseline = next(
        r for r in results
        if not r["override_enabled"]
    )

    best_override = next(
        r for r in results
        if r["override_enabled"]
    )

    print("\n--- Best override configuration ---")

    print(
        f"Confidence threshold: "
        f"{best_override['confidence_threshold']}"
    )

    print(
        f"Minimum peak distance: "
        f"{best_override['min_peak_distance']}"
    )

    print(f"F1-score: {best_override['f1']:.4f}")

    print("\n--- Best overall configuration ---")

    print(
        f"HIGH_CONFIDENCE_OVERRIDE = "
        f"{best['override_enabled']}"
    )

    if best["override_enabled"]:

        print(
            f"HIGH_CONFIDENCE_THRESHOLD = "
            f"{best['confidence_threshold']}"
        )

        print(
            f"MIN_PEAK_DISTANCE = "
            f"{best['min_peak_distance']}"
        )

    print(f"\nPrecision: {best['precision']:.2%}")
    print(f"Recall:    {best['recall']:.2%}")
    print(f"F1-score:  {best['f1']:.4f}")

    print(f"\nTrue Positives:  {best['tp']}")
    print(f"False Positives: {best['fp']}")
    print(f"False Negatives: {best['fn']}")

    # Compare against the original weighted-middle configuration
    print("\n--- Comparison with baseline ---")

    improvement = best["f1"] - baseline["f1"]

    print(f"Baseline F1: {baseline['f1']:.4f}")
    print(f"Best F1:     {best['f1']:.4f}")

    print(
        f"Improvement: "
        f"{improvement * 100:+.2f} percentage points"
    )

    print(
        f"Additional predictions: "
        f"{best['merged_predictions'] - baseline['merged_predictions']}"
    )

    save_best_predictions(
        base_predictions,
        best
    )

    print(f"\nAll results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()