import cv2
import time

import evaluate_predictions as evaluation

MATCH = evaluation.MATCH
MODEL_NAME = evaluation.MODEL_NAME

VIDEO_PATH = (
    evaluation.ROOT / f"video_classification/data/raw_videos/{MATCH}.mp4"
)

PREDICTIONS_PATH = evaluation.PREDICTIONS_PATH
TEMPORAL_TOLERANCE = evaluation.TEMPORAL_TOLERANCE

USE_MERGED = True

SHOW_TP = True
SHOW_FP = True
SHOW_FN = True

CLIP_DURATION = 2.5
SEEK_SECONDS = 5

MAX_WIDTH = 1280
MAX_HEIGHT = 720

WINDOW_NAME = "Rally End Review"


def get_center(prediction):

    return (
        prediction["start_time"] +
        prediction["end_time"]
    ) / 2


def match_predictions(timestamps, predictions):

    label_key = "merged_label" if USE_MERGED else "label"

    positives = [
        p.copy() for p in predictions
        if p[label_key] == 1
    ]

    positives.sort(key=get_center)

    events = []
    matched_timestamps = set()
    index = 0

    for prediction in positives:

        center = get_center(prediction)

        start = center - TEMPORAL_TOLERANCE
        end = center + TEMPORAL_TOLERANCE

        # Skip annotations outside the acceptable interval
        while index < len(timestamps) and timestamps[index] < start:
            index += 1

        # Match each annotation only once
        if index < len(timestamps) and timestamps[index] <= end:

            prediction["status"] = "TP"
            prediction["actual_time"] = timestamps[index]
            prediction["actual_index"] = index + 1

            matched_timestamps.add(index)

            index += 1

        else:

            prediction["status"] = "FP"
            prediction["actual_time"] = None
            prediction["actual_index"] = None

        prediction["seek_time"] = prediction["start_time"]
        prediction["stop_time"] = prediction["end_time"]
        prediction["event_time"] = center

        events.append(prediction)

    # Add unmatched annotations as false negatives
    for i, timestamp in enumerate(timestamps):

        if i not in matched_timestamps:

            nearby_predictions = [
                p for p in predictions
                if abs(
                    get_center(p) - timestamp
                ) <= TEMPORAL_TOLERANCE
            ]

            # Find the highest probability near the missed event
            max_probability = max(
                (p["probability"] for p in nearby_predictions),
                default=None
            )

            events.append({
                "status": "FN",
                "start_time": None,
                "end_time": None,
                "probability": max_probability,
                "actual_time": timestamp,
                "actual_index": i + 1,
                "seek_time": max(
                    0, timestamp - CLIP_DURATION / 2
                ),
                "stop_time": timestamp + CLIP_DURATION / 2,
                "event_time": timestamp
            })

    # Sort predictions and missed events chronologically
    events.sort(key=lambda event: event["event_time"])

    return events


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


def draw_information(
    frame, event, index, total,
    current_time, speed, paused
):

    display = resize_for_display(frame).copy()

    width = display.shape[1]

    # Draw a dark background for event information
    overlay = display.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (width, 155),
        (0, 0, 0),
        -1
    )

    display = cv2.addWeighted(
        overlay, 0.75,
        display, 0.25,
        0
    )

    # Select status text and color
    if event["status"] == "TP":

        status = "TRUE POSITIVE"
        color = (0, 255, 0)

    elif event["status"] == "FP":

        status = "FALSE POSITIVE"
        color = (0, 0, 255)

    else:

        status = "FALSE NEGATIVE"
        color = (0, 200, 255)

    cv2.putText(
        display,
        f"{status} | Event {index + 1}/{total}",
        (20, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    # Show the predicted clip
    if event["start_time"] is not None:

        predicted_clip = (
            f"{event['start_time']:.2f}s - "
            f"{event['end_time']:.2f}s"
        )

    else:

        predicted_clip = "No matching prediction"

    # Show the actual rally end timestamp
    if event["actual_time"] is not None:

        actual_time = (
            f"{event['actual_time']:.2f}s "
            f"(Rally end #{event['actual_index']})"
        )

    else:

        actual_time = "No matching timestamp"

    # Show prediction probability
    if event["probability"] is not None:

        probability = f"{event['probability']:.2%}"

    else:

        probability = "N/A"

    if event["status"] == "FN":

        probability_text = (
            f"Max nearby probability: {probability}"
        )

    else:

        probability_text = f"Probability: {probability}"

    playback_status = "PAUSED" if paused else "PLAYING"

    lines = [
        f"Predicted clip: {predicted_clip}",

        f"Actual timestamp: {actual_time}",

        probability_text,

        f"Current time: {current_time:.2f}s | "
        f"Speed: {speed}x | {playback_status}"
    ]

    for i, line in enumerate(lines):

        cv2.putText(
            display,
            line,
            (20, 55 + i * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

    return display


def main():

    if not PREDICTIONS_PATH.is_file():

        raise FileNotFoundError(
            f"Predictions file not found: {PREDICTIONS_PATH}"
        )

    timestamps = sorted(
        evaluation.load_timestamps()
    )

    predictions = evaluation.load_predictions()

    if not predictions:
        raise RuntimeError("No predictions found")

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

    events = match_predictions(
        timestamps,
        predictions
    )

    tp = sum(e["status"] == "TP" for e in events)
    fp = sum(e["status"] == "FP" for e in events)
    fn = sum(e["status"] == "FN" for e in events)

    print(f"Match: {MATCH}")
    print(f"Model: {MODEL_NAME}")
    print(f"Experiment: {evaluation.EXPERIMENT_NAME}")

    print(f"True positives: {tp}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")

    # Filter events according to the selected settings
    events = [
        event for event in events
        if (
            (event["status"] == "TP" and SHOW_TP)
            or (event["status"] == "FP" and SHOW_FP)
            or (event["status"] == "FN" and SHOW_FN)
        )
    ]

    if not events:
        raise RuntimeError("No events to review")

    print(f"Events to review: {len(events)}")

    video = cv2.VideoCapture(str(VIDEO_PATH))

    if not video.isOpened():
        raise RuntimeError("Could not open video")

    fps = video.get(cv2.CAP_PROP_FPS)

    if fps <= 0:

        video.release()
        raise RuntimeError("Invalid FPS")

    total_frames = int(
        video.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        video.release()
        raise RuntimeError("Invalid frame count")

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    index = 0
    paused = False
    speed = 1.0
    auto_stop = True

    def seek_to_time(target_time):

        target_frame = round(target_time * fps)

        target_frame = max(
            0, min(target_frame, total_frames - 1)
        )

        video.set(
            cv2.CAP_PROP_POS_FRAMES,
            target_frame
        )

        return video.read()

    def seek_to_event():

        return seek_to_time(
            events[index]["seek_time"]
        )

    success, frame = seek_to_event()

    if success:

        preview = resize_for_display(frame)

        cv2.resizeWindow(
            WINDOW_NAME,
            preview.shape[1],
            preview.shape[0]
        )

    # Synchronize playback with elapsed real time
    anchor_time = time.perf_counter()

    anchor_frame = int(
        video.get(cv2.CAP_PROP_POS_FRAMES)
    ) - 1

    try:

        while success:

            event = events[index]

            current_frame = int(
                video.get(cv2.CAP_PROP_POS_FRAMES)
            ) - 1

            current_time = current_frame / fps

            display = draw_information(
                frame,
                event,
                index,
                len(events),
                current_time,
                speed,
                paused
            )

            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKeyEx(1)

            # Up arrow: next event
            if key == 2490368:

                if index < len(events) - 1:

                    index += 1
                    paused = False
                    auto_stop = True

                    success, frame = seek_to_event()

            # Down arrow: previous event
            elif key == 2621440:

                if index > 0:

                    index -= 1
                    paused = False
                    auto_stop = True

                    success, frame = seek_to_event()

            # Right arrow: forward 5 seconds
            elif key == 2555904:

                auto_stop = False

                success, frame = seek_to_time(
                    current_time + SEEK_SECONDS
                )

            # Left arrow: rewind 5 seconds
            elif key == 2424832:

                auto_stop = False

                success, frame = seek_to_time(
                    current_time - SEEK_SECONDS
                )

            # Increase playback speed
            elif key in (ord("+"), ord("=")):

                speed = min(3.0, speed + 0.25)

            # Decrease playback speed
            elif key == ord("-"):

                speed = max(0.25, speed - 0.25)

            # Space: pause or resume
            elif key == ord(" "):

                paused = not paused

            # R: replay the current event
            elif key == ord("r"):

                paused = False
                auto_stop = True

                success, frame = seek_to_event()

            # Q: close the program
            elif key == ord("q"):

                break

            if cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

            # Reset playback timing after keyboard input
            if key != -1:

                anchor_time = time.perf_counter()

                anchor_frame = int(
                    video.get(cv2.CAP_PROP_POS_FRAMES)
                ) - 1

                continue

            if paused:

                time.sleep(0.01)
                continue

            # Calculate which frame should currently be displayed
            elapsed = time.perf_counter() - anchor_time

            target_frame = anchor_frame + int(
                elapsed * fps * speed
            )

            target_frame = min(
                target_frame, total_frames - 1
            )

            # Automatically stop at the end of the selected event
            stop_frame = total_frames - 1

            if auto_stop:

                stop_frame = min(
                    round(event["stop_time"] * fps) - 1,
                    total_frames - 1
                )

                target_frame = min(
                    target_frame, stop_frame
                )

                if current_frame >= stop_frame:

                    paused = True
                    auto_stop = False

                    continue

            if current_frame >= total_frames - 1:

                paused = True
                continue

            if target_frame <= current_frame:

                time.sleep(0.001)
                continue

            # Skip displaying intermediate frames if necessary
            frames_to_skip = target_frame - current_frame - 1

            for _ in range(frames_to_skip):

                if not video.grab():
                    break

            next_success, next_frame = video.read()

            if next_success:

                frame = next_frame

            else:

                paused = True

            # Pause when the selected event ends
            if target_frame >= stop_frame:

                paused = True
                auto_stop = False

    finally:

        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()