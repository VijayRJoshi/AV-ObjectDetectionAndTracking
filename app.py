import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

# 1. Load YOLO model checkpoint
model = YOLO("yolo11n.pt")

# 2. Initialize ByteTrack & visual annotators
tracker = sv.ByteTrack()
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=5)
trace_annotator = sv.TraceAnnotator(trace_length=30)

# Road-relevant COCO classes (person, bike, car, motorcycle, bus, truck)
TARGET_CLASSES = [0, 1, 2, 3, 5, 7]


def process_frame(frame: np.ndarray, frame_idx: int) -> np.ndarray:
    results = model(frame, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = detections[np.isin(detections.class_id, TARGET_CLASSES)]
    detections = tracker.update_with_detections(detections)

    labels = [
        f"#{tracker_id} {model.names[class_id]}"
        for class_id, tracker_id in zip(
            detections.class_id, detections.tracker_id
        )
    ]

    annotated_frame = frame.copy()
    annotated_frame = trace_annotator.annotate(
        scene=annotated_frame, detections=detections
    )
    annotated_frame = box_annotator.annotate(
        scene=annotated_frame, detections=detections
    )
    annotated_frame = label_annotator.annotate(
        scene=annotated_frame, detections=detections, labels=labels
    )

    return annotated_frame


if __name__ == "__main__":
    print("Starting video processing stream...")
    sv.process_video(
        source_path="dashcam_input.mp4",
        target_path="output_tracked.mp4",
        callback=process_frame,
    )
    print("Processing complete! Output saved to output_tracked.mp4")
