from ultralytics import YOLO
from configs.config import YOLO_MODEL, CONFIDENCE_THRESHOLD


class ObjectDetector:

    def __init__(self):
        self.model = YOLO(YOLO_MODEL)

    def detect(self, frame):

        results = self.model.predict(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=1280,
            verbose=False
        )

        return results


def format_detections(results):

    detections = []

    for r in results[0].boxes:

        x1, y1, x2, y2 = r.xyxy[0]
        conf = float(r.conf[0])
        cls = int(r.cls[0])

        # filter weak detections
        if conf < 0.2:
            continue

        detections.append([
            float(x1), float(y1),
            float(x2), float(y2),
            conf,
            cls
        ])

    return detections