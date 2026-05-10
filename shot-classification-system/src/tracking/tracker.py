from deep_sort_realtime.deepsort_tracker import DeepSort


class PlayerTracker:

    def __init__(self):

        self.tracker = DeepSort(
            max_age=25,
            n_init=3,
            max_cosine_distance=0.3
        )

    def update(self, detections, frame):

        deep_sort_detections = []

        for x1, y1, x2, y2, conf, cls in detections:

            # ONLY PERSON
            if int(cls) != 0:
                continue

            w = x2 - x1
            h = y2 - y1

            if w < 40 or h < 80:
                continue

            deep_sort_detections.append((
                [x1, y1, w, h],
                conf,
                "person"
            ))

        tracks = self.tracker.update_tracks(
            deep_sort_detections,
            frame=frame
        )

        results = []

        for t in tracks:

            if not t.is_confirmed():
                continue

            if t.time_since_update > 1:
                continue

            x1, y1, x2, y2 = t.to_ltrb()

            results.append({
                "id": t.track_id,
                "bbox": [x1, y1, x2, y2]
            })

        return results