import cv2


class Visualizer:

    @staticmethod
    def draw_tracking(frame, tracked_objects):

        for obj in tracked_objects:

            x1, y1, x2, y2 = obj["bbox"]
            track_id = obj["id"]

            # Draw bounding box
            cv2.rectangle(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                2
            )

            # Label
            cv2.putText(
                frame,
                f"Player {track_id}",
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return frame


