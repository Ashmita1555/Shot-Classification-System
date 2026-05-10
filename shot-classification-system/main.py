import cv2
from configs.config import *
from src.detection.detector import ObjectDetector, format_detections
from src.tracking.tracker import PlayerTracker
from src.ball_tracking.ball_tracker import BallTracker

from src.analysis.shot_classifier import ShotClassifier ,EventDetector,ShotLogger

from src.visualization.visualizer import Visualizer


def main():

    detector = ObjectDetector()
    tracker = PlayerTracker()
    ball_tracker = BallTracker()
    event_detector = EventDetector()
    classifier = ShotClassifier()
    logger = ShotLogger(CSV_OUTPUT_PATH)

    cap = cv2.VideoCapture(VIDEO_INPUT_PATH)

    if not cap.isOpened():
        print("❌ Video not opening")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (FRAME_WIDTH, FRAME_HEIGHT)
    )

    print("Writer opened:", out.isOpened())

    frame_count = 0

    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        timestamp = frame_count / fps

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # DETECTION
        results = detector.detect(frame)
        detections = format_detections(results)

        # TRACK PLAYERS
        players = tracker.update(detections, frame)

        # BALL TRACKING
        ball_pos = ball_tracker.update(detections)

        # EVENT DETECTION (🔥 KEY UPGRADE)
        is_hit = event_detector.detect_hit(ball_pos)

        if is_hit:

            shot = classifier.classify_shot(
                ball_pos,
                players,
                frame_count,
                timestamp
            )

            logger.log(
                frame_count,
                timestamp,
                shot["player_id"],
                shot["shot_type"]
            )

        # VISUALIZATION
        frame = Visualizer.draw_tracking(frame, players)
        frame = ball_tracker.draw_trajectory(frame)

        out.write(frame)

        cv2.imshow("Padel Analytics", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    logger.save()

    print("✅ DONE. CSV saved at:", CSV_OUTPUT_PATH)


if __name__ == "__main__":
    main()