from collections import deque
import cv2


class BallTracker:

    def __init__(self):
        self.positions = deque(maxlen=25)

    def update(self, detections):

        ball_position = None

        for x1, y1, x2, y2, conf, cls in detections:

            # SPORTS BALL CLASS
            if int(cls) == 32:

                w = x2 - x1
                h = y2 - y1

                # FILTER BIG FALSE POSITIVES
                if w > 60 or h > 60:
                    continue

                if conf < 0.25:
                    continue

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                ball_position = (cx, cy)
                self.positions.append(ball_position)
                break

        return ball_position

    def draw_trajectory(self, frame):

        for i in range(1, len(self.positions)):

            if self.positions[i - 1] and self.positions[i]:

                cv2.line(
                    frame,
                    self.positions[i - 1],
                    self.positions[i],
                    (0, 0, 255),
                    2
                )

        return frame
    def get_velocity(self):

        if len(self.positions) < 2:
            return 0

        x1, y1 = self.positions[-2]
        x2, y2 = self.positions[-1]

        return ((x2 - x1)**2 + (y2 - y1)**2) ** 0.5