import math
import csv


class ShotClassifier:

    def __init__(self):
        self.last_ball_pos = None
        self.shots = []

    def get_distance(self, p1, p2):

        return math.sqrt(
            (p1[0] - p2[0]) ** 2 +
            (p1[1] - p2[1]) ** 2
        )

    def find_nearest_player(self, ball_pos, players):

        if not ball_pos or not players:
            return None

        min_dist = float("inf")
        closest_player = None

        for p in players:

            x1, y1, x2, y2 = p["bbox"]

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            dist = self.get_distance(ball_pos, (cx, cy))

            if dist < min_dist:
                min_dist = dist
                closest_player = p["id"]

        return closest_player

    def classify_shot(self, ball_pos, players, frame_id, timestamp):

        if ball_pos is None:
            return None

        player_id = self.find_nearest_player(ball_pos, players)

        shot_type = "Unknown"

        # BASIC RULES

        if self.last_ball_pos is not None:

            dy = ball_pos[1] - self.last_ball_pos[1]
            dx = ball_pos[0] - self.last_ball_pos[0]

            # upward movement = hit event
            if dy < -10:

                if abs(dx) < 30:
                    shot_type = "Serve/Smash"
                elif dx > 0:
                    shot_type = "Forehand"
                else:
                    shot_type = "Backhand"

        self.last_ball_pos = ball_pos

        shot = {
            "frame": frame_id,
            "timestamp": timestamp,
            "player_id": player_id,
            "shot_type": shot_type
        }

        self.shots.append(shot)

        return shot

    def save_csv(self, path):

        keys = ["frame", "timestamp", "player_id", "shot_type"]

        with open(path, "w", newline="") as f:

            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.shots)
class EventDetector:

    def __init__(self):
        self.prev_ball = None
        self.velocity_threshold = 8

    def detect_hit(self, current_ball):
        """
        Detect sudden change in motion = shot event
        """

        if current_ball is None or self.prev_ball is None:
            self.prev_ball = current_ball
            return False

        dx = current_ball[0] - self.prev_ball[0]
        dy = current_ball[1] - self.prev_ball[1]

        speed = (dx**2 + dy**2) ** 0.5

        self.prev_ball = current_ball

        if speed > self.velocity_threshold:
            return True

        return False
import csv

class ShotLogger:

    def __init__(self, path):
        self.path = path
        self.data = []

    def log(self, frame, timestamp, player_id, shot_type):

        self.data.append([
            frame,
            round(timestamp, 2),
            player_id,
            shot_type
        ])

    def save(self):

        with open(self.path, "w", newline="") as f:
            writer = csv.writer(f)

            writer.writerow([
                "frame",
                "timestamp",
                "player_id",
                "shot_type"
            ])

            writer.writerows(self.data)