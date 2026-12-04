import cv2, time, csv, os, urllib.request
import numpy as np
from datetime import datetime
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_FILE = "pose_landmarker_lite.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
SHOULDER, ELBOW, WRIST = 12, 14, 16   # right arm. Left arm: 11, 13, 15
DOWN_ANGLE = 160
UP_ANGLE = 50


def calculate_angle(a, b, c):
    """Angle at point b formed by points a-b-c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = abs(np.degrees(radians))
    return 360 - angle if angle > 180 else angle


def main():
    if not os.path.exists(MODEL_FILE):
        print("Downloading pose model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=os.path.abspath(MODEL_FILE)),
        running_mode=vision.RunningMode.IMAGE,
    )
    detector = vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter("demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (fw, fh))

    counter, stage, feedback = 0, None, "Show your arm"
    start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

            h, w = frame.shape[:2]
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                s = (int(lm[SHOULDER].x * w), int(lm[SHOULDER].y * h))
                e = (int(lm[ELBOW].x * w), int(lm[ELBOW].y * h))
                wr = (int(lm[WRIST].x * w), int(lm[WRIST].y * h))
                angle = calculate_angle(s, e, wr)

                if angle > DOWN_ANGLE:
                    stage, feedback = "down", "Ready - curl up"
                elif angle < UP_ANGLE:
                    if stage == "down":
                        stage = "up"
                        counter += 1
                    feedback = "Good! Lower slowly"
                else:
                    feedback = "Keep curling" if stage == "down" else "Lower fully"

                cv2.line(frame, s, e, (255, 255, 255), 3)
                cv2.line(frame, e, wr, (255, 255, 255), 3)
                for pt in (s, e, wr):
                    cv2.circle(frame, pt, 8, (0, 255, 0), -1)
                cv2.putText(frame, str(int(angle)), (e[0] + 10, e[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            else:
                feedback = "Step back, show your arm"

            mins, secs = divmod(int(time.time() - start), 60)
            cv2.rectangle(frame, (0, 0), (360, 130), (50, 50, 50), -1)
            cv2.putText(frame, f"REPS: {counter}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"TIME: {mins:02d}:{secs:02d}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, feedback, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

            out.write(frame)
            cv2.imshow("AI Fitness Coach", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    duration = int(time.time() - start)
    new_file = not os.path.exists("workout_log.csv")
    with open("workout_log.csv", "a", newline="") as f:
        wtr = csv.writer(f)
        if new_file:
            wtr.writerow(["date_time", "exercise", "reps", "duration_sec"])
        wtr.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Bicep Curl", counter, duration])
    print(f"Saved: {counter} reps in {duration} seconds")


if __name__ == "__main__":
    main()
