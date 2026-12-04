# AI Virtual Personal Fitness Coach

Real-time bicep curl rep counter using computer vision.

## Features
- Detects body landmarks with MediaPipe Pose
- Calculates the elbow angle with OpenCV and NumPy
- Counts reps using angle thresholds (down above 160, up below 50)
- Live feedback text, workout timer, and on-screen rep tracker
- Saves each session to workout_log.csv and records demo.mp4

## Tools Used
Python, OpenCV, MediaPipe, NumPy, Jupyter Notebook

## How to Run
    pip install -r requirements.txt
    python fitness_coach.py

Stand 1.5-2 m from the webcam with your upper body visible. Press `q` to quit.
The pose model downloads automatically on first run.

## How It Works
1. OpenCV reads webcam frames.
2. MediaPipe finds shoulder, elbow and wrist points.
3. The angle at the elbow is calculated from the three points.
4. A rep counts when the arm goes from straight (>160) to bent (<50).

## Demo
See demo.mp4
