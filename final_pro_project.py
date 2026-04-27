import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import time
import pandas as pd
import matplotlib.pyplot as plt
from collections import deque

engine = pyttsx3.init()

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

score_history = deque(maxlen=10)
data = []

calibrated = False
baseline_angle = 0

last_alert = 0

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])

    angle = np.abs(radians*180.0/np.pi)

    if angle > 180:
        angle = 360-angle

    return angle

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    pose_results = pose.process(image)
    face_results = face_mesh.process(image)

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    score = 0
    status = "Unknown"
    attention = "Unknown"

    try:
        landmarks = pose_results.pose_landmarks.landmark

        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]

        hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
               landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]

        nose = [landmarks[mp_pose.PoseLandmark.NOSE.value].x,
                landmarks[mp_pose.PoseLandmark.NOSE.value].y]

        neck_angle = calculate_angle(nose, left_shoulder, hip)

        # Calibration
        if not calibrated:
            baseline_angle = neck_angle
            calibrated = True

        deviation = abs(neck_angle - baseline_angle)

        # Scoring
        if deviation < 10:
            score += 40
        elif deviation < 20:
            score += 20

        shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])
        if shoulder_diff < 0.05:
            score += 30

        # Face & eye
        if face_results.multi_face_landmarks:
            score += 30
            attention = "Focused"
        else:
            attention = "Not Attentive"

        # Head direction
        nose_x = nose[0]
        if nose_x < 0.4:
            direction = "Left"
        elif nose_x > 0.6:
            direction = "Right"
        else:
            direction = "Forward"

        # Smooth score
        score_history.append(score)
        avg_score = sum(score_history) / len(score_history)

        # Final status
        if avg_score >= 80:
            status = "Perfect"
            color = (0,255,0)
        elif avg_score >= 50:
            status = "Moderate"
            color = (0,255,255)
        else:
            status = "Bad"
            color = (0,0,255)

        # Voice alert
        if status == "Bad":
            if time.time() - last_alert > 5:
                engine.say("Please correct posture")
                engine.runAndWait()
                last_alert = time.time()

        data.append([
    time.time(),
    avg_score,
    neck_angle,
    shoulder_diff,
    nose[0],
    status,
    attention
])

        # Display
        cv2.putText(image, f"Posture: {status}", (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.putText(image, f"Score: {int(avg_score)}", (30,100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

        cv2.putText(image, f"Attention: {attention}", (30,150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

        cv2.putText(image, f"Direction: {direction}", (30,200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (200,200,0), 2)

    except:
        cv2.putText(image, "No Person Detected", (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    if pose_results.pose_landmarks:
        mp_draw.draw_landmarks(image, pose_results.pose_landmarks,
                               mp_pose.POSE_CONNECTIONS)

    cv2.imshow("Final Professional System", image)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# Save CSV
df = pd.DataFrame(data, columns=[
    "Time","Score","NeckAngle","ShoulderDiff","HeadX","Posture","Attention"
])
df.to_csv("report.csv", index=False)

# Graph
plt.plot(df["Score"])
plt.title("Posture Score Over Time")
plt.xlabel("Frames")
plt.ylabel("Score")
plt.show()

cap.release()
cv2.destroyAllWindows()