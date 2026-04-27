import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import time
import pandas as pd

# Voice
engine = pyttsx3.init()

# MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

last_alert_time = 0

# Data logging
data = []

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

        # Eye landmarks (face mesh)
        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0].landmark

            left_eye_top = face_landmarks[159].y
            left_eye_bottom = face_landmarks[145].y

            eye_open = abs(left_eye_top - left_eye_bottom)

            if eye_open < 0.01:
                attention = "Eyes Closed"
            else:
                attention = "Focused"
                score += 30
        else:
            attention = "Not Attentive"

        # Posture angles
        neck_angle = calculate_angle(nose, left_shoulder, hip)
        shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])

        if neck_angle > 160:
            score += 40
        elif neck_angle > 140:
            score += 20

        if shoulder_diff < 0.05:
            score += 30

        # Final status
        if score >= 80:
            status = "Perfect"
            color = (0,255,0)
        elif score >= 50:
            status = "Moderate"
            color = (0,255,255)
        else:
            status = "Bad"
            color = (0,0,255)

        # Voice alert
        if status == "Bad":
            if time.time() - last_alert_time > 5:
                engine.say("Please sit properly")
                engine.runAndWait()
                last_alert_time = time.time()

        # Log data
        data.append([time.time(), score, status, attention])

        # Display
        cv2.putText(image, f"Posture: {status}", (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.putText(image, f"Score: {score}", (30,100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

        cv2.putText(image, f"Attention: {attention}", (30,150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    except:
        cv2.putText(image, "No Person", (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    if pose_results.pose_landmarks:
        mp_draw.draw_landmarks(image, pose_results.pose_landmarks,
                               mp_pose.POSE_CONNECTIONS)

    cv2.imshow("Final AI System", image)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# Save report
df = pd.DataFrame(data, columns=["Time","Score","Posture","Attention"])
df.to_csv("report.csv", index=False)

cap.release()
cv2.destroyAllWindows()