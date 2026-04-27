import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import time

# Voice engine
engine = pyttsx3.init()

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

last_alert_time = 0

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
        shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])

        # Scoring logic
        if neck_angle > 160:
            score += 40
        elif neck_angle > 140:
            score += 20

        if shoulder_diff < 0.05:
            score += 30

        if face_results.multi_face_landmarks:
            score += 30
            attention = "Attentive"
        else:
            attention = "Not Attentive"

        # Final posture status
        if score >= 80:
            status = "Perfect Posture"
            color = (0,255,0)
        elif score >= 50:
            status = "Moderate Posture"
            color = (0,255,255)
        else:
            status = "Bad Posture"
            color = (0,0,255)

        # Voice alert (every 5 sec)
        if status == "Bad Posture":
            if time.time() - last_alert_time > 5:
                engine.say("Please correct your posture")
                engine.runAndWait()
                last_alert_time = time.time()

        # Display
        cv2.putText(image, status, (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.putText(image, f"Score: {score}/100", (50,100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

        cv2.putText(image, attention, (50,150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    except:
        cv2.putText(image, "No Person Detected", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    if pose_results.pose_landmarks:
        mp_draw.draw_landmarks(image, pose_results.pose_landmarks,
                               mp_pose.POSE_CONNECTIONS)

    cv2.imshow("Advanced Posture System", image)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()