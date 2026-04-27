import cv2
import mediapipe as mp
import csv

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

cap = cv2.VideoCapture(0)

file = open("posture_data.csv", "a", newline="")
writer = csv.writer(file)

label = input("Enter posture label (Perfect/Moderate/Bad): ")

print("Press 's' to save data, 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(image)

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark

        cx = (lm[11].x + lm[12].x) / 2
        cy = (lm[11].y + lm[12].y) / 2

        def norm(p):
            return [p.x - cx, p.y - cy]

        nose = norm(lm[0])
        l_sh = norm(lm[11])
        r_sh = norm(lm[12])
        l_hip = norm(lm[23])
        r_hip = norm(lm[24])

        shoulder_slope = l_sh[1] - r_sh[1]
        head_tilt = nose[0]
        body_tilt = nose[1]

        data = [
            nose[0], nose[1],
            l_sh[0], l_sh[1],
            r_sh[0], r_sh[1],
            l_hip[0], l_hip[1],
            r_hip[0], r_hip[1],
            shoulder_slope,
            head_tilt,
            body_tilt,
            label
        ]

        cv2.putText(frame, label, (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and result.pose_landmarks:
        writer.writerow(data)
        print("Saved")

    elif key == ord('q'):
        print("Exiting...")
        break

    cv2.imshow("Collect Data", frame)

cap.release()
file.close()
cv2.destroyAllWindows()