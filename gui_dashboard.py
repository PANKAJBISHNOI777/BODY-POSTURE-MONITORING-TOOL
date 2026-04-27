import customtkinter as ctk
import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from PIL import Image, ImageTk
import pyttsx3
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import time

# ---------- VOICE ----------
engine = pyttsx3.init()
last_alert = 0

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ---------- UI ----------
ctk.set_appearance_mode("dark")
app = ctk.CTk()
app.title("PostureAI Final Smart System")
app.geometry("1100x700")

video_label = ctk.CTkLabel(app, text="")
video_label.pack()

info_label = ctk.CTkLabel(app, text="Status", font=("Arial", 18))
info_label.pack()

# ---------- GRAPH ----------
fig, ax = plt.subplots(figsize=(5,2))
canvas = FigureCanvasTkAgg(fig, master=app)
canvas.get_tk_widget().pack()

person_scores = {}

# ---------- MODELS ----------
yolo = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

running = False
frame_count = 0

# ---------- FUNCTIONS ----------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])
    return abs(radians * 180.0 / np.pi)

def update_frame():
    global frame_count, last_alert

    if running:
        ret, frame = cap.read()
        if not ret:
            return

        frame_count += 1

        # 🔥 FRAME SKIP (SMOOTH)
        if frame_count % 3 != 0:
            video_label.after(10, update_frame)
            return

        results = yolo(frame)[0]
        detections = []

        # 🔥 FILTER FAKE DETECTIONS
        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls == 0 and conf > 0.7:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1

                if w < 80 or h < 120:
                    continue

                detections.append(([x1,y1,w,h], conf, 'person'))

        tracks = tracker.update_tracks(detections, frame=frame)

        # 🔥 LIMIT TO TOP 2 PEOPLE
        tracks = sorted(
            tracks,
            key=lambda t: (t.to_ltrb()[2]-t.to_ltrb()[0])*(t.to_ltrb()[3]-t.to_ltrb()[1]),
            reverse=True
        )[:2]

        person_count = 0

        for track in tracks:
            if not track.is_confirmed():
                continue

            person_count += 1
            tid = track.track_id

            l,t,w,h = map(int, track.to_ltrb())
            person = frame[t:t+h, l:l+w]

            if person.size == 0:
                continue

            posture = "Detecting..."
            color = (200,200,200)

            # 🔥 RUN POSE LESS FREQUENTLY
            if frame_count % 2 == 0:
                image = cv2.cvtColor(person, cv2.COLOR_BGR2RGB)
                result = pose.process(image)
            else:
                result = None

            if result and result.pose_landmarks:
                lm = result.pose_landmarks.landmark

                nose = [lm[0].x, lm[0].y]
                shoulder = [lm[11].x, lm[11].y]
                hip = [lm[23].x, lm[23].y]

                angle = calculate_angle(nose, shoulder, hip)
                score = int(100 - abs(180 - angle))

                # 🔥 STORE PER PERSON
                if tid not in person_scores:
                    person_scores[tid] = []
                person_scores[tid].append(score)

                if score >= 75:
                    posture = "Perfect"
                    color = (0,255,0)
                elif score >= 50:
                    posture = "Moderate"
                    color = (0,255,255)
                else:
                    posture = "Bad"
                    color = (0,0,255)

                    # 🔥 NON-BLOCKING VOICE
                    if time.time() - last_alert > 5:
                        threading.Thread(target=speak, args=("Fix your posture",)).start()
                        last_alert = time.time()

                # 🧍 SKELETON
                mp_draw.draw_landmarks(
                    person,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                frame[t:t+h, l:l+w] = person

            # DRAW BOX
            cv2.rectangle(frame,(l,t),(l+w,t+h),color,2)
            cv2.putText(frame, f"ID {tid}: {posture}",
                        (l,t-10), cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

        # 🔥 GRAPH (SEPARATE LINES)
        ax.clear()
        colors = ['blue','green']

        for i, (pid, sc) in enumerate(person_scores.items()):
            ax.plot(sc[-20:], label=f"Person {pid}", color=colors[i % 2])

        ax.legend()
        canvas.draw()

        info_label.configure(text=f"People: {person_count}")

        # DISPLAY FRAME
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    video_label.after(10, update_frame)

# ---------- CONTROLS ----------
def start():
    global running
    running = True

def stop():
    global running
    running = False

ctk.CTkButton(app, text="Start", command=start).pack(pady=5)
ctk.CTkButton(app, text="Stop", command=stop).pack(pady=5)

update_frame()
app.mainloop()