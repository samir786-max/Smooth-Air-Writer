import cv2
import numpy as np
from hand_tracking import HandTracker
from ui_utils import draw_ui

cap = cv2.VideoCapture(0)
# Set high resolution for better precision
cap.set(3, 1280)
cap.set(4, 720)

tracker = HandTracker()
canvas = None # Initialized on first frame
prev_x, prev_y = 0, 0

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    
    if canvas is None:
        canvas = np.ones_like(frame) * 255

    results = tracker.find_hands(frame)
    mode = "IDLE"

    if results.multi_hand_landmarks:
        for lm in results.multi_hand_landmarks:
            tracker.draw_landmarks(frame, lm)
            
            h, w, _ = frame.shape
            raw_x = int(lm.landmark[8].x * w)
            raw_y = int(lm.landmark[8].y * h)
            
            # Apply Smoothing Logic
            ix, iy = tracker.get_smooth_coords(raw_x, raw_y)
            fingers = tracker.get_finger_status(lm)

            if fingers[0] == 1 and fingers[1] == 0:
                mode = "WRITE"
                if prev_x == 0: prev_x, prev_y = ix, iy
                # Use a thickness of 7 for professional "bold" look
                cv2.line(canvas, (prev_x, prev_y), (ix, iy), (0, 0, 0), 7)
                prev_x, prev_y = ix, iy
            elif fingers[0] == 1 and fingers[1] == 1:
                mode = "ERASE"
                cv2.circle(frame, (ix, iy), 30, (255, 0, 0), 2)
                cv2.circle(canvas, (ix, iy), 50, (255, 255, 255), -1)
                prev_x, prev_y = 0, 0
            else:
                prev_x, prev_y = 0, 0

    # Smooth merging using bitwise logic
    canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(canvas_gray, 200, 255, cv2.THRESH_BINARY_INV)
    frame[mask > 0] = [0, 0, 0] 

    draw_ui(frame, mode)
    cv2.imshow("MSc Smooth Air-Writer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()