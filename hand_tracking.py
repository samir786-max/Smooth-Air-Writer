import cv2
import mediapipe as mp

class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, # Optimized for video
            max_num_hands=1,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8
        )
        self.mp_draw = mp.solutions.drawing_utils
        # Smoothing factor (0.1 = very smooth/laggy, 0.9 = raw/jittery)
        self.alpha = 0.65 
        self.smooth_x, self.smooth_y = 0, 0

    def find_hands(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.hands.process(rgb)

    def draw_landmarks(self, frame, hand_landmarks):
        self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

    def get_smooth_coords(self, x, y):
        # Linear Interpolation (Lerp) for smoothness
        if self.smooth_x == 0 and self.smooth_y == 0:
            self.smooth_x, self.smooth_y = x, y
        else:
            self.smooth_x = int(self.alpha * x + (1 - self.alpha) * self.smooth_x)
            self.smooth_y = int(self.alpha * y + (1 - self.alpha) * self.smooth_y)
        return self.smooth_x, self.smooth_y

    def get_finger_status(self, hand_landmarks):
        # Index(8) vs Knuckle(6), Middle(12) vs Knuckle(10)
        tips = [8, 12]
        knuckles = [6, 10]
        fingers = []
        for t, k in zip(tips, knuckles):
            if hand_landmarks.landmark[t].y < hand_landmarks.landmark[k].y:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers