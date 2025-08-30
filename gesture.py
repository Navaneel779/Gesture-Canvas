import cv2
import mediapipe as mp
import numpy as np
import datetime
import os

# Create shots folder if it doesn't exist
os.makedirs("shots", exist_ok=True)

# Mediapipe hands initialization
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Initialize camera
cap = cv2.VideoCapture(0)

# Canvas for drawing
canvas = None

# Variables
drawing = False
last_point = None
pen_color = (255, 0, 0)  # Default blue
pen_thickness = 5
show_landmarks = True
detect_color = False
show_mask = False

# HSV trackbars for object detection
cv2.namedWindow("HSV Trackbars")
cv2.resizeWindow("HSV Trackbars", 400, 250)

def nothing(x):
    pass

cv2.createTrackbar("LH", "HSV Trackbars", 0, 179, nothing)
cv2.createTrackbar("LS", "HSV Trackbars", 0, 255, nothing)
cv2.createTrackbar("LV", "HSV Trackbars", 0, 255, nothing)
cv2.createTrackbar("UH", "HSV Trackbars", 179, 179, nothing)
cv2.createTrackbar("US", "HSV Trackbars", 255, 255, nothing)
cv2.createTrackbar("UV", "HSV Trackbars", 255, 255, nothing)

def count_fingers(hand_landmarks):
    """Count raised fingers"""
    count = 0
    landmarks = hand_landmarks.landmark

    # Thumb (special case)
    if landmarks[4].x < landmarks[3].x:
        count += 1

    # Index to pinky
    for tip in [8, 12, 16, 20]:
        if landmarks[tip].y < landmarks[tip - 2].y:
            count += 1

    return count

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    # Convert to RGB for Mediapipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            if show_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            fingers = count_fingers(hand_landmarks)

            # Gestures
            if fingers == 0:  # Fist
                canvas = np.zeros_like(frame)
            elif fingers == 2:  # Two fingers
                detect_color = True
            elif fingers == 5:  # Open palm
                detect_color = False

            # Pinch detection
            index_finger_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]

            h, w, _ = frame.shape
            ix, iy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

            distance = np.hypot(ix - tx, iy - ty)

            if distance < 40:
                drawing = True
                if last_point is None:
                    last_point = (ix, iy)
                cv2.line(canvas, last_point, (ix, iy), pen_color, pen_thickness)
                last_point = (ix, iy)
            else:
                drawing = False
                last_point = None

            # Object detection if 1 finger up
            if fingers == 1 and detect_color:
                lh = cv2.getTrackbarPos("LH", "HSV Trackbars")
                ls = cv2.getTrackbarPos("LS", "HSV Trackbars")
                lv = cv2.getTrackbarPos("LV", "HSV Trackbars")
                uh = cv2.getTrackbarPos("UH", "HSV Trackbars")
                us = cv2.getTrackbarPos("US", "HSV Trackbars")
                uv = cv2.getTrackbarPos("UV", "HSV Trackbars")

                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                lower = np.array([lh, ls, lv])
                upper = np.array([uh, us, uv])
                mask = cv2.inRange(hsv, lower, upper)

                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) > 1000:
                        x, y, w, h = cv2.boundingRect(largest)
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                        cv2.putText(frame, "Object Detected", (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        if fingers == 1:
                            center_x, center_y = x + w // 2, y + h // 2
                            cv2.circle(frame, (center_x, center_y), 10, (0, 0, 255), -1)

                if show_mask:
                    cv2.imshow("Mask", mask)

    # Overlay drawing
    frame = cv2.add(frame, canvas)

    # Info
    cv2.putText(frame, "Press 'c' Clear | 's' Save | '1/2/3' Color | '['/']' Thickness | 'd' Toggle Draw | 'h' Toggle Landmarks | 'm' Toggle Mask | 'q' Quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Air Canvas + Object Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        canvas = np.zeros_like(frame)
    elif key == ord("s"):
        filename = f"shots/drawing_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(filename, canvas)
        print(f"Saved: {filename}")
    elif key == ord("1"):
        pen_color = (255, 0, 0)
    elif key == ord("2"):
        pen_color = (0, 255, 0)
    elif key == ord("3"):
        pen_color = (0, 0, 255)
    elif key == ord("["):
        pen_thickness = max(1, pen_thickness - 1)
    elif key == ord("]"):
        pen_thickness += 1
    elif key == ord("d"):
        drawing = not drawing
    elif key == ord("h"):
        show_landmarks = not show_landmarks
    elif key == ord("m"):
        show_mask = not show_mask

cap.release()
cv2.destroyAllWindows()
