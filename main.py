import cv2
import mediapipe as mp
import pyautogui
import math
import time


# Disable PyAutoGUI fail-safe
pyautogui.FAILSAFE = False


# =========================
# CAMERA SETTINGS
# =========================

CAM_WIDTH = 640
CAM_HEIGHT = 480

# Smooth movement value
SMOOTHENING = 7

# Previous mouse coordinates
prev_x = 0
prev_y = 0

# Click timer
click_time = 0


# =========================
# MEDIAPIPE HAND SETUP
# =========================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils


# =========================
# SCREEN SIZE
# =========================

screen_width, screen_height = pyautogui.size()


# =========================
# WEBCAM SETUP
# =========================

cap = cv2.VideoCapture(0)

cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)


# =========================
# MAIN LOOP
# =========================

while True:

    success, frame = cap.read()

    if not success:
        break

    # Flip webcam
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hand tracking
    results = hands.process(rgb_frame)

    # Draw active control rectangle
    cv2.rectangle(frame, (100, 100), (540, 380), (255, 0, 255), 2)

    # If hand detected
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # =========================
            # INDEX FINGER
            # =========================

            index_finger = hand_landmarks.landmark[8]

            x = int(index_finger.x * CAM_WIDTH)
            y = int(index_finger.y * CAM_HEIGHT)

            # Draw green circle
            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

            # =========================
            # THUMB
            # =========================

            thumb = hand_landmarks.landmark[4]

            thumb_x = int(thumb.x * CAM_WIDTH)
            thumb_y = int(thumb.y * CAM_HEIGHT)

            # Draw blue circle
            cv2.circle(frame, (thumb_x, thumb_y), 10, (255, 0, 0), -1)

            # =========================
            # CURSOR MOVEMENT
            # =========================

            # Convert webcam coordinates to screen coordinates
            screen_x = (x - 100) * screen_width / (540 - 100)
            screen_y = (y - 100) * screen_height / (380 - 100)

            # Smooth movement
            curr_x = prev_x + (screen_x - prev_x) / SMOOTHENING
            curr_y = prev_y + (screen_y - prev_y) / SMOOTHENING

            # Move real laptop mouse cursor
            pyautogui.moveTo(curr_x, curr_y, duration=0.01)

            # Update previous coordinates
            prev_x = curr_x
            prev_y = curr_y

            # =========================
            # LEFT CLICK GESTURE
            # =========================

            # Distance between thumb and index finger
            distance = math.hypot(x - thumb_x, y - thumb_y)

            # Show distance text
            cv2.putText(
                frame,
                f"Distance: {int(distance)}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Perform click
            if distance < 40:

                # Prevent too many clicks
                if time.time() - click_time > 1:

                    cv2.putText(
                        frame,
                        "LEFT CLICK",
                        (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3
                    )

                    pyautogui.click()

                    click_time = time.time()

    # Show webcam
    cv2.imshow("AI Virtual Mouse", frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# =========================
# CLEANUP
# =========================

cap.release()
cv2.destroyAllWindows()