import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# --- Configuration and Setup ---

# Get screen dimensions ONCE at startup for mapping
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Smoother filtering parameters for cursor movement
# Lower SMOOTHING_FACTOR means slower, smoother movement
SMOOTHING_FACTOR = 0.25 
# Start the mouse at the center of the screen
current_mouse_x, current_mouse_y = SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 

# Variables for the control state
CONTROL_MODE = False # Toggled by a specific gesture (e.g., 'Victory')
CLICK_THRESHOLD = 0.05 # Distance threshold for pinch-to-click (normalized)
LAST_CLICK_TIME = 0.0
CLICK_DELAY = 0.4 # Minimum delay between clicks (in seconds)

# --- MediaPipe Setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- Core Utility Functions ---

def get_gesture_and_distance(landmarks):
    """
    Analyzes landmarks to determine simple gestures (Index Up, Pinch, etc.)
    """
    if not landmarks:
        return "No Hand", 0.0

    # Landmark indices for Index Finger and Thumb tips
    INDEX_TIP = mp_hands.HandLandmark.INDEX_FINGER_TIP.value # 8
    THUMB_TIP = mp_hands.HandLandmark.THUMB_TIP.value # 4
    
    # Get the normalized coordinates (0 to 1.0)
    index_x = landmarks[INDEX_TIP].x
    index_y = landmarks[INDEX_TIP].y
    thumb_x = landmarks[THUMB_TIP].x
    thumb_y = landmarks[THUMB_TIP].y
    
    # Calculate Euclidean distance between index and thumb tips
    distance = np.sqrt((index_x - thumb_x)**2 + (index_y - thumb_y)**2)
    
    # Simple Gesture Logic
    if distance < CLICK_THRESHOLD:
        gesture = "Pinch (Click)"
    else:
        # Check if only the index finger is up (for mouse movement)
        # Simplified check: is index_tip Y lower than other tips (y-axis is inverted)
        middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP.value].y
        ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP.value].y
        
        if index_y < middle_tip and index_y < ring_tip:
             gesture = "Pointing_Up (Move)"
        else:
             gesture = "Other Hand Pose"
    
    return gesture, distance

def control_mouse(landmarks, gesture):
    """
    Simulates mouse movement and clicks using pyautogui.
    """
    global CONTROL_MODE, current_mouse_x, current_mouse_y, LAST_CLICK_TIME

    if not CONTROL_MODE:
        return

    current_time = time.time()
    
    if gesture == "Pointing_Up (Move)":
        # 1. Get the Index Finger Tip (Landmark 8)
        index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP.value]
        
        # 2. Map Normalized Coordinates to Absolute Screen Pixels
        # X-coordinate is inverted (1 - x) for natural mirror control
        target_x = int((1 - index_tip.x) * SCREEN_WIDTH)
        target_y = int(index_tip.y * SCREEN_HEIGHT)

        # 3. Smooth the Movement (Linear Interpolation)
        current_mouse_x = int(current_mouse_x * SMOOTHING_FACTOR + target_x * (1 - SMOOTHING_FACTOR))
        current_mouse_y = int(current_mouse_y * SMOOTHING_FACTOR + target_y * (1 - SMOOTHING_FACTOR))
        
        # 4. Execute Movement
        pyautogui.moveTo(current_mouse_x, current_mouse_y, duration=0) 
        
    elif gesture == "Pinch (Click)" and (current_time - LAST_CLICK_TIME) > CLICK_DELAY:
        # Execute Left Click
        pyautogui.click()
        LAST_CLICK_TIME = current_time
        print("ACTION: Left Click Executed")

# --- Main Webcam Loop ---

def run_virtual_mouse():
    global CONTROL_MODE
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Virtual Mouse Control Initialized.")
    print("Toggle Control Mode by pressing 'C' on the keyboard.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
        
        # Flip the frame for a mirror view
        frame = cv2.flip(frame, 1)

        # Process the frame
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        current_gesture = "No Hand"
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                
                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )

                # Get gesture and distance
                landmarks = hand_landmarks.landmark
                current_gesture, distance = get_gesture_and_distance(landmarks)
                
                # Execute mouse control
                control_mouse(landmarks, current_gesture)
        
        # Display Status and Gesture
        mode_text = "ON" if CONTROL_MODE else "OFF (Press C)"
        status_color = (0, 255, 0) if CONTROL_MODE else (0, 0, 255)
        
        cv2.putText(frame, f"CONTROL: {mode_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"GESTURE: {current_gesture}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)
        
        cv2.imshow('Touchless Virtual Mouse (Local Control)', frame)

        # --- Keyboard Commands ---
        key = cv2.waitKey(5) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('c'):
            CONTROL_MODE = not CONTROL_MODE
            print(f"Control Mode Toggled: {'ON' if CONTROL_MODE else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_virtual_mouse()