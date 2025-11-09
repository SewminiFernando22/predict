from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import numpy as np

# --- Initialize Flask App ---
app = Flask(__name__)

# --- MediaPipe and OpenCV Setup (Simplified) ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# --- Frame Generation Function ---
# This generator function continuously yields video frames
def generate_frames():
    cap = cv2.VideoCapture(0)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Flip and process the frame
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            
            # --- Visual Processing ---
            current_gesture = "No Hand Detected"
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    # Simple Gesture Logic (simplified for display)
                    current_gesture = "Hand Detected" # Replace with your detailed logic
            
            cv2.putText(frame, f"Gesture: {current_gesture}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Encode frame to JPEG format for streaming
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            # Yield the frame as part of the multipart response
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    cap.release()

# --- Flask Routes ---

@app.route('/')
def index():
    # Render the HTML template that contains the video stream
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    # Route that returns the streaming video response
    return Response(generate_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Running the Flask server
    app.run(host='0.0.0.0', port=5000, debug=True)