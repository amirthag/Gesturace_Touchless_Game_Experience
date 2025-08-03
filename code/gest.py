import cv2
import mediapipe as mp
import socket
import time

# Initialize MediaPipe Hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

# Function to check for forward gesture (open palm)
def detect_forward_gesture(hand_landmarks, image_height):
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

    thumb_y = thumb_tip.y * image_height
    index_y = index_finger_tip.y * image_height
    middle_y = middle_finger_tip.y * image_height
    ring_y = ring_finger_tip.y * image_height
    pinky_y = pinky_tip.y * image_height

    return thumb_y > index_y and thumb_y > middle_y and thumb_y > ring_y and thumb_y > pinky_y

# Function to check for backward gesture (fist or closed palm)
def detect_backward_gesture(hand_landmarks, image_height):
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

    thumb_y = thumb_tip.y * image_height
    index_y = index_finger_tip.y * image_height

    return thumb_y < index_y

# Function to check for left gesture (pointing left)
def detect_left_gesture(hand_landmarks, image_height):
    index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

    index_y = index_finger_tip.y * image_height
    middle_y = middle_finger_tip.y * image_height
    ring_y = ring_finger_tip.y * image_height
    pinky_y = pinky_tip.y * image_height

    return index_y < middle_y and index_y < ring_y and index_y < pinky_y

# Function to check for right gesture (pointing right)
def detect_right_gesture(hand_landmarks, image_height):
    index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

    index_y = index_finger_tip.y * image_height
    middle_y = middle_finger_tip.y * image_height
    ring_y = ring_finger_tip.y * image_height
    pinky_y = pinky_tip.y * image_height

    return index_y < ring_y and index_y < pinky_y and middle_y < ring_y and middle_y < pinky_y

# Function to send the gesture to Unity via socket
def send_gesture(gesture, sock):
    try:
        message = gesture.encode('utf-8')
        sock.sendall(message)
        print(f"Sent gesture: {gesture}")
    except socket.error as e:
        print(f"Error sending gesture: {e}")
        return False  # Return False if there is a socket error
    return True

# Create the TCP socket connection to Unity
def create_socket_connection():
    while True:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect(('127.0.0.1', 65432))  # IP and port should match the Unity TCP server
            print("Connected to Unity")
            return sock
        except Exception as e:
            print(f"Error connecting to Unity: {e}. Retrying in 5 seconds...")
            time.sleep(5)

# For webcam input and gesture detection
def main():
    sock = create_socket_connection()  # Create the socket connection to Unity

    cap = cv2.VideoCapture(0)  # Open the webcam
    with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        max_num_hands=1,
        min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            # Process the image and detect hand landmarks
            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    image_height = image.shape[0]

                    # Detect gestures and send to Unity
                    gesture = None
                    if detect_backward_gesture(hand_landmarks, image_height):
                        gesture = "Backward"
                    elif detect_forward_gesture(hand_landmarks, image_height):
                        gesture = "Forward"
                    elif detect_left_gesture(hand_landmarks, image_height):
                        gesture = "Left"
                    elif detect_right_gesture(hand_landmarks, image_height):
                        gesture = "Right"

                    if gesture:
                        # Attempt to send the gesture, and if the socket is disconnected, reconnect.
                        if not send_gesture(gesture, sock):
                            print("Reconnecting...")
                            sock = create_socket_connection()

                    # Draw hand landmarks
                    mp_drawing.draw_landmarks(
                        image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style())

            # Display the image
            cv2.imshow('Gesture Detection', cv2.flip(image, 1))
            if cv2.waitKey(5) & 0xFF == 27:  # Press 'Esc' to exit
                break

    cap.release()
    cv2.destroyAllWindows()
    sock.close()  # Close the socket connection

if __name__ == "__main__":
    main()
