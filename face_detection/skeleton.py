# youtube video link: https://www.youtube.com/watch?v=06TE_U21FK4
# use mediapipe to detect skeletons in videos for detecting faces
# this modles run after the people detection model has detected any people in the video

import cv2 
import mediapipe as mp  # different compomemts in media pipe are often referred to as solutions
mp_drawing = mp.solutions.drawing_utils # drawing options for skeleton
mp_pose = mp.solutions.pose # pose estimation module in media pipe

# Multi people detection
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
# import mediapipe as mp
import os
POSE_TASK_PATH = os.path.join(os.path.dirname(__file__), "skeleton", "models", "pose_landmarker_full.task")
pose_landmarker = None  # Global model instance

def detect_skeleton_poses(frame, min_detection_confidence=0.5, min_tracking_confidence=0.5):
    """
    Detects and processes the skeleton on the given frame using MediaPipe Pose.
    
    Parameters:
        frame: The input video frame.
        min_detection_confidence (float): Minimum confidence for detection.
        min_tracking_confidence (float): Minimum confidence for tracking.
        
    Returns:
        The results of the pose detection for further processing.
    """
    # Initialize MediaPipe Pose
    with mp_pose.Pose(
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence
    ) as pose:
        # Convert the frame to RGB for mediapipe
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False  # Make the image writeable for MediaPipe

        # Make detections
        results = pose.process(image)

        # Recolor image back to BGR for OpenCV
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    return results  # Return the results for further processing if needed

def draw_skeleton_landmarks(frame, results):
    """
    Draws the skeleton landmarks on the given frame.
    
    Parameters:
        frame: The input video frame.
        results: The results of the pose detection.
        
    Returns:
        The frame with the skeleton drawn on it.
    """
    if results.pose_landmarks:
        # Define custom specs
        face_drawing_spec = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)  # Green for face
        body_drawing_spec = mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=1)  # Red for body

        # Create a custom landmark drawing function
        def custom_landmark_drawing(landmark_list, landmark_drawing_specs=None):
            if landmark_drawing_specs is None:
                landmark_drawing_specs = {}
            
            for idx, landmark in enumerate(landmark_list.landmark):
                current_spec = face_drawing_spec if idx <= 10 else body_drawing_spec
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 
                          current_spec.circle_radius, 
                          current_spec.color, 
                          current_spec.thickness)

        # Draw connections first
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=None,  # We'll draw landmarks manually
            connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)
        )

        # Draw landmarks with custom colors
        custom_landmark_drawing(results.pose_landmarks)

    return frame

def blur_detection(frame, skeleton_results, padding=30):
    """
    Blur a detection region in the frame based on skeleton pose landmarks.
    
    Parameters:
        frame: The input frame
        skeleton_results: MediaPipe pose detection results
        padding: Padding around the detected skeleton (default: 30px)
    
    Returns:
        Frame with the region blurred
    """
    if not (skeleton_results and skeleton_results.pose_landmarks):
        return frame

    height, width = frame.shape[:2]
    landmarks = skeleton_results.pose_landmarks.landmark
    
    # Get ALL landmark coordinates for full body blurring
    x_coords = [int(point.x * width) for point in landmarks]
    y_coords = [int(point.y * height) for point in landmarks]
    
    # Create bounding box around entire skeleton
    x1, y1 = min(x_coords), min(y_coords)
    x2, y2 = max(x_coords), max(y_coords)
    
    # Add padding
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(width, x2 + padding)
    y2 = min(height, y2 + padding)    # Paint the region black
    frame[y1:y2, x1:x2] = 0  # 0 represents black in all channels
    
    # # Show the frame with the blacked out region
    # cv2.imshow('Skeleton Detection Progress', frame)
    # cv2.waitKey(1)  # Wait for 1ms to update the display
    
    return frame


def initialize_pose_landmarker(num_poses=5):
    global pose_landmarker

    if pose_landmarker is not None:
        return pose_landmarker

    # Load the .task model
    base_options = python.BaseOptions(model_asset_path=POSE_TASK_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    pose_landmarker = vision.PoseLandmarker.create_from_options(options)
    return pose_landmarker


# Multi people detection
def detect_multi_skeleton_poses(frame, num_poses=2):
    """
    Detects multiple people using MediaPipe PoseLandmarker (new API with .task model).

    Parameters:
        frame (np.ndarray): The input image in BGR format.
        num_poses (int): Maximum number of people to detect.

    Returns:
        List of pose landmarks (one list per detected person), or empty list.  """      
    # Convert BGR to RGB since MediaPipe expects RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Create MediaPipe Image from RGB frame
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Get the pose detector
    landmarker = initialize_pose_landmarker(num_poses=num_poses)

    # Run the detection
    result = landmarker.detect(mp_image)

    return result.pose_landmarks  # List of NormalizedLandmarkList objects

def draw_multi_skeleton_landmarks(frame, landmarks_list):
    """
    Draws skeletons for multiple people using landmarks from the new Tasks API.

    Parameters:
        frame (np.ndarray): Input image (BGR).
        landmarks_list (List[NormalizedLandmarkList]): Pose landmarks for all detected people.

    Returns:
        np.ndarray: Image with landmarks drawn.
    """
    face_drawing_spec = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
    body_drawing_spec = mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=1)
    connection_drawing_spec = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)

    height, width = frame.shape[:2]

    for landmarks in landmarks_list:
        # Convert landmarks to list if it's not already
        landmark_points = landmarks if isinstance(landmarks, list) else [landmarks]
        
        # Draw connections between landmarks
        for connection in mp_pose.POSE_CONNECTIONS:
            start_idx = connection[0]
            end_idx = connection[1]

            if start_idx < len(landmark_points) and end_idx < len(landmark_points):
                start_point = landmarks[start_idx]
                end_point = landmarks[end_idx]
                
                start_x = int(start_point.x * width)
                start_y = int(start_point.y * height)
                end_x = int(end_point.x * width)
                end_y = int(end_point.y * height)
                
                cv2.line(frame, (start_x, start_y), (end_x, end_y), 
                        connection_drawing_spec.color, connection_drawing_spec.thickness)

        # Draw landmarks
        for idx, landmark in enumerate(landmarks):
            spec = face_drawing_spec if idx <= 10 else body_drawing_spec
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(frame, (x, y), spec.circle_radius, spec.color, spec.thickness)

    return frame
