import cv2
import os
import datetime
# import supervision as sv
# import numpy as np

from retinaface import RetinaFace
from tracker import Tracker
import skeleton

# Detection frequency parameters
RETINAFACE_DETECTION_FREQUENCY_SECS = 3  # detect faces using RetinaFace every X frames
SKELETON_DETECTION_FREQUENCY_FRAMES = 1     # detect faces using skeleton every Y frames

# RetinaFace parameters
ENABLE_RETINAFACE = True  # whether to use RetinaFace for face detection
RETINAFACE_CONFIDENCE_THRESHOLD = 0.5  # confidence threshold for face detection

# Skeleton parameters
ENABLE_SKELETON = True  # whether to use skeleton for face detection
SKELETON_MIN_DETECTION_CONFIDENCE = 0.8  # minimum confidence for detection
SKELETON_MIN_TRACKING_CONFIDENCE = 0.5   # minimum confidence for tracking
DRAW_ENTIRE_SKELETON = True  # whether to draw the entire skeleton or just face landmarks

# Tracker parameters
CREATE_NEW_TRACKER_THRESHOLD = 0.2  # If IoU with any existing tracker is above this, no new tracker is created

# Drawing parameters
RETINAFACE_COLOR = (0, 255, 0)    # Green for RetinaFace detections
SKELETON_COLOR = (0, 0, 255)      # Red for skeleton detections
TRACKER_COLOR = (255, 0, 0)       # Blue for tracker boxes

def detect_faces_retinaface(frame):
    """Detect faces using RetinaFace"""
    faces = RetinaFace.detect_faces(frame, threshold=RETINAFACE_CONFIDENCE_THRESHOLD)
    # If no faces are detected, return an empty list
    if faces is None:
        return []
    
    detections = []
    for face_key in faces.keys():
        face = faces[face_key]
        bbox = face['facial_area']  # [x1, y1, x2, y2]
        detections.append({
            'source': 'retinaface',
            'confidence': face.get('score', 0.0),
            'bbox': bbox,
            'landmarks': face.get('landmarks', {})
        })
    return detections

def detect_faces_skeleton(frame):
    """Detect faces using skeleton module"""
    detections = []
    max_iterations = 5  # Maximum number of detections to prevent infinite loop
    current_frame = frame.copy()
    
    for iteration in range(max_iterations):
        skeleton_results = skeleton.detect_skeleton_poses(
            current_frame,
            min_detection_confidence=SKELETON_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=SKELETON_MIN_TRACKING_CONFIDENCE
        )
        
        if not (skeleton_results and skeleton_results.pose_landmarks):
            break  # No more detections found
            
        landmarks = skeleton_results.pose_landmarks.landmark
        
        # Get face landmarks for tracking
        face_points = [
            landmarks[0],   # nose
            landmarks[7],   # left eye
            landmarks[8],   # right eye
            landmarks[3],   # left ear
            landmarks[6]    # right ear
        ]
        
        # Convert normalized coordinates to pixel coordinates for face bbox
        height, width = frame.shape[:2]
        face_x_coords = [int(point.x * width) for point in face_points]
        face_y_coords = [int(point.y * height) for point in face_points]
        
        # Create face detection bounding box
        face_x1, face_y1 = min(face_x_coords), min(face_y_coords)
        face_x2, face_y2 = max(face_x_coords), max(face_y_coords)
        
        # Add padding to face bbox
        padding = 30
        face_x1 = max(0, face_x1 - padding)
        face_y1 = max(0, face_y1 - padding)
        face_x2 = min(width, face_x2 + padding)
        face_y2 = min(height, face_y2 + padding)
        
        # Add detection to list (using face bbox for tracking)
        detections.append({
            'source': 'skeleton',
            'confidence': 1.0,
            'bbox': [face_x1, face_y1, face_x2, face_y2],  # Face bbox for tracking
            'landmarks': face_points,
            'results': skeleton_results
        })
        
        # Blur the entire skeleton region in the working copy for next iteration
        current_frame = skeleton.blur_detection(current_frame, skeleton_results)
    
    return detections

def update_trackers(frame, tracker_list):
    """Update all active trackers with new frame"""
    active_trackers = []
    for tracker in tracker_list:
        is_active, bbox = tracker.update_tracker(frame)
        if is_active and bbox is not None:
            active_trackers.append(tracker)
    return active_trackers

def process_detections(frame, detections, tracker_list, source):
    """Process new detections and update trackers"""
    for detection in detections:
        matched = False
        for tracker in tracker_list:
            iou = tracker.check_bbox_overlap(detection)
            if iou > CREATE_NEW_TRACKER_THRESHOLD:
                # Update existing tracker if:
                # 1. Current detection is from RetinaFace (higher priority)
                # 2. Current detection is from skeleton and tracker wasn't initialized by RetinaFace
                if source == 'retinaface' or (source == 'skeleton' and tracker.detection_source != 'retinaface'):
                    tracker.initialize_tracker(frame, detection)
                matched = True
                break
        
        if not matched:
            # Create new tracker with color based on detection source
            color = RETINAFACE_COLOR if source == 'retinaface' else SKELETON_COLOR
            new_tracker = Tracker(bbox_color=color)
            new_tracker.initialize_tracker(frame, detection)
            tracker_list.append(new_tracker)

def draw_results(frame, detections_retinaface, detections_skeleton, tracker_list):
    """Draw all detections and trackers on frame"""
    annotated_frame = frame.copy()
    
    # Draw RetinaFace detections
    for det in detections_retinaface:
        x1, y1, x2, y2 = map(int, det['bbox'])
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), RETINAFACE_COLOR, 2)
        cv2.putText(annotated_frame, f"RF: {det['confidence']:.2f}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RETINAFACE_COLOR, 2)
    
    # Draw Skeleton detections
    for det in detections_skeleton:
        # Draw the face bounding box
        x1, y1, x2, y2 = map(int, det['bbox'])
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), SKELETON_COLOR, 2)
        cv2.putText(annotated_frame, "Skeleton", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, SKELETON_COLOR, 2)
        
        # If DRAW_ENTIRE_SKELETON is True, draw the full skeleton
        if DRAW_ENTIRE_SKELETON and 'results' in det:
            skeleton.draw_skeleton_landmarks(annotated_frame, det['results'])
    
    # Draw tracker boxes
    for tracker in tracker_list:
        if tracker.bbox:
            x, y, w, h = map(int, tracker.bbox)
            color = TRACKER_COLOR  # Use a fixed color for trackers
            source_text = f"Track ({tracker.detection_source})"
            cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(annotated_frame, source_text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return annotated_frame

def initialize_video(video_file: str, i: int, input_dir: str, output_dir: str, log_file: str):
    """Initialize video capture, writer and logging
    
    Args:
        video_file (str): Name of the video file to process
        i (int): Video index for logging
        input_dir (str): Directory containing input videos
        output_dir (str): Directory for output videos
        log_file (str): Path to log file
        
    Returns:
        tuple: (VideoCapture, VideoWriter, frame_width, frame_height, fps, total_frames)
    """
    # Get full path for input video
    video_path = os.path.join(input_dir, video_file)
    video_name = os.path.splitext(video_file)[0]

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file {video_file}")
        return None

    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Log video parameters
    with open(log_file, 'a') as f:
        f.write(f"\n[{datetime.datetime.now().strftime('%H:%M')}] Processing video {i}: {video_file}\n")
        f.write(f'\t{i}. Video Parameters:\n\t\tFrame Width: {frame_width}\n\t\tFrame Height: {frame_height}\n\t\tFPS: {fps}\n\t\tNumber of Frames: {total_frames}\n')

    # Set up video writer
    output_path = os.path.join(output_dir, f'{video_name}_out.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    return cap, out, frame_width, frame_height, fps, total_frames

def set_retinaface_frequncy_secs(fps: int) -> int:
    """Set frequency of RetinaFace detection based on FPS"""
    if fps <= 0:
        raise ValueError("FPS must be greater than 0")
    
    # Calculate frequency in terms of frames
    retinaface_freq_secs = int(fps * RETINAFACE_DETECTION_FREQUENCY_SECS)
    return max(1, retinaface_freq_secs)  # Ensure at least every frame

def process_video(video_file: str, i: int, input_dir: str, output_dir: str, log_file: str) -> int:
    """Process a single video file
    Args:
        video_file (str): Name of the video file to process
        i (int): Video index for logging
        input_dir (str): Directory containing input videos
        output_dir (str): Directory for output videos
        log_file (str): Path to log file
        
        Returns: total_frames (int): Total number of frames processed in the video
    """
    # Initialize video capture and writer
    video_init = initialize_video(video_file, i, input_dir, output_dir, log_file)
    if video_init is None:
        return
        
    cap, out, frame_width, frame_height, fps, total_frames = video_init
    
    retinaface_freq_secs = set_retinaface_frequncy_secs(fps)

    # Initialize trackers list
    tracker_list = []
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections_retinaface = []
        detections_skeleton = []

        # Update frame counter
        frame_count += 1

        # Get RetinaFace detections every X frames
        if (ENABLE_RETINAFACE and frame_count % retinaface_freq_secs == 0):
            detections_retinaface = detect_faces_retinaface(frame)
            if detections_retinaface:
                process_detections(frame, detections_retinaface, tracker_list, 'retinaface')

        # Get Skeleton detections every Y frames
        if (ENABLE_SKELETON and frame_count % SKELETON_DETECTION_FREQUENCY_FRAMES == 0):
            detections_skeleton = detect_faces_skeleton(frame)
            if detections_skeleton:
                process_detections(frame, detections_skeleton, tracker_list, 'skeleton')

        # Update and clean up trackers
        tracker_list = update_trackers(frame, tracker_list)
          # Note: No need to manually filter trackers - they self-destruct when reaching NUM_OF_FRAMES_TO_TRACK

        # Draw results
        annotated_frame = draw_results(frame, detections_retinaface, detections_skeleton, tracker_list)

        # Write frame to output video
        out.write(annotated_frame)

        # Optional: Display progress
        if frame_count % 30 == 0:
            print(f"\nProcessing frame {frame_count}/{total_frames}\n")

    # Release resources
    cap.release()
    out.release()

    # Log completion
    with open(log_file, 'a') as f:
        f.write(f"[{datetime.datetime.now().strftime('%H:%M')}] Finished processing video {i}\n")

    return total_frames

def main():
    # Set up directories
    input_dir = os.path.join(os.path.dirname(__file__), 'input', 'videos')
    base_output_dir = os.path.join(os.path.dirname(__file__), 'output')
    
    # Create date-based output directory
    current_date = datetime.datetime.now().strftime("%d_%m_%Y")
    output_dir = os.path.join(base_output_dir, current_date)
    os.makedirs(output_dir, exist_ok=True)

    # Set up logging
    start_time = datetime.datetime.now()
    log_file = os.path.join(output_dir, f'log_{start_time.strftime("%d_%m_%H_%M_%S")}.txt')

    # Get all video files
    video_files = [f for f in os.listdir(input_dir) if f.endswith(('.mp4', '.avi', '.mov'))]

    retinaface_state_text = (f'RetinaFace detects every {RETINAFACE_DETECTION_FREQUENCY_SECS} seconds with min confidence: {RETINAFACE_CONFIDENCE_THRESHOLD}\n' 
                            ) if ENABLE_RETINAFACE else 'RetinaFace is disabled\n'
    skeleton_state_text = (f'Skeleton detects every {SKELETON_DETECTION_FREQUENCY_FRAMES} frames with min detection: {SKELETON_MIN_DETECTION_CONFIDENCE}, '
                           f'and min tracking confidence: {SKELETON_MIN_TRACKING_CONFIDENCE}\n') if ENABLE_SKELETON else 'Skeleton is disabled\n'
    # Initialize log file
    with open(log_file, 'w') as f:
        f.write(
            f'Detected {len(video_files)} video files in input directory\n'
            f'{retinaface_state_text}'
            f'{skeleton_state_text}'
        )

    total_frames_processed = 0
    # Process each video
    for i, video_file in enumerate(video_files, start=1):
        print(f"\nProcessing video {i}/{len(video_files)}: {video_file}\n")
        total_frames_processed += process_video(video_file, i, input_dir, output_dir, log_file)

    # Log completion
    processing_time = datetime.datetime.now() - start_time
    processing_time_secs = processing_time.total_seconds()
    with open(log_file, 'a') as f:
        f.write(
            f"\n[{datetime.datetime.now().strftime('%H:%M')}] Finished processing all videos!\n"
            f"Total frames processed: {total_frames_processed}\n"
            f"Total processing time: {processing_time}\n"
            f"Average of {total_frames_processed / processing_time_secs:.2f} per second\n"
            f"Output videos saved to: {output_dir}\n")

if __name__ == "__main__":
    main()
