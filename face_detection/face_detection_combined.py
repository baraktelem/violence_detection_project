import cv2
import os
import datetime
# import supervision as sv
# import numpy as np

from retinaface import RetinaFace
from tracker import Tracker
import skeleton
from frame_buffer import FrameBuffer

# Detection frequency parameters
RETINAFACE_DETECTION_FREQUENCY_SECS = 0.5     # detect faces using RetinaFace every X frames
SKELETON_DETECTION_FREQUENCY_FRAMES = 1     # detect faces using skeleton every Y frames


# RetinaFace parameters
ENABLE_RETINAFACE = True  # whether to use RetinaFace for face detection
RETINAFACE_CONFIDENCE_THRESHOLD = 0.5  # confidence threshold for face detection

# Skeleton parameters
ENABLE_SKELETON = True  # whether to use skeleton for face detection
SKELETON_MIN_DETECTION_CONFIDENCE = 0.8  # minimum confidence for detection
SKELETON_MIN_DETECTION_CONFIDENCE_SINGLE_PERSON = 0.5   # minimum confidence for detection when there's a a single person in the frame or less
SKELETON_MIN_TRACKING_CONFIDENCE = 0.8   # minimum confidence for tracking
DRAW_ENTIRE_SKELETON = True  # whether to draw the entire skeleton or just face landmarks
MAX_PEOPLE_IN_FRAME = 5  # maximum number of people to track in a single frame

# Tracker parameters
CREATE_NEW_TRACKER_THRESHOLD = 0.2  # If IoU with any existing tracker is above this, no new tracker is created

# Frame buffer parameters
FRAME_BUFFER_SIZE_SECONDS = RETINAFACE_DETECTION_FREQUENCY_SECS * 2  # Size of frame buffer in seconds

# Drawing parameters
RETINAFACE_COLOR = (0, 255, 0)    # Green for RetinaFace detections
SKELETON_COLOR = (0, 0, 255)      # Red for skeleton detections
TRACKER_COLOR = (255, 0, 0)       # Blue for tracker boxes

# Face anonymization parameters
ANONYMIZATION_METHOD = 'debug_mode'  # 'debug_mode', 'black_rectangle', or 'gaussian_blur'
GAUSSIAN_BLUR_KERNEL_SIZE = 15  # kernel size for Gaussian blur (must be odd)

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
        
        # Add padding to face bbox
        height, width = frame.shape[:2]
        bbox_x = [bbox[0], bbox[2]]
        bbox_y = [bbox[1], bbox[3]]
        padding_x = (max(bbox_x) - min(bbox_x)) * 0.5
        padding_y = (max(bbox_y) - min(bbox_y)) * 0.5
        bbox[0] = max(0, bbox[0] - padding_x)
        bbox[1] = max(0, bbox[1] - padding_y)
        bbox[2] = min(width, bbox[2] + padding_x)
        bbox[3] = min(height, bbox[3] + padding_y)

        detections.append({
            'source': 'retinaface',
            'confidence': face.get('score', 0.0),
            'bbox': bbox,
            'landmarks': face.get('landmarks', {})
        })
    return detections

def detect_faces_skeleton_recursively(frame, tracker_list_len):
    """Legacy method that detects faces using skeleton module with recursive blurring logic"""
    detections = []
    max_iterations = 5  # Maximum number of detections to prevent infinite loop
    current_frame = frame.copy()
    
    for iteration in range(max_iterations):
        if tracker_list_len <= 1 or iteration == 0:    # lower confidence threshold when there's a single person in the frame or less
            min_detection_confidence = SKELETON_MIN_DETECTION_CONFIDENCE_SINGLE_PERSON
        else:
            min_detection_confidence = SKELETON_MIN_DETECTION_CONFIDENCE
        skeleton_results = skeleton.detect_skeleton_poses(
            current_frame,
            min_detection_confidence=min_detection_confidence,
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
        padding_x = (face_x2 - face_x1)
        padding_y = (face_y2 - face_y1) * 1.5 # skeleton detctions are usually wider than they are tall, needs more padding
        face_x1 = max(0, face_x1 - padding_x)
        face_y1 = max(0, face_y1 - padding_y)
        face_x2 = min(width, face_x2 + padding_x)
        face_y2 = min(height, face_y2 + padding_y)
        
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

# def detect_faces_skeleton(frame):
#     """Detect faces using skeleton module with multi-pose detection"""
#     detections = []
    
#     # Get skeleton detections with maximum number of people specified
#     skeleton_results = skeleton.detect_skeleton_poses(
#         frame,
#         min_detection_confidence=SKELETON_MIN_DETECTION_CONFIDENCE,
#         min_tracking_confidence=SKELETON_MIN_TRACKING_CONFIDENCE,
#         # num_poses=MAX_PEOPLE_IN_FRAME
#     )
#       # If no poses detected, return empty list
#     if not (skeleton_results and skeleton_results.pose_landmarks):
#         return detections
    
#     # Process the detected pose
#     landmarks = skeleton_results.pose_landmarks.landmark
    
#     # Get face landmarks for tracking
#     face_points = [
#         landmarks[0],   # nose
#         landmarks[7],   # left eye
#         landmarks[8],   # right eye
#         landmarks[3],   # left ear
#         landmarks[6]    # right ear
#     ]
    
#     # Convert normalized coordinates to pixel coordinates for face bbox
#     height, width = frame.shape[:2]
#     face_x_coords = [int(point.x * width) for point in face_points]
#     face_y_coords = [int(point.y * height) for point in face_points]
#       # Create face detection bounding box
#     face_x1, face_y1 = min(face_x_coords), min(face_y_coords)
#     face_x2, face_y2 = max(face_x_coords), max(face_y_coords)
    
#     # Add padding to face bbox
#     padding = 40
#     face_x1 = max(0, face_x1 - padding)
#     face_y1 = max(0, face_y1 - padding)
#     face_x2 = min(width, face_x2 + padding)
#     face_y2 = min(height, face_y2 + padding)
    
#     # Add detection to list (using face bbox for tracking)
#     detections.append({
#         'source': 'skeleton',
#         'confidence': 1.0,
#         'bbox': [face_x1, face_y1, face_x2, face_y2],  # Face bbox for tracking
#         'landmarks': face_points,
#         'results': skeleton_results
#     })
    
#     return detections

def detect_faces_skeleton_multi(frame):
    """Detect faces using skeleton module with built-in multi-person detection - new API"""
    detections = []
    
    # Get skeleton detections with maximum number of people specified
    pose_landmarks_list = skeleton.detect_multi_skeleton_poses(
        frame,
        num_poses=MAX_PEOPLE_IN_FRAME
    )
    
    # If no poses detected, return empty list
    if not pose_landmarks_list:
        return detections

    # Process each detected pose
    for pose_landmarks in pose_landmarks_list:
        # Get face landmarks for tracking
        face_points = [
            pose_landmarks[0],   # nose
            pose_landmarks[7],   # left eye
            pose_landmarks[8],   # right eye
            pose_landmarks[3],   # left ear
            pose_landmarks[6]    # right ear
        ]
        
        # Convert normalized coordinates to pixel coordinates for face bbox
        height, width = frame.shape[:2]
        face_x_coords = [int(point.x * width) for point in face_points]
        face_y_coords = [int(point.y * height) for point in face_points]
        
        # Create face detection bounding box
        face_x1, face_y1 = min(face_x_coords), min(face_y_coords)
        face_x2, face_y2 = max(face_x_coords), max(face_y_coords)
        
        # Add padding to face bbox
        padding = 40
        face_x1 = max(0, face_x1 - padding)
        face_y1 = max(0, face_y1 - padding)
        face_x2 = min(width, face_x2 + padding)
        face_y2 = min(height, face_y2 + padding)        # Create a results object with the landmarks in the expected format
        results = type('SkeletonResults', (), {'pose_landmarks': type('LandmarkList', (), {'landmark': pose_landmarks})()})()
        
        # Add detection to list (using face bbox for tracking)
        detections.append({
            'source': 'skeleton_multi',
            'confidence': 1.0,
            'bbox': [face_x1, face_y1, face_x2, face_y2],  # Face bbox for tracking
            'landmarks': face_points,
            'results': results
        })
    
    return detections

def update_trackers(frame, tracker_list):
    """Update all active trackers with new frame"""
    active_trackers = []
    for tracker in tracker_list:
        is_active, bbox = tracker.update_tracker(frame)
        if is_active and bbox is not None:
            active_trackers.append(tracker)
    return active_trackers

def process_detections(frame, detections, tracker_list, source, frame_buffer=None, frame_count=None):
    """
    Process new detections and update trackers with backtracking support.
    
    For RetinaFace detections:
    - Match detections to existing trackers
    - Collect unmatched detections
    - Backtrack all unmatched detections at once (updates buffer frames)
    - Create fresh forward trackers for unmatched detections
    
    For Skeleton detections:
    - Match detections to existing trackers
    - Create new trackers immediately (no backtracking)
    """
    new_detections = []  # Collect unmatched detections
    
    for detection in detections:
        matched = False
        
        # Check for matches with existing trackers
        for tracker in tracker_list:
            iou = tracker.check_bbox_overlap(detection)
            if iou > CREATE_NEW_TRACKER_THRESHOLD:
                if source == 'retinaface' or (source == 'skeleton' and tracker.detection_source != 'retinaface'):
                    tracker.initialize_tracker(frame, detection)
                    # Reset waiting flag if tracker was waiting for detection
                    if tracker.waiting_for_detection:
                        tracker.waiting_for_detection = False
                        print(f"Tracker recovered with {source} detection")
                matched = True
                break
        
        # Collect unmatched detections
        if not matched:
            new_detections.append(detection)
    
    # Handle new detections
    if new_detections:
        if source == 'retinaface' and frame_buffer is not None:
            # Backtrack all new RetinaFace detections to update buffer frames
            print(f"\nFound {len(new_detections)} new RetinaFace detection(s)")
            frame_buffer.backtrack_and_update_buffer(
                new_detections,
                frame_count,
                confidence_threshold=RETINAFACE_CONFIDENCE_THRESHOLD,
                iou_threshold=CREATE_NEW_TRACKER_THRESHOLD,
                ssd_threshold=Tracker.CONFIDENCE_THRESHOLD,
                tracker_color=RETINAFACE_COLOR
            )
            
            # Create fresh forward trackers for the original new detections
            for detection in new_detections:
                new_tracker = Tracker(bbox_color=RETINAFACE_COLOR)
                new_tracker.initialize_tracker(frame, detection)
                tracker_list.append(new_tracker)
                print(f"Created forward tracker with detection intervals: {new_tracker.get_detection_intervals()}")
        else:
            # Skeleton detections or no buffer - create trackers normally
            color = RETINAFACE_COLOR if source == 'retinaface' else SKELETON_COLOR
            for detection in new_detections:
                new_tracker = Tracker(bbox_color=color)
                new_tracker.initialize_tracker(frame, detection)
                tracker_list.append(new_tracker)
                print(f"New {source} tracker created with detection intervals: {new_tracker.get_detection_intervals()}")

def anonymize_face_region(frame, bbox, method='black_rectangle'):
    """Anonymize a face region in the frame using the specified method
    
    Args:
        frame: Input frame
        bbox: Bounding box coordinates [x1, y1, x2, y2]
        method: Anonymization method ('black_rectangle' or 'gaussian_blur')
    
    Returns:
        Frame with anonymized face region
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    if method == 'black_rectangle':
        # Draw a black rectangle over the face region
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)
    elif method == 'gaussian_blur':
        # Clamp coordinates to frame boundaries to prevent empty regions
        height, width = frame.shape[:2]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width))  # Ensure x2 > x1
        y2 = max(y1 + 1, min(y2, height))  # Ensure y2 > y1
        
        # Extract the face region
        face_region = frame[y1:y2, x1:x2]
        if face_region.size > 0:  # Ensure the region is valid
            # Ensure blur kernel is smaller than face region dimensions
            region_h, region_w = face_region.shape[:2]
            max_kernel = min(region_w, region_h)
            
            # Skip blurring if region is too small (need at least 3x3 for blur)
            if max_kernel >= 3:
                # Clamp kernel size to fit within region (must be odd)
                kernel_size = min(GAUSSIAN_BLUR_KERNEL_SIZE, max_kernel if max_kernel % 2 == 1 else max_kernel - 1)
                
                # Apply Gaussian blur to the face region
                blurred_face = cv2.GaussianBlur(face_region, (kernel_size, kernel_size), 0)
                # Replace the original region with the blurred version
                frame[y1:y2, x1:x2] = blurred_face
    
    return frame

def draw_results(frame, detections_retinaface, detections_skeleton, active_trackers, 
                anonymization_method=ANONYMIZATION_METHOD):
    """Draw all detections and trackers on frame with optional face anonymization
    
    Args:
        frame: Input frame
        detections_retinaface: List of RetinaFace detections
        detections_skeleton: List of skeleton detections
        active_trackers: List of active trackers
        anonymization_method: Method to use ('debug_mode', 'black_rectangle', or 'gaussian_blur')
    """
    annotated_frame = frame.copy()
    
    # Apply face anonymization if not in debug mode
    if anonymization_method != 'debug_mode':
        # Anonymize RetinaFace detections
        for det in detections_retinaface:
            annotated_frame = anonymize_face_region(annotated_frame, det['bbox'], anonymization_method)
        
        # Anonymize Skeleton detections
        for det in detections_skeleton:
            annotated_frame = anonymize_face_region(annotated_frame, det['bbox'], anonymization_method)
        
        # Anonymize tracker regions
        for tracker in active_trackers:
            # Handle both Tracker objects and snapshot dictionaries
            if isinstance(tracker, dict):
                bbox = tracker.get('bbox')
            else:
                bbox = tracker.bbox
            
            if bbox:
                if isinstance(bbox, tuple):
                    x, y, w, h = map(int, bbox)
                    tracker_bbox = [x, y, x+w, y+h]
                else:
                    tracker_bbox = bbox[:4]
                annotated_frame = anonymize_face_region(annotated_frame, tracker_bbox, anonymization_method)
    
    # Draw debug information only in debug mode
    if anonymization_method == 'debug_mode':
        # Draw RetinaFace detections (frames only, not filled rectangles)
        for det in detections_retinaface:
            x1, y1, x2, y2 = map(int, det['bbox'])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), RETINAFACE_COLOR, 2)
            cv2.putText(annotated_frame, f"RF: {det['confidence']:.2f}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, RETINAFACE_COLOR, 2)
        
        # Draw Skeleton detections (frames only, not filled rectangles)
        for det in detections_skeleton:
            # Draw the face bounding box
            x1, y1, x2, y2 = map(int, det['bbox'])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), SKELETON_COLOR, 2)
            cv2.putText(annotated_frame, "Skeleton", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, SKELETON_COLOR, 2)
            
            # If DRAW_ENTIRE_SKELETON is True, draw the full skeleton
            if DRAW_ENTIRE_SKELETON and 'results' in det:
                if det['source'] == 'skeleton_multi':
                    # For multi-person detection, landmarks are already in the right format
                    skeleton.draw_multi_skeleton_landmarks(annotated_frame, [det['results'].pose_landmarks.landmark])
                else:
                    # For single-person detection from old API
                    skeleton.draw_skeleton_landmarks(annotated_frame, det['results'])
        
        # Draw tracker boxes (frames only, not filled rectangles)
        for tracker in active_trackers:
            # Handle both Tracker objects and snapshot dictionaries
            if isinstance(tracker, dict):
                bbox = tracker.get('bbox')
                detection_source = tracker.get('detection_source', 'unknown')
                ssd = tracker.get('ssd', 0.0)
                waiting_for_detection = tracker.get('waiting_for_detection', False)
            else:
                bbox = tracker.bbox
                detection_source = tracker.detection_source
                ssd = tracker.ssd
                waiting_for_detection = getattr(tracker, 'waiting_for_detection', False)
            
            if bbox:
                if isinstance(bbox, tuple):
                    x, y, w, h = map(int, bbox)
                else:
                    x, y, w, h = map(int, bbox[:4])
                color = TRACKER_COLOR
                # Add indicator if tracker is in re-detection phase or waiting for detection
                re_detection_indicator = " (re-det)" if detection_source == 're-detection' else ""
                waiting_indicator = " (waiting)" if waiting_for_detection else ""
                # Get frame counter for tracker objects
                frame_counter = getattr(tracker, 'frame_counter', -1) if not isinstance(tracker, dict) else tracker.get('frame_counter', -1)
                tracker_text = f"Track ({detection_source}){re_detection_indicator}{waiting_indicator} {ssd:.2f}"
                frame_text = f"FC:{frame_counter}"
                cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(annotated_frame, tracker_text, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.putText(annotated_frame, frame_text, (x, y-25),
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
    """Process a single video file with corrected frame buffer management"""
    # Initialize video capture and writer
    video_init = initialize_video(video_file, i, input_dir, output_dir, log_file)
    if video_init is None:
        return 0
        
    cap, out, frame_width, frame_height, fps, total_frames = video_init
    
    retinaface_freq_secs = set_retinaface_frequncy_secs(fps)
    
    # Initialize trackers list and counters
    tracker_list = []
    frame_count = 0
    frames_since_last_retinaface = 0
    frames_since_last_skeleton = 0

    # Initialize frame buffer
    frame_buffer = FrameBuffer(FRAME_BUFFER_SIZE_SECONDS * fps)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        current_frame_detections = []

        # Add frame to buffer FIRST (needed for backtracking to access current frame)
        buffer_full = frame_buffer.add_frame(frame, frame_count)

        # Process RetinaFace detections
        detections_retinaface = []
        if ENABLE_RETINAFACE and (frame_count <= 15 or frames_since_last_retinaface >= retinaface_freq_secs or (total_frames - frame_count ) <= 30):
            detections_retinaface = detect_faces_retinaface(frame)
            if detections_retinaface:
                process_detections(frame, detections_retinaface, tracker_list, 'retinaface', frame_buffer, frame_count)
                current_frame_detections.extend(detections_retinaface)
            frames_since_last_retinaface = 0

        # Process Skeleton detections
        detections_skeleton = []
        if ENABLE_SKELETON and (frame_count <= 15 or frames_since_last_skeleton >= SKELETON_DETECTION_FREQUENCY_FRAMES or (total_frames - frame_count ) <= 30):
            detections_skeleton = detect_faces_skeleton_recursively(frame, len(tracker_list))
            if detections_skeleton:
                process_detections(frame, detections_skeleton, tracker_list, 'skeleton', frame_buffer, frame_count)
                current_frame_detections.extend(detections_skeleton)
            frames_since_last_skeleton = 0

        # Update trackers
        tracker_list = update_trackers(frame, tracker_list)

        # Check if any trackers need RetinaFace detection
        trackers_needing_detection = [tracker for tracker in tracker_list if tracker.needs_retinaface_detection]
        if trackers_needing_detection and ENABLE_RETINAFACE:
            # Log that trackers are requesting detection
            print(
                f"Frame {frame_count}: {len(trackers_needing_detection)} tracker(s) requesting RetinaFace detection"
                f"Trackers frame counters: {[tracker.frame_counter for tracker in trackers_needing_detection]}"
                f"Trackers SSD: {[tracker.ssd for tracker in trackers_needing_detection]}"
                )
            
            # Perform RetinaFace detection for trackers that need it
            additional_retinaface_detections = detect_faces_retinaface(frame)
            if additional_retinaface_detections:
                process_detections(frame, additional_retinaface_detections, tracker_list, 'retinaface', frame_buffer, frame_count)
                current_frame_detections.extend(additional_retinaface_detections)
            
            # Reset the detection flags for all trackers that requested detection
            for tracker in trackers_needing_detection:
                tracker.reset_retinaface_detection_flag()
        
        # Handle trackers that were waiting for detection but no match was found
        trackers_waiting_for_detection = [tracker for tracker in tracker_list if tracker.waiting_for_detection]
        if trackers_waiting_for_detection:
            # Check if any of these trackers found a match in the current detections
            matched_trackers = []
            for tracker in trackers_waiting_for_detection:
                # Check if any current detection matches this tracker
                found_match = False
                for detection in current_frame_detections:
                    iou = tracker.check_bbox_overlap(detection)
                    if iou > CREATE_NEW_TRACKER_THRESHOLD:
                        found_match = True
                        break
                
                if not found_match:
                    # No match found, destroy the tracker
                    if not tracker.handle_detection_failure():
                        print(f"Frame {frame_count}: Tracker destroyed due to detection failure")
            
            # Remove destroyed trackers from the list
            tracker_list = [tracker for tracker in tracker_list if tracker.tracker is not None]
        
        # Update frame buffer with current detections and trackers
        frame_buffer.update_frame_detections(frame_count, current_frame_detections)
        frame_buffer.update_frame_trackers(frame_count, tracker_list)

        # Increment detection intervals
        frames_since_last_retinaface += 1
        frames_since_last_skeleton += 1

        # Write oldest frame when buffer is full
        if buffer_full:
            oldest_frame = frame_buffer.pop_frame()
            if oldest_frame:
                # Get detections and trackers that were active for this specific frame
                frame_retinaface = [d for d in oldest_frame.frame_detections if d['source'].startswith('retinaface')]
                frame_skeleton = [d for d in oldest_frame.frame_detections if d['source'].startswith('skeleton')]
                
                # Draw results and write frame
                annotated_frame = draw_results(oldest_frame.frame, frame_retinaface, frame_skeleton, oldest_frame.active_trackers, ANONYMIZATION_METHOD)
                out.write(annotated_frame)

    # Process remaining frames in buffer
    while len(frame_buffer.buffer) > 0:
        oldest_frame = frame_buffer.pop_frame()
        if oldest_frame:
            # Get detections and trackers that were active for this specific frame
            frame_retinaface = [d for d in oldest_frame.frame_detections if d['source'].startswith('retinaface')]
            frame_skeleton = [d for d in oldest_frame.frame_detections if d['source'].startswith('skeleton')]
            
            # Draw results and write frame
            annotated_frame = draw_results(oldest_frame.frame, frame_retinaface, frame_skeleton, oldest_frame.active_trackers, ANONYMIZATION_METHOD)
            out.write(annotated_frame)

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
    
    # Set up logging and timestamped output directory
    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%d_%m_%H_%M")
    output_dir = os.path.join(base_output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up log file in the timestamped directory
    log_file = os.path.join(output_dir, f'log_{timestamp}.txt')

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
            f"Average of {processing_time_secs / total_frames_processed:.2f} seconds for a frame\n"
            f"Output videos saved to: {output_dir}\n")

if __name__ == "__main__":
    main()
