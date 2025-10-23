"""
Test script for the face detection and tracking system.

This script tests the combined face detection system on a video file (00_fall.mp4) with live display.
It demonstrates the integration of:
- RetinaFace detection: High-accuracy face detection run at configurable intervals
- Skeleton detection: Fast detection method for initial face discovery
- Multi-tracker system: Tracks detected faces across frames with OpenCV trackers
- Frame buffer: Stores recent frames for retrospective analysis
- Dynamic detection: Triggers additional RetinaFace detections when trackers need verification

Features:
- Real-time visualization of detection results and active trackers
- Interactive controls: pause/resume ('p'), step-by-step mode ('s'), quit ('q')
- Frame-by-frame navigation with spacebar in step mode
- On-screen display of frame count, tracker count, and detection statistics
- Automatic tracker lifecycle management (creation, updating, destruction)

The script processes the video frame by frame, applying detections at specified frequencies,
updating trackers, and displaying annotated results with bounding boxes and labels.
"""

import cv2
import os
import sys
from face_detection_combined import (
    detect_faces_retinaface, 
    detect_faces_skeleton_recursively,
    process_detections,
    update_trackers,
    draw_results,
    ENABLE_RETINAFACE,
    ENABLE_SKELETON,
    RETINAFACE_DETECTION_FREQUENCY_SECS,
    SKELETON_DETECTION_FREQUENCY_FRAMES,
    CREATE_NEW_TRACKER_THRESHOLD,
    FRAME_BUFFER_SIZE_SECONDS
)
from tracker import Tracker
from frame_buffer import FrameBuffer

def test_live_detection():
    """Test face detection system on 00_fall.mp4 with live display"""
    
    # Set up video capture
    input_dir = os.path.join(os.path.dirname(__file__), 'input', 'videos')
    video_path = os.path.join(input_dir, '00_fall.mp4')
    
    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found!")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file {video_path}")
        return

    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {video_path}")
    print(f"Resolution: {frame_width}x{frame_height}")
    print(f"FPS: {fps}")
    print(f"Total frames: {total_frames}")
    print(f"RetinaFace enabled: {ENABLE_RETINAFACE}")
    print(f"Skeleton enabled: {ENABLE_SKELETON}")
    print(f"RetinaFace frequency: {RETINAFACE_DETECTION_FREQUENCY_SECS}s")
    print(f"Skeleton frequency: {SKELETON_DETECTION_FREQUENCY_FRAMES} frames")
    print("\nPress 'q' to quit, 'p' to pause/resume, 's' to step frame")
    
    # Initialize tracking system
    tracker_list = []
    frame_count = 0
    frames_since_last_retinaface = 0
    frames_since_last_skeleton = 0
    
    # Calculate RetinaFace frequency in frames
    retinaface_freq_frames = int(fps * RETINAFACE_DETECTION_FREQUENCY_SECS)
    retinaface_freq_frames = max(1, retinaface_freq_frames)
    
    # Initialize frame buffer
    frame_buffer = FrameBuffer(FRAME_BUFFER_SIZE_SECONDS * fps)
    
    # Display control
    paused = False
    step_mode = False
    
    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("\nEnd of video reached")
                break
            
            frame_count += 1
            current_frame_detections = []
            
            # Process RetinaFace detections
            detections_retinaface = []
            if ENABLE_RETINAFACE and (frame_count <= 5 or frames_since_last_retinaface >= retinaface_freq_frames):
                detections_retinaface = detect_faces_retinaface(frame)
                if detections_retinaface:
                    process_detections(frame, detections_retinaface, tracker_list, 'retinaface', frame_buffer, frame_count)
                    current_frame_detections.extend(detections_retinaface)
                frames_since_last_retinaface = 0
            
            # Process Skeleton detections
            detections_skeleton = []
            if ENABLE_SKELETON and (frame_count <= 5 or frames_since_last_skeleton >= SKELETON_DETECTION_FREQUENCY_FRAMES):
                detections_skeleton = detect_faces_skeleton_recursively(frame)
                if detections_skeleton:
                    process_detections(frame, detections_skeleton, tracker_list, 'skeleton', frame_buffer, frame_count)
                    current_frame_detections.extend(detections_skeleton)
                frames_since_last_skeleton = 0
            
            # Update trackers
            tracker_list = update_trackers(frame, tracker_list)
            
            # Check if any trackers need RetinaFace detection
            trackers_needing_detection = [tracker for tracker in tracker_list if tracker.needs_retinaface_detection]
            if trackers_needing_detection and ENABLE_RETINAFACE:
                print(f"Frame {frame_count}: {len(trackers_needing_detection)} tracker(s) requesting RetinaFace detection")
                print(f"  Frame counters: {[tracker.frame_counter for tracker in trackers_needing_detection]}")
                print(f"  SSD scores: {[tracker.ssd for tracker in trackers_needing_detection]}")
                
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
            
            # Add frame to buffer
            buffer_full = frame_buffer.add_frame(frame, frame_count)
            
            # Update frame buffer with current detections and trackers
            frame_buffer.update_frame_detections(frame_count, current_frame_detections)
            frame_buffer.update_frame_trackers(frame_count, tracker_list)
            
            # Increment detection intervals
            frames_since_last_retinaface += 1
            frames_since_last_skeleton += 1
            
            # Draw results on current frame
            annotated_frame = draw_results(frame, detections_retinaface, detections_skeleton, tracker_list)
            
            # Add frame info overlay
            info_text = f"Frame: {frame_count}/{total_frames} | Trackers: {len(tracker_list)}"
            cv2.putText(annotated_frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add detection info
            rf_text = f"RF: {len(detections_retinaface)} | Skeleton: {len(detections_skeleton)}"
            cv2.putText(annotated_frame, rf_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add status
            status = "PAUSED" if paused else "PLAYING"
            cv2.putText(annotated_frame, status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if not paused else (0, 0, 255), 2)
            
            # Display the frame
            cv2.imshow('Face Detection Test - 00_fall.mp4', annotated_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print(f"Video {'paused' if paused else 'resumed'}")
        elif key == ord('s'):
            step_mode = not step_mode
            paused = step_mode
            print(f"Step mode {'enabled' if step_mode else 'disabled'}")
        elif key == ord(' '):  # Spacebar for step mode
            if step_mode:
                paused = False  # Temporarily unpause to process one frame
                print(f"Stepping to frame {frame_count + 1}")
        
        # If in step mode, pause after processing one frame
        if step_mode and not paused:
            paused = True
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nTest completed!")

if __name__ == "__main__":
    test_live_detection() 