import cv2
import numpy as np
from retinaface import RetinaFace
from tracker import Tracker
import skeleton
import os

def interactive_tracker_test():
    """Interactive script to test tracker functionality with hospital video"""
    
    # Video path
    input_dir = os.path.join(os.path.dirname(__file__), 'input', 'videos')
    video_path = os.path.join(input_dir, "01_hospital_exp.mp4")
    
    if not os.path.exists(video_path):
        print(f"Error: Video file {video_path} not found!")
        return
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video: {fps} FPS, {total_frames} frames, {width}x{height}")
    print("Press any key to start...")
    cv2.waitKey(0)
    
    # Store frames for backtracking
    frames = []
    frame_count = 0
    tracker = None
    detection_frame = None
    backtracking = False
    current_frame_idx = 0
    
    print("Starting video playback...")
    
    while True:
        if not backtracking:
            # Normal forward playback
            ret, frame = cap.read()
            if not ret:
                print("End of video reached")
                break
            
            frames.append(frame.copy())
            frame_count += 1
            
            # Display frame number and wait 2 seconds initially
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            if frame_count <= fps * 2:  # First 2 seconds
                cv2.putText(display_frame, "Waiting 2 seconds...", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.imshow('Interactive Tracker Test', display_frame)
                cv2.waitKey(1000 // fps)  # Wait for 1/fps seconds
                continue
            
            # Run RetinaFace detection
            if tracker is None:
                cv2.putText(display_frame, "Running RetinaFace detection...", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Interactive Tracker Test', display_frame)
                cv2.waitKey(100)  # Brief pause to show detection message
                
                faces = RetinaFace.detect_faces(frame, threshold=0.5)
                if faces is not None and len(faces) > 0:
                    print(f"RetinaFace found {len(faces)} face(s) at frame {frame_count}!")
                    
                    # Create a tracker for each detected face
                    trackers = []
                    colors = [(255, 0, 0), (0, 255, 255), (255, 255, 0), (255, 0, 255), (0, 255, 0)]  # Blue, Cyan, Yellow, Magenta, Green
                    
                    for i, (face_key, face) in enumerate(faces.items()):
                        bbox = face['facial_area']  # [x1, y1, x2, y2]
                        
                        # Add padding to face bbox (same as in main code)
                        bbox_x = [bbox[0], bbox[2]]
                        bbox_y = [bbox[1], bbox[3]]
                        padding_x = (max(bbox_x) - min(bbox_x)) * 0.25
                        padding_y = (max(bbox_y) - min(bbox_y)) * 0.25
                        bbox[0] = max(0, bbox[0] - padding_x)
                        bbox[1] = max(0, bbox[1] - padding_y)
                        bbox[2] = min(width, bbox[2] + padding_x)
                        bbox[3] = min(height, bbox[3] + padding_y)
                        
                        detection = {
                            'source': 'retinaface',
                            'confidence': face.get('score', 0.0),
                            'bbox': bbox,
                            'landmarks': face.get('landmarks', {})
                        }
                        
                        # Create tracker with unique color
                        color = colors[i % len(colors)]
                        new_tracker = Tracker(bbox_color=color)
                        new_tracker.initialize_tracker(frame, detection)
                        trackers.append(new_tracker)
                        
                        print(f"  Face {i+1}: bbox={bbox}, confidence={detection['confidence']:.3f}")
                        
                        # Draw detection
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(display_frame, f"RF{i+1}: {detection['confidence']:.2f}", (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # Store all trackers
                    tracker = trackers  # Now tracker is a list of trackers
                    detection_frame = frame_count
                    
                    print("Press 'b' to start backtracking, or any other key to continue...")
                    
                    cv2.imshow('Interactive Tracker Test', display_frame)
                    key = cv2.waitKey(0)
                    
                    if key == ord('b'):
                        backtracking = True
                        current_frame_idx = len(frames) - 1
                        print("Starting backtracking...")
                        print("Controls:")
                        print("  Any key: Go back one frame")
                        print("  'f': Go forward one frame")
                        print("  'r': Run RetinaFace detection")
                        print("  's': Run Skeleton detection")
                        print("  'q': Quit")
                        continue
                    elif key == ord('q'):
                        break
                else:
                    cv2.putText(display_frame, "No faces detected", (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Show current frame
            cv2.imshow('Interactive Tracker Test', display_frame)
            key = cv2.waitKey(1000 // fps)
            
            if key == ord('q'):
                break
        else:
            # Backtracking mode
            if current_frame_idx < 0:
                print("Reached the beginning of stored frames")
                backtracking = False
                continue
            
            # Get frame from stored frames
            frame = frames[current_frame_idx]
            frame_num = current_frame_idx + 1
            
            # Update tracker on this frame
            active_trackers = []
            for i, trk in enumerate(tracker):
                is_active, bbox = trk.update_tracker(frame, advance_counter=False)
                if is_active and bbox:
                    active_trackers.append((i, trk, bbox))
            
            # Draw frame
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Backtracking - Frame: {frame_num}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Draw tracker info for all active trackers
            if active_trackers:
                cv2.putText(display_frame, f"Active: Yes ({len(active_trackers)} trackers)", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                for i, trk, bbox in active_trackers:
                    x, y, w, h = map(int, bbox)
                    color = trk.bbox_color
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(display_frame, f"T{i+1} SSD: {trk.ssd:.3f}", (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            else:
                cv2.putText(display_frame, f"Active: No", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Draw controls info
            cv2.putText(display_frame, "r:RetinaFace s:Skeleton f:Forward q:Quit", (10, height-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Interactive Tracker Test', display_frame)
            key = cv2.waitKey(0)
            
            if key == ord('q'):
                break
            elif key == ord('f'):
                # Go forward one frame
                current_frame_idx = min(current_frame_idx + 1, len(frames) - 1)
            elif key == ord('r'):
                # Run RetinaFace detection on current frame
                print(f"Running RetinaFace on frame {frame_num}...")
                faces = RetinaFace.detect_faces(frame, threshold=0.5)
                
                if faces is not None and len(faces) > 0:
                    print(f"RetinaFace found {len(faces)} face(s):")
                    for i, (face_key, face) in enumerate(faces.items()):
                        bbox = face['facial_area']
                        confidence = face.get('score', 0.0)
                        print(f"  Face {i+1}: bbox={bbox}, confidence={confidence:.3f}")
                        
                        # Draw detection
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(display_frame, f"RF: {confidence:.2f}", (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                else:
                    print("RetinaFace: No faces detected")
                    cv2.putText(display_frame, "RF: No faces", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                cv2.imshow('Interactive Tracker Test', display_frame)
                cv2.waitKey(1000)  # Show results for 1 second
                
            elif key == ord('s'):
                # Run Skeleton detection on current frame
                print(f"Running Skeleton detection on frame {frame_num}...")
                try:
                    skeleton_results = skeleton.detect_skeleton_poses(
                        frame,
                        min_detection_confidence=0.8,
                        min_tracking_confidence=0.8
                    )
                    
                    if skeleton_results and skeleton_results.pose_landmarks:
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
                        face_x_coords = [int(point.x * width) for point in face_points]
                        face_y_coords = [int(point.y * height) for point in face_points]
                        
                        # Create face detection bounding box
                        face_x1, face_y1 = min(face_x_coords), min(face_y_coords)
                        face_x2, face_y2 = max(face_x_coords), max(face_y_coords)
                        
                        # Add padding to face bbox
                        padding_x = (face_x2 - face_x1) * 0.5
                        padding_y = (face_y2 - face_y1) * 0.5
                        face_x1 = max(0, face_x1 - padding_x)
                        face_y1 = max(0, face_y1 - padding_y)
                        face_x2 = min(width, face_x2 + padding_x)
                        face_y2 = min(height, face_y2 + padding_y)
                        
                        bbox = [face_x1, face_y1, face_x2, face_y2]
                        print(f"Skeleton: Face bbox={bbox}")
                        
                        # Draw detection
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(display_frame, "Skeleton", (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                        
                        # Draw skeleton landmarks
                        skeleton.draw_skeleton_landmarks(display_frame, skeleton_results)
                    else:
                        print("Skeleton: No poses detected")
                        cv2.putText(display_frame, "Skeleton: No poses", (10, 110),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                except Exception as e:
                    print(f"Skeleton detection error: {e}")
                    cv2.putText(display_frame, f"Skeleton error", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                cv2.imshow('Interactive Tracker Test', display_frame)
                cv2.waitKey(1000)  # Show results for 1 second
                
            else:
                # Go back one frame (default)
                current_frame_idx -= 1
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Interactive tracker test completed!")

if __name__ == "__main__":
    interactive_tracker_test() 