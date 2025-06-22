from collections import deque
import cv2
import numpy as np
from retinaface import RetinaFace

class BufferedFrame:
    """Class to store frame data with frame numbers and detection info"""
    def __init__(self, frame, frame_number):
        self.frame = frame.copy()  # Make sure to copy the frame
        self.frame_number = frame_number
        # Store detections that were found in this specific frame
        self.frame_detections = []
        # Store which trackers were active when this frame was processed
        self.active_trackers = []
        
class FrameBuffer:
    def __init__(self, buffer_size_seconds_times_fps: int):
        """Initialize frame buffer"""
        self.buffer_size = buffer_size_seconds_times_fps
        self.buffer = deque(maxlen=self.buffer_size)
        self.retinaface_confidence_threshold = 0.5

    def add_frame(self, frame: np.ndarray, frame_number: int):
        """Add a new frame to the buffer"""
        buffered_frame = BufferedFrame(frame, frame_number)
        self.buffer.append(buffered_frame)
        return len(self.buffer) == self.buffer_size

    def pop_frame(self):
        """Remove and return the oldest frame from the buffer"""
        if self.buffer:
            return self.buffer.popleft()
        return None

    def calculate_iou(self, box1, box2):
        """Calculate IoU between two bounding boxes [x1,y1,x2,y2]"""
        # Calculate intersection box coordinates
        inter_left = max(box1[0], box2[0])
        inter_top = max(box1[1], box2[1])
        inter_right = min(box1[2], box2[2])
        inter_bottom = min(box1[3], box2[3])

        # Check if there is an intersection
        if inter_right < inter_left or inter_bottom < inter_top:
            return 0.0

        # Calculate intersection area
        inter_area = max(0, inter_right - inter_left) * max(0, inter_bottom - inter_top)

        # Calculate union area
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area

        # Calculate IoU
        return inter_area / union_area if union_area > 0 else 0.0

    def find_earliest_new_detection(self, new_detection_bbox, confidence_threshold=0.5):
        """
        Binary search to find the earliest frame where this detection can be found.
        
        Args:
            new_detection_bbox: [x1,y1,x2,y2] of the new detection
            confidence_threshold: RetinaFace confidence threshold for detection
            
        Returns:
            tuple: (BufferedFrame, detection_info) or (None, None) if not found
        """
        if len(self.buffer) == 0:
            return None, None
            
        # Binary search through the buffer
        left = 0
        right = len(self.buffer) - 1
        earliest_frame = None
        earliest_detection_info = None
        
        while left <= right:
            mid = (left + right) // 2
            frame_to_check = self.buffer[mid]
            
            # Run RetinaFace detection on this frame
            detection_found, detection_info = self._detect_face_in_frame(
                frame_to_check.frame, 
                new_detection_bbox, 
                confidence_threshold
            )
            
            if detection_found:
                # Face found in this frame, search for earlier occurrence
                earliest_frame = frame_to_check
                earliest_detection_info = detection_info
                right = mid - 1  # Look for earlier frames
            else:
                # Face not found, search in later frames
                left = mid + 1
                
        return earliest_frame, earliest_detection_info

    def _detect_face_in_frame(self, frame, target_bbox, confidence_threshold):
        """
        Check if a face similar to target_bbox exists in the given frame.
        
        Args:
            frame: Frame to search in
            target_bbox: [x1,y1,x2,y2] of the target detection
            confidence_threshold: Minimum confidence for RetinaFace detection
            
        Returns:
            tuple: (bool, dict) - (detection_found, detection_info)
        """
        try:
            # Run RetinaFace on this frame
            faces = RetinaFace.detect_faces(frame, threshold=confidence_threshold)
            
            if faces is None:
                return False, None
                
            # Check each detected face
            for face_key in faces.keys():
                face = faces[face_key]
                detected_bbox = face['facial_area']  # [x1, y1, x2, y2]
                
                # Calculate IoU with target bbox
                iou = self.calculate_iou(target_bbox, detected_bbox)
                
                # If IoU is high enough, consider it a match
                if iou > 0.3:  # Adjust this threshold as needed
                    detection_info = {
                        'source': 'retinaface_backtrack',
                        'confidence': face.get('score', 0.0),
                        'bbox': detected_bbox,
                        'landmarks': face.get('landmarks', {}),
                        'iou_with_target': iou
                    }
                    return True, detection_info
                    
        except Exception as e:
            # If RetinaFace fails, return False
            print(f"RetinaFace detection failed: {e}")
            return False, None
            
        return False, None

    def update_frame_trackers(self, frame_number, active_trackers):
        """Update which trackers were active when this frame was processed.
        We store a lightweight snapshot (bbox, detection_source, ssd) instead of the live Tracker objects
        to prevent future updates from modifying historical states."""
        snapshot_trackers = []
        for trk in active_trackers:
            if trk.bbox:
                snapshot_trackers.append({
                    'bbox': tuple(map(int, trk.bbox)),
                    'detection_source': trk.detection_source,
                    'ssd': trk.ssd
                })
        for buffered_frame in self.buffer:
            if buffered_frame.frame_number == frame_number:
                buffered_frame.active_trackers = snapshot_trackers
                break

    def update_frame_detections(self, frame_number, detections):
        """Update detections found in a specific frame"""
        # Find the frame in buffer and update its detection info
        for buffered_frame in self.buffer:
            if buffered_frame.frame_number == frame_number:
                buffered_frame.frame_detections = detections.copy()
                break

    def get_frames_between(self, start_frame_number, end_frame_number):
        """Get all frames between start_frame_number and end_frame_number (inclusive)"""
        frames = []
        for buffered_frame in self.buffer:
            if start_frame_number <= buffered_frame.frame_number <= end_frame_number:
                frames.append(buffered_frame)
        return sorted(frames, key=lambda x: x.frame_number)
