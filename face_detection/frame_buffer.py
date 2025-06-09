from collections import deque
import cv2
import numpy as np
from retinaface import RetinaFace

class BufferedFrame:
    """Class to store frame data with frame numbers and detection info"""
    def __init__(self, frame, frame_number, active_detections=None):
        self.frame = frame
        self.frame_number = frame_number
        # Store locations of known faces at this point in time
        self.active_detections = active_detections if active_detections else []
        self.has_detection = False  # Flag to indicate if this frame has a detection

class FrameBuffer:
    def __init__(self, retinaface_interval: int):
        """Initialize frame buffer with size 2x RetinaFace detection interval"""
        self.buffer_size = retinaface_interval * 2
        self.buffer = deque(maxlen=self.buffer_size)
        self.TRACKER_MATCH_THRESHOLD = 0.2
        self.retinaface_interval = retinaface_interval
        self.detection_found = False
        self.backtracking = False
        self.earliest_detection_frame = None

    def add_frame(self, frame: np.ndarray, frame_number: int, active_trackers=None):
        """Add a new frame to the buffer along with current tracker info"""
        active_detections = []
        if active_trackers:
            for detection in active_trackers:
                if 'bbox' in detection:
                    # Store the entire detection dictionary
                    active_detections.append(detection)
        
        buffered_frame = BufferedFrame(frame.copy(), frame_number, active_detections)
        self.buffer.append(buffered_frame)
        return len(self.buffer) == self.buffer_size

    def process_detection(self, frame_idx, detection_found):
        """Process a frame where detection was attempted"""
        if frame_idx < 0 or frame_idx >= len(self.buffer):
            return None
        
        frame = self.buffer[frame_idx]
        frame.has_detection = detection_found
        
        if detection_found and not self.backtracking:
            # Search backward for earliest detection
            self.earliest_detection_frame = self.find_earliest_detection(frame_idx)
            if self.earliest_detection_frame is not None:
                self.backtracking = True
                return self.earliest_detection_frame
        return None    
    
    def find_earliest_detection(self, current_idx):
        """Binary search for the earliest frame with a detection"""
        if current_idx < 0 or current_idx >= len(self.buffer):
            return None
            
        left = 0
        right = current_idx
        earliest_detection = None
        
        while left <= right:
            mid = (left + right) // 2
            if self.buffer[mid].has_detection:
                earliest_detection = mid
                right = mid - 1  # Look for earlier detections
            else:
                left = mid + 1  # Look in later frames
                
        return earliest_detection

    def get_frame_to_process(self):
        """Get the next frame that should be processed"""
        if not self.buffer:
            return None
        return self.buffer[0]

    def pop_frame(self):
        """Remove and return the oldest frame from the buffer"""
        if self.buffer:
            return self.buffer.popleft()
        return None

    def is_full(self):
        """Check if the buffer is at capacity"""
        return len(self.buffer) == self.buffer_size

    def clear_buffer(self):
        """Clear all frames from the buffer"""
        self.buffer.clear()
        self.backtracking = False
        self.earliest_detection_frame = None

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

    def find_earliest_new_detection(self, bbox, confidence_threshold=0.5):
        """Search for earliest frame where this appears to be a new detection
        
        Args:
            bbox: List of [x1,y1,x2,y2] coordinates for the detection
            confidence_threshold: IoU threshold for considering a detection a match
            
        Returns:
            tuple: (earliest_frame, num_detections) or (None, 0) if no match found
        """
        for frame in self.buffer:
            matched = False
            # Check each existing detection in this frame
            for existing_detection in frame.active_detections:
                iou = self.calculate_iou(bbox, existing_detection['bbox'])
                if iou > confidence_threshold:
                    matched = True
                    break
                    
            if not matched:
                # This frame doesn't have this detection yet
                return frame, len(frame.active_detections)
                
        return None, 0
