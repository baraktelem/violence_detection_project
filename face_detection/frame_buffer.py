from collections import deque
import cv2
import numpy as np
from retinaface import RetinaFace
from tracker import Tracker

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
        # Ensure the size is an integer; round **up** so we never under-allocate
        self.buffer_size = int(np.ceil(buffer_size_seconds_times_fps))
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

    def find_earliest_new_detection(self, new_detection_bbox, start_frame_number, confidence_threshold=0.5):
        """
        Binary search for the earliest frame with a matching detection, using tracker-predicted bboxes for IoU.
        Args:
            new_detection_bbox: [x1,y1,x2,y2] of the new detection
            start_frame_number: frame number where detection occurred
            confidence_threshold: RetinaFace confidence threshold for detection
        Returns:
            tuple: (BufferedFrame, detection_info) or (None, None) if not found
        """
        if len(self.buffer) == 0:
            return None, None
        # Build trajectory from the actual detection frame
        trajectory = self.speculate_face_trajectory(
            new_detection_bbox,
            start_frame_number,
            validate_with_detector=False,
            confidence_threshold=confidence_threshold
        )
        # Map frame_number -> predicted_bbox
        traj_dict = {f_num: pred_bbox for f_num, pred_bbox, *_ in trajectory if pred_bbox is not None}
        # Binary search through the buffer
        left = 0
        right = len(self.buffer) - 1
        earliest_frame = None
        earliest_detection_info = None
        while left <= right:
            mid = (left + right) // 2
            frame_to_check = self.buffer[mid]
            # Use predicted bbox if available, else fallback to new_detection_bbox
            pred_bbox = traj_dict.get(frame_to_check.frame_number, new_detection_bbox)
            detection_found, detection_info = self._detect_face_in_frame(
                frame_to_check.frame,
                pred_bbox,
                confidence_threshold
            )
            if detection_found:
                earliest_frame = frame_to_check
                earliest_detection_info = detection_info
                right = mid - 1  # Look for earlier detections
            else:
                left = mid + 1  # Look in later frames
        return earliest_frame, earliest_detection_info

    def find_earliest_new_detection_serial(self, new_detection_bbox, start_frame_number, confidence_threshold=0.5):
        """
        Serially search from earliest to latest for the first frame where this detection can be found, using tracker-predicted bboxes for IoU.
        Args:
            new_detection_bbox: [x1,y1,x2,y2] of the new detection
            start_frame_number: frame number where detection occurred
            confidence_threshold: RetinaFace confidence threshold for detection
        Returns:
            tuple: (BufferedFrame, detection_info) or (None, None) if not found
        """
        if len(self.buffer) == 0:
            return None, None
        # Build trajectory from the actual detection frame
        trajectory = self.speculate_face_trajectory(
            new_detection_bbox,
            start_frame_number,
            validate_with_detector=False,
            confidence_threshold=confidence_threshold
        )
        traj_dict = {f_num: pred_bbox for f_num, pred_bbox, *_ in trajectory if pred_bbox is not None}
        # Scan from earliest to latest
        for frame_to_check in self.buffer:
            pred_bbox = traj_dict.get(frame_to_check.frame_number, new_detection_bbox)
            detection_found, detection_info = self._detect_face_in_frame(
                frame_to_check.frame,
                pred_bbox,
                confidence_threshold
            )
            if detection_found:
                return frame_to_check, detection_info
        return None, None

    def _detect_face_in_frame(self, frame, target_bbox, confidence_threshold):
        """
        Check if a face similar to target_bbox exists in the given frame.
        Args:
            frame: Frame to search in (np.ndarray)
            target_bbox: [x1,y1,x2,y2] of the target detection (can be tracker-predicted)
            confidence_threshold: Minimum confidence for RetinaFace detection
        Returns:
            tuple: (bool, dict) - (detection_found, detection_info)
        """
        try:
            faces = RetinaFace.detect_faces(frame, threshold=confidence_threshold)
            if faces is None:
                return False, None
            for face in faces.values():
                detected_bbox = face['facial_area']
                iou = self.calculate_iou(target_bbox, detected_bbox)
                if iou > 0.3:
                    detection_info = {
                        'source': 'retinaface_backtrack',
                        'confidence': face.get('score', 0.0),
                        'bbox': detected_bbox,
                        'landmarks': face.get('landmarks', {}),
                        'iou_with_pred': iou
                    }
                    return True, detection_info
        except Exception as e:
            print(f"RetinaFace detection failed: {e}")
            return False, None
        return False, None

    def update_frame_trackers(self, frame_number, active_trackers):
        """Update which trackers were active when this frame was processed.
        We store a lightweight snapshot (bbox, detection_source, ssd, waiting_for_detection) instead of the live Tracker objects
        to prevent future updates from modifying historical states."""
        snapshot_trackers = []
        for trk in active_trackers:
            if trk.bbox:
                        snapshot_trackers.append({
            'bbox': tuple(map(int, trk.bbox)),
            'detection_source': trk.detection_source,
            'ssd': trk.ssd,
            'waiting_for_detection': getattr(trk, 'waiting_for_detection', False),
            'frame_counter': trk.frame_counter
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

    def speculate_face_trajectory(self, new_detection_bbox, start_frame_number, validate_with_detector=False, confidence_threshold=0.5):
        """
        Use a tracker to estimate where the face would be in previous frames.
        Returns a list of (frame_number, predicted_bbox, ssd, is_active, detector_match, detector_info).
        If validate_with_detector is True, also runs _detect_face_in_frame for each frame.
        """
        # Find the frame to start from
        start_frame = None
        for f in self.buffer:
            if f.frame_number == start_frame_number:
                start_frame = f
                break
        if start_frame is None:
            return []

        # Initialize tracker at the starting frame
        detection = {'bbox': new_detection_bbox}
        tracker = Tracker(bbox_color=(128, 128, 128))
        tracker.initialize_tracker(start_frame.frame, detection)

        # Go backward through the buffer
        trajectory = []
        frames_sorted = sorted([f for f in self.buffer if f.frame_number <= start_frame_number],
                               key=lambda x: -x.frame_number)  # newest to oldest

        for f in frames_sorted[1:]:  # skip the start frame itself
            is_active, bbox = tracker.update_tracker(f.frame, advance_counter=False)
            ssd = tracker.ssd if hasattr(tracker, 'ssd') else None
            detector_match = None
            detector_info = None
            # if validate_with_detector:
            #     detector_match, detector_info = self._detect_face_in_frame(
            #         f.frame, new_detection_bbox, confidence_threshold)
            trajectory.append((f.frame_number, bbox, ssd, is_active, detector_match, detector_info))
            if not is_active:
                break

        return trajectory
