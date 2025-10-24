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

    def find_earliest_new_detection(self, confidence_threshold=0.5, iou_threshold=0.2):
        """
        Binary search for the earliest frame with an untracked face detection.
        
        Args:
            confidence_threshold: RetinaFace confidence threshold for detection
            iou_threshold: IoU threshold to determine if a detection is already tracked (default 0.2)
        
        Returns:
            tuple: (BufferedFrame, list of untracked detection_info dicts) or (None, None) if not found
        """
        if len(self.buffer) == 0:
            return None, None
        
        # Binary search through the buffer
        left = 0
        right = len(self.buffer) - 1
        earliest_frame = None
        earliest_untracked_detections = None
        
        while left <= right:
            mid = (left + right) // 2
            frame_to_check = self.buffer[mid]
            
            # Run RetinaFace on this frame
            untracked_detections = self._find_untracked_faces_in_frame(
                frame_to_check,
                confidence_threshold,
                iou_threshold
            )
            
            if untracked_detections:
                # Found untracked face(s), save and look for earlier frames
                earliest_frame = frame_to_check
                earliest_untracked_detections = untracked_detections
                right = mid - 1
            else:
                # No untracked faces, look in later frames
                left = mid + 1
        
        return earliest_frame, earliest_untracked_detections

    def create_backtracked_trackers(self, frame_count, confidence_threshold=0.5, iou_threshold=0.2, tracker_color=(0, 255, 0)):
        """
        Find earliest untracked faces and create trackers for them. While updating trackers forward,
        also create trackers for any other untracked faces found in intermediate frame_detections.
        
        Args:
            frame_count: Current frame number
            confidence_threshold: RetinaFace confidence threshold
            iou_threshold: IoU threshold to determine if detection is tracked
            tracker_color: Color for new trackers
        
        Returns:
            list: List of Tracker objects that successfully tracked to current frame
        """
        # Find earliest untracked detections
        earliest_frame, untracked_detections = self.find_earliest_new_detection(
            confidence_threshold, iou_threshold
        )
        if not (earliest_frame and untracked_detections):
            return []
        
        # Create initial trackers for earliest untracked detections
        new_trackers = []
        for detection in untracked_detections:
            tracker = Tracker(bbox_color=tracker_color)
            tracker.initialize_tracker(earliest_frame.frame, detection)
            new_trackers.append(tracker)
        
        # Get intermediate frames from earliest to current
        intermediate_frames = self.get_frames_between(
            earliest_frame.frame_number,
            frame_count
        )
        
        # Update all trackers forward through intermediate frames
        for intermediate_frame in intermediate_frames[1:]:  # skip earliest frame
            # Update all existing new_trackers
            active_trackers = []
            for tracker in new_trackers:
                is_active, _ = tracker.update_tracker(intermediate_frame.frame, advance_counter=True)
                if is_active:
                    active_trackers.append(tracker)
            new_trackers = active_trackers
            
            # Check for untracked faces in this intermediate frame's detections
            for detection_in_frame in intermediate_frame.frame_detections:
                # Only consider RetinaFace detections
                if not detection_in_frame.get('source', '').startswith('retinaface'):
                    continue
                
                # Check if this detection is already tracked by any new_trackers
                is_tracked = False
                for tracker in new_trackers:
                    iou = tracker.check_bbox_overlap(detection_in_frame)
                    if iou > iou_threshold:
                        is_tracked = True
                        break
                
                # If not tracked, create a new tracker for it
                if not is_tracked:
                    opportunistic_tracker = Tracker(bbox_color=tracker_color)
                    opportunistic_tracker.initialize_tracker(intermediate_frame.frame, detection_in_frame)
                    new_trackers.append(opportunistic_tracker)
        
        return new_trackers

    def backtrack_and_update_buffer(self, new_detections, frame_count, 
                                    confidence_threshold=0.5, iou_threshold=0.2, 
                                    ssd_threshold=0.9, tracker_color=(0, 255, 0)):
        """
        Backtrack multiple new detections through buffer, updating frame.active_trackers as we go.
        
        Algorithm:
        1. Initialize backward trackers for all new detections at current frame
        2. Track backwards through buffer frames
        3. For each frame:
           - Update all backward trackers
           - APPEND tracker snapshots to frame.active_trackers
           - Run RetinaFace if any tracker has low SSD or fails
           - Validate trackers against RetinaFace results (close if not found)
           - Discover new untracked faces and create trackers for them
        4. Stop when:
           - No more active backward trackers, OR
           - Reached frame that already has RetinaFace detections (update it first, then stop)
        5. Cleanup all backward trackers (they're only for buffer annotation)
        
        Args:
            new_detections: List of detection dicts with 'bbox' and 'source'
            frame_count: Current frame number
            confidence_threshold: RetinaFace confidence threshold
            iou_threshold: IoU threshold for matching detections
            ssd_threshold: SSD threshold below which to run RetinaFace
            tracker_color: Color for backward trackers
        
        Returns:
            None (frames are updated in-place, no trackers returned)
        """
        if len(self.buffer) == 0 or not new_detections:
            return
        
        # Find current frame in buffer
        current_frame = None
        for bf in self.buffer:
            if bf.frame_number == frame_count:
                current_frame = bf
                break
        
        if current_frame is None:
            print(f"Warning: Current frame {frame_count} not found in buffer")
            return
        
        # Initialize backward trackers for all new detections
        backward_trackers = []
        for detection in new_detections:
            tracker = Tracker(bbox_color=tracker_color)
            tracker.initialize_tracker(current_frame.frame, detection)
            backward_trackers.append(tracker)
        
        print(f"Starting backtracking with {len(backward_trackers)} detection(s) from frame {frame_count}")
        
        # Get frames in reverse order (newest to oldest), excluding current frame
        frames_reversed = sorted(
            [f for f in self.buffer if f.frame_number < frame_count],
            key=lambda x: -x.frame_number
        )
        
        # Track backwards through buffer
        for buffered_frame in frames_reversed:
            # STOP CONDITION 1: No more active backward trackers
            if len(backward_trackers) == 0:
                print(f"Backtracking stopped at frame {buffered_frame.frame_number}: no active trackers")
                break
            
            # STOP CONDITION 2: Frame already has RetinaFace detections
            has_retinaface_detections = any(
                d.get('source', '').startswith('retinaface')
                for d in buffered_frame.frame_detections
            )
            
            if has_retinaface_detections:
                # UPDATE FIRST before stopping
                tracker_snapshots = self._create_tracker_snapshots(backward_trackers)
                buffered_frame.active_trackers.extend(tracker_snapshots)
                print(f"Backtracking stopped at frame {buffered_frame.frame_number}: has RetinaFace detections")
                print(f"  Added {len(tracker_snapshots)} tracker snapshot(s) to this frame")
                break
            
            # Update all backward trackers
            still_active_trackers = []
            all_bboxes = []
            lowest_ssd = 1.0
            any_tracker_failed = False
            
            for tracker in backward_trackers:
                is_active, bbox = tracker.update_tracker(buffered_frame.frame, advance_counter=False)
                if is_active and bbox is not None:
                    still_active_trackers.append(tracker)
                    all_bboxes.append(bbox)
                    ssd = tracker.ssd if hasattr(tracker, 'ssd') else 1.0
                    lowest_ssd = min(lowest_ssd, ssd)
                else:
                    any_tracker_failed = True
                    print(f"  Tracker failed at frame {buffered_frame.frame_number}")
            
            backward_trackers = still_active_trackers
            
            # Determine if we need to run RetinaFace
            should_run_retinaface = any_tracker_failed or (lowest_ssd < ssd_threshold)
            
            if should_run_retinaface:
                if any_tracker_failed:
                    print(f"  Running RetinaFace at frame {buffered_frame.frame_number}: tracker(s) failed")
                else:
                    print(f"  Running RetinaFace at frame {buffered_frame.frame_number}: lowest SSD {lowest_ssd:.3f} < {ssd_threshold}")
                
                # Run RetinaFace detection
                retinaface_detections = self._run_retinaface_on_frame(
                    buffered_frame, confidence_threshold
                )
                
                if retinaface_detections:
                    # Validate and reinitialize existing backward trackers
                    validated_trackers = []
                    for tracker in backward_trackers:
                        # Check if this tracker matches any RetinaFace detection
                        tracker_validated = False
                        matching_detection = None
                        for detection in retinaface_detections:
                            # Convert tracker bbox to [x1, y1, x2, y2] format
                            if isinstance(tracker.bbox, tuple) and len(tracker.bbox) == 4:
                                x, y, w, h = tracker.bbox
                                tracker_bbox_xyxy = [x, y, x + w, y + h]
                            else:
                                tracker_bbox_xyxy = tracker.bbox
                            
                            iou = self.calculate_iou(tracker_bbox_xyxy, detection['bbox'])
                            if iou > iou_threshold:
                                tracker_validated = True
                                matching_detection = detection
                                print(f"    Tracker validated (IoU: {iou:.3f}), reinitializing with RetinaFace bbox")
                                break
                        
                        if tracker_validated and matching_detection:
                            # Reinitialize tracker with accurate RetinaFace detection to recalibrate
                            tracker.initialize_tracker(buffered_frame.frame, matching_detection)
                            validated_trackers.append(tracker)
                        else:
                            print(f"    Tracker not validated by RetinaFace, closing")
                    
                    backward_trackers = validated_trackers
                    
                    # Discover new untracked faces
                    for detection in retinaface_detections:
                        is_already_tracked = False
                        
                        # Check if any current backward tracker is tracking this
                        for tracker in backward_trackers:
                            if isinstance(tracker.bbox, tuple) and len(tracker.bbox) == 4:
                                x, y, w, h = tracker.bbox
                                tracker_bbox_xyxy = [x, y, x + w, y + h]
                            else:
                                tracker_bbox_xyxy = tracker.bbox
                            
                            iou = self.calculate_iou(tracker_bbox_xyxy, detection['bbox'])
                            if iou > iou_threshold:
                                is_already_tracked = True
                                break
                        
                        # Also check if any existing forward tracker (in frame.active_trackers) is tracking this
                        if not is_already_tracked:
                            for tracker_snapshot in buffered_frame.active_trackers:
                                tracker_bbox = tracker_snapshot['bbox']
                                # Convert from (x, y, w, h) to [x1, y1, x2, y2]
                                if len(tracker_bbox) == 4:
                                    tracker_bbox_xyxy = [tracker_bbox[0], tracker_bbox[1],
                                                        tracker_bbox[0] + tracker_bbox[2],
                                                        tracker_bbox[1] + tracker_bbox[3]]
                                else:
                                    tracker_bbox_xyxy = tracker_bbox
                                
                                iou = self.calculate_iou(tracker_bbox_xyxy, detection['bbox'])
                                if iou > iou_threshold:
                                    is_already_tracked = True
                                    print(f"    Face already tracked by existing forward tracker")
                                    break
                        
                        # If not tracked by anyone, create new backward tracker
                        if not is_already_tracked:
                            new_tracker = Tracker(bbox_color=tracker_color)
                            new_tracker.initialize_tracker(buffered_frame.frame, detection)
                            backward_trackers.append(new_tracker)
                            print(f"    Discovered new face, created backward tracker")
                    
                    # Add detections to frame_detections to mark frame as having RetinaFace
                    buffered_frame.frame_detections.extend(retinaface_detections)
                else:
                    print(f"    RetinaFace found no faces")
            
            # APPEND tracker snapshots to frame's active_trackers
            if backward_trackers:
                tracker_snapshots = self._create_tracker_snapshots(backward_trackers)
                buffered_frame.active_trackers.extend(tracker_snapshots)
                print(f"  Frame {buffered_frame.frame_number}: added {len(tracker_snapshots)} tracker snapshot(s)")
        
        # Cleanup: destroy all backward trackers
        for tracker in backward_trackers:
            tracker.destroy_tracker()
        
        print(f"Backtracking complete")
        return

    # def find_earliest_new_detection(self, new_detection_bbox, start_frame_number, confidence_threshold=0.5):
    #     """
    #     Binary search for the earliest frame with a matching detection, using tracker-predicted bboxes for IoU.
    #     Args:
    #         new_detection_bbox: [x1,y1,x2,y2] of the new detection
    #         start_frame_number: frame number where detection occurred
    #         confidence_threshold: RetinaFace confidence threshold for detection
    #     Returns:
    #         tuple: (BufferedFrame, detection_info) or (None, None) if not found
    #     """
    #     if len(self.buffer) == 0:
    #         return None, None
    #     # Build trajectory from the actual detection frame
    #     trajectory = self.speculate_face_trajectory(
    #         new_detection_bbox,
    #         start_frame_number,
    #         validate_with_detector=False,
    #         confidence_threshold=confidence_threshold
    #     )
    #     # Map frame_number -> predicted_bbox
    #     traj_dict = {f_num: pred_bbox for f_num, pred_bbox, *_ in trajectory if pred_bbox is not None}
    #     # Binary search through the buffer
    #     left = 0
    #     right = len(self.buffer) - 1
    #     earliest_frame = None
    #     earliest_detection_info = None
    #     while left <= right:
    #         mid = (left + right) // 2
    #         frame_to_check = self.buffer[mid]
    #         # Use predicted bbox if available, else fallback to new_detection_bbox
    #         pred_bbox = traj_dict.get(frame_to_check.frame_number, new_detection_bbox)
    #         detection_found, detection_info = self._detect_face_in_frame(
    #             frame_to_check.frame,
    #             pred_bbox,
    #             confidence_threshold
    #         )
    #         if detection_found:
    #             earliest_frame = frame_to_check
    #             earliest_detection_info = detection_info
    #             right = mid - 1  # Look for earlier detections
    #         else:
    #             left = mid + 1  # Look in later frames
    #     return earliest_frame, earliest_detection_info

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

    def _create_tracker_snapshots(self, trackers):
        """
        Create lightweight snapshots of trackers for storing in buffered frames.
        
        Args:
            trackers: List of Tracker objects
        
        Returns:
            list: List of tracker snapshot dicts
        """
        snapshots = []
        for tracker in trackers:
            if tracker.bbox:
                snapshots.append({
                    'bbox': tuple(map(int, tracker.bbox)),
                    'detection_source': tracker.detection_source,
                    'ssd': tracker.ssd,
                    'waiting_for_detection': getattr(tracker, 'waiting_for_detection', False),
                    'frame_counter': tracker.frame_counter
                })
        return snapshots
    
    def _run_retinaface_on_frame(self, buffered_frame, confidence_threshold):
        """
        Run RetinaFace detection on a specific frame and return detections.
        
        Args:
            buffered_frame: BufferedFrame object
            confidence_threshold: Minimum confidence for detections
        
        Returns:
            list: List of detection dicts with 'bbox', 'source', 'confidence', 'landmarks'
        """
        try:
            faces = RetinaFace.detect_faces(buffered_frame.frame, threshold=confidence_threshold)
            if faces is None:
                return []
            
            detections = []
            for face in faces.values():
                detected_bbox = face['facial_area']
                detection_info = {
                    'source': 'retinaface_backtrack',
                    'confidence': face.get('score', 0.0),
                    'bbox': detected_bbox,
                    'landmarks': face.get('landmarks', {})
                }
                detections.append(detection_info)
            
            return detections
        except Exception as e:
            print(f"RetinaFace detection failed in _run_retinaface_on_frame: {e}")
            return []
    
    def _find_untracked_faces_in_frame(self, buffered_frame, confidence_threshold, iou_threshold):
        """
        Find all face detections in a frame that are NOT already being tracked.
        
        Args:
            buffered_frame: BufferedFrame object containing frame and active_trackers
            confidence_threshold: Minimum confidence for RetinaFace detection
            iou_threshold: IoU threshold to determine if detection overlaps with tracker (0.2)
        
        Returns:
            list: List of untracked detection info dicts, or empty list if none found
        """
        try:
            # Run RetinaFace on the frame
            faces = RetinaFace.detect_faces(buffered_frame.frame, threshold=confidence_threshold)
            if faces is None:
                return []
            
            untracked_detections = []
            
            # Check each detected face
            for face in faces.values():
                detected_bbox = face['facial_area']
                is_tracked = False
                
                # Check if this detection overlaps with any active tracker in this frame
                for tracker_snapshot in buffered_frame.active_trackers:
                    tracker_bbox = tracker_snapshot['bbox']
                    # Convert tracker bbox from (x, y, w, h) to [x1, y1, x2, y2] if needed
                    if len(tracker_bbox) == 4:
                        tracker_bbox_xyxy = [tracker_bbox[0], tracker_bbox[1], 
                                            tracker_bbox[0] + tracker_bbox[2], 
                                            tracker_bbox[1] + tracker_bbox[3]]
                    else:
                        tracker_bbox_xyxy = tracker_bbox
                    
                    iou = self.calculate_iou(detected_bbox, tracker_bbox_xyxy)
                    if iou > iou_threshold:
                        is_tracked = True
                        break
                
                # If not tracked, add to untracked list
                if not is_tracked:
                    detection_info = {
                        'source': 'retinaface_backtrack',
                        'confidence': face.get('score', 0.0),
                        'bbox': detected_bbox,
                        'landmarks': face.get('landmarks', {})
                    }
                    untracked_detections.append(detection_info)
            
            return untracked_detections
            
        except Exception as e:
            print(f"RetinaFace detection failed in _find_untracked_faces_in_frame: {e}")
            return []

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
