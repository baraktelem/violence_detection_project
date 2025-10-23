import cv2
import numpy as np
import random
from typing import Tuple, Optional

class Tracker:
    NUM_OF_FRAMES_TO_TRACK = 100  # Maximum number of frames to track an object before re-detection
    OVERLAP_THRESHOLD = 0.2
    CONFIDENCE_THRESHOLD = 0.85  # Minimum confidence to consider tracking successful

    def __init__(self, bbox_color=None, frames_to_track=NUM_OF_FRAMES_TO_TRACK):
        self.tracker = cv2.TrackerCSRT_create() 
        self.frame_counter = 0  # Frame counter to track how many frames the tracker has been active
        self.bbox = None  # Bounding box (to be set during initialization)
        self.NUM_OF_FRAMES_TO_TRACK = frames_to_track
        self.ssd = 1.0  # Last SSD (Sum of Squared Differences) value for tracking confidence
        if bbox_color is not None:
            self.bbox_color = bbox_color
        else:
            self.bbox_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))  # Random color for the bounding box
        self.detection_source = None
        self.template = None  # Store the initial template for comparison
        self._detection_intervals = self._calculate_detection_intervals()
        self.needs_retinaface_detection = False  # Flag to indicate if RetinaFace detection is needed
        self.waiting_for_detection = False  # Flag to indicate if tracker is waiting for detection after low confidence

    def initialize_tracker(self, frame, prediction) -> 'Tracker':
        """
        Initializes the tracker with the first frame and bounding box.
        This method will also reset the frame counter.
        """
        # Create new tracker if none exists
        if self.tracker is None:
            self.tracker = cv2.TrackerCSRT_create()
            
        # Get the bbox directly if it's a tuple/list, or extract from prediction if it's a dict
        if isinstance(prediction, dict):
            bbox = prediction['bbox']
            self.detection_source = prediction.get('source', 'unknown')
        else:
            bbox = prediction
            self.detection_source = 'unknown'
            
        # Convert [x1, y1, x2, y2] to (x, y, w, h)
        x1, y1, x2, y2 = bbox
        self.bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        
        self.tracker.init(frame, self.bbox)  # Initialize the tracker with the frame and bounding box
        self.frame_counter = 0  # Reset frame counter

        # Store the initial template
        x, y, w, h = self.bbox
        self.template = frame[y:y+h, x:x+w].copy()
        return self  # Returning self allows method chaining

    def _calculate_detection_intervals(self):
        """Calculate the frame intervals where RetinaFace detection should be requested.
        Returns a set of frame numbers where detection is needed.
        For example, if NUM_OF_FRAMES_TO_TRACK = 100, returns {50, 25, 12, 6, 3, 1}
        """
        intervals = set()
        current_interval = self.NUM_OF_FRAMES_TO_TRACK // 2
        
        while current_interval > 0:
            intervals.add(current_interval)
            current_interval = current_interval // 2
            
        return intervals

    def calc_tracking_ssd(self, frame):
        """
        Calculate tracking confidence score using template matching with TM_SQDIFF_NORMED
        Returns a score between 0 and 1, where 1 is perfect match.
        Note: TM_SQDIFF_NORMED returns 0 for perfect match, so we invert the score.
        """
        error_ret_val = -1, None  # Default return value in case of errors

        if self.template is None or self.bbox is None:
            return error_ret_val

        # Get current region
        x, y, w, h = map(int, self.bbox)
        
        # Clip coordinates to frame boundaries
        x_clipped = max(0, x)
        y_clipped = max(0, y)
        w_clipped = min(w, frame.shape[1] - x_clipped)
        h_clipped = min(h, frame.shape[0] - y_clipped)
        
        # Check if the clipped region is too small to be meaningful
        if w_clipped <= 0 or h_clipped <= 0:
            return error_ret_val # Region is completely out of bounds
        
        current_region = frame[y_clipped:y_clipped+h_clipped, x_clipped:x_clipped+w_clipped]
        
        tracker_template = self.template.copy()
        # Resize regions to the minimum dimensions
        if current_region.shape != self.template.shape:
            try:
                # Get minimum height and width
                min_height = min(current_region.shape[0], self.template.shape[0])
                min_width = min(current_region.shape[1], self.template.shape[1])
                
                # Resize both regions to minimum dimensions
                current_region = cv2.resize(current_region, (min_width, min_height))
                tracker_template = cv2.resize(tracker_template, (min_width, min_height))
            except cv2.error:
                return error_ret_val  # Return error if resizing fails

        # Calculate normalized squared difference
        try:
            # Use cv2.matchTemplate with TM_SQDIFF_NORMED for better performance
            result = cv2.matchTemplate(current_region, tracker_template, cv2.TM_SQDIFF_NORMED)
            confidence = float(result[0][0])
            # Convert from [0, 1] range to [1, 0] range (invert since SQDIFF gives 0 for perfect match)
            confidence = 1.0 - confidence
        except cv2.error:
            return error_ret_val  # Return error if template matching fails

        self.ssd = confidence
        self.template = tracker_template
        return confidence, current_region

    def update_tracker(self, frame, advance_counter=True):
        """
        Updates the tracker with a new frame and returns the updated bounding box.
        If the tracker exceeds the specified number of frames to track, it stops tracking.
        Also sets flag for RetinaFace detection at specific intervals.
        """
        # If the tracker has already been destroyed, signal inactive immediately
        if self.tracker is None:
            return False, None

        self.frame_counter = self.frame_counter + 1 if advance_counter else self.frame_counter  # Increment frame counter if specified

        # Check if RetinaFace detection is needed at this frame
        self.needs_retinaface_detection = (self.NUM_OF_FRAMES_TO_TRACK - self.frame_counter) in self._detection_intervals

        # If the tracker has been active for more than the specified number of frames, destroy it
        if self.frame_counter >= self.NUM_OF_FRAMES_TO_TRACK:
            self.destroy_tracker()
            return False, None  # Return False to indicate tracking failure
        elif self.frame_counter >= self.NUM_OF_FRAMES_TO_TRACK * 0.5:
            self.detection_source = 're-detection'  # Change detection source to indicate re-detection phase

        ok, new_bbox = self.tracker.update(frame)  # Update the tracker with the new frame
        
        # Check for tracker failure first before updating bbox
        if not ok or new_bbox is None:
            # Tracker failed - request detection without updating bbox
            self.needs_retinaface_detection = True
            self.waiting_for_detection = True
            return True, self.bbox  # Return last valid bbox, keep tracker alive for detection
        
        # Update bbox and calculate confidence (only if tracking succeeded)
        self.bbox = new_bbox
        confidence, region = self.calc_tracking_ssd(frame)

        # If confidence is too low, request detection instead of destroying tracker
        if confidence < self.CONFIDENCE_THRESHOLD:
            self.needs_retinaface_detection = True
            self.waiting_for_detection = True
            return True, new_bbox  # Continue tracking but mark as needing detection
        
        elif region is not None:
            # Update the template with the current region for next comparison
            self.template = region.copy()
            # Reset waiting flag if confidence is good
            self.waiting_for_detection = False

        return True, new_bbox  # Return updated bounding box if tracking is successful

    def reset_retinaface_detection_flag(self):
        """Reset the RetinaFace detection flag after detection has been performed"""
        self.needs_retinaface_detection = False

    def handle_detection_failure(self):
        """Handle the case when detection was requested but no match was found.
        This should be called when a tracker was waiting for detection but no matching
        detection was found in the current frame."""
        if self.waiting_for_detection:
            self.destroy_tracker()
            return False
        return True

    def get_detection_intervals(self):
        """Get the detection intervals for debugging purposes"""
        return sorted(self._detection_intervals, reverse=True)

    def destroy_tracker(self):
        """
        Destroys the tracker and frees up the resources.
        """
        del self.tracker  # Explicitly delete the tracker object to free resources
        self.tracker = None  # Set the tracker reference to None

    def check_bbox_overlap(self, prediction):
        """Calculate overlap between current tracker bbox and new detection.
        Returns the maximum of:
        1. IoU (Intersection over Union)
        2. Containment ratio (Intersection over area of smaller box)
        This ensures we detect both partial overlaps and containment cases.
        """
        if isinstance(prediction, dict):
            x1, y1, x2, y2 = prediction['bbox']
            pred_bbox = (x1, y1, x2 - x1, y2 - y1)
        else:
            x1, y1, x2, y2 = prediction
            pred_bbox = (x1, y1, x2 - x1, y2 - y1)

        x_track, y_track, w_track, h_track = self.bbox
        x_pred, y_pred, w_pred, h_pred = pred_bbox

        # Calculate the intersection
        inter_left = max(x_track, x_pred)
        inter_top = max(y_track, y_pred)
        inter_right = min(x_track + w_track, x_pred + w_pred)
        inter_bottom = min(y_track + h_track, y_pred + h_pred)

        # Check if there is an intersection
        if inter_right < inter_left or inter_bottom < inter_top:
            return 0.0

        # Calculate intersection area
        intersection_area = (inter_right - inter_left) * (inter_bottom - inter_top)

        # Calculate areas
        track_area = w_track * h_track
        pred_area = w_pred * h_pred
        
        # Calculate containment ratio (intersection over area of smaller box)
        smaller_area = min(track_area, pred_area)
        containment_ratio = intersection_area / smaller_area if smaller_area > 0 else 0.0
        
        # Calculate traditional IoU
        union_area = track_area + pred_area - intersection_area
        iou = intersection_area / union_area if union_area > 0 else 0.0

        # Return the maximum of IoU and containment ratio
        return max(iou, containment_ratio)