def process_detections_with_backtrack(frame, detections, tracker_list, source, frame_buffer=None, frame_count=None):
    """Process new detections with backtracking support"""
    for detection in detections:
        matched = False
        
        # Check for matches with existing trackers
        for tracker in tracker_list:
            iou = tracker.check_bbox_overlap(detection)
            if iou > CREATE_NEW_TRACKER_THRESHOLD:
                # Update existing tracker
                if source == 'retinaface' or (source == 'skeleton' and tracker.detection_source != 'retinaface'):
                    tracker.initialize_tracker(frame, detection)
                matched = True
                break
        
        # If no match found and we have RetinaFace detection, try backtracking
        if (not matched) and (source == 'retinaface') and (frame_buffer is not None):
            earliest_frame, earliest_detection = frame_buffer.find_earliest_new_detection(
                detection['bbox'], 
                confidence_threshold=RETINAFACE_CONFIDENCE_THRESHOLD
            )
            
            if earliest_frame and earliest_detection:
                # Create new tracker starting from the earliest frame
                color = RETINAFACE_COLOR
                new_tracker = Tracker(bbox_color=color)
                new_tracker.initialize_tracker(earliest_frame.frame, earliest_detection)
                
                # Update tracker through all frames from earliest to current
                current_frame_idx = None
                earliest_frame_idx = None
                
                # Find indices of frames in buffer
                for i, buffered_frame in enumerate(frame_buffer.buffer):
                    if buffered_frame.frame_number == earliest_frame.frame_number:
                        earliest_frame_idx = i
                    if buffered_frame.frame_number == frame_count:
                        current_frame_idx = i
                
                # Update tracker through intermediate frames
                if earliest_frame_idx is not None and current_frame_idx is not None:
                    for i in range(earliest_frame_idx + 1, current_frame_idx + 1):
                        if i < len(frame_buffer.buffer):
                            intermediate_frame = frame_buffer.buffer[i]
                            is_active, bbox = new_tracker.update_tracker(intermediate_frame.frame, advance_counter=True)
                            if not is_active:
                                break
                
                tracker_list.append(new_tracker)
                matched = True
                
                # Mark this detection as backtracked
                detection['source'] = f"{source} (backtracked from frame {earliest_frame.frame_number})"
                
        # If still no match, create new tracker normally
        if not matched:
            color = RETINAFACE_COLOR if source == 'retinaface' else SKELETON_COLOR
            new_tracker = Tracker(bbox_color=color)
            new_tracker.initialize_tracker(frame, detection)
            tracker_list.append(new_tracker)

def process_video_corrected(video_file: str, i: int, input_dir: str, output_dir: str, log_file: str) -> int:
    """Corrected video processing with proper frame buffer management"""
    # Initialize video capture and writer
    video_init = initialize_video(video_file, i, input_dir, output_dir, log_file)
    if video_init is None:
        return 0
        
    cap, out, frame_width, frame_height, fps, total_frames = video_init
    
    retinaface_freq_frames = set_retinaface_frequncy_secs(fps)
    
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

        # Process RetinaFace detections
        detections_retinaface = []
        if ENABLE_RETINAFACE and (frame_count <= 5 or frames_since_last_retinaface >= retinaface_freq_frames):
            detections_retinaface = detect_faces_retinaface(frame)
            if detections_retinaface:
                process_detections_with_backtrack(
                    frame, detections_retinaface, tracker_list, 'retinaface', frame_buffer, frame_count
                )
                current_frame_detections.extend(detections_retinaface)
            frames_since_last_retinaface = 0

        # Process Skeleton detections
        detections_skeleton = []
        if ENABLE_SKELETON and (frame_count <= 5 or frames_since_last_skeleton >= SKELETON_DETECTION_FREQUENCY_FRAMES):
            detections_skeleton = detect_faces_skeleton_multi(frame)  # Use multi-person detection
            if detections_skeleton:
                process_detections_with_backtrack(
                    frame, detections_skeleton, tracker_list, 'skeleton', frame_buffer, frame_count
                )
                current_frame_detections.extend(detections_skeleton)
            frames_since_last_skeleton = 0

        # Update all trackers
        tracker_list = update_trackers(frame, tracker_list)

        # Add frame to buffer with current detections
        buffer_full = frame_buffer.add_frame(frame, frame_count, current_frame_detections)
        
        # Update tracker information for this frame
        frame_buffer.update_frame_trackers(frame_count, tracker_list)

        # Increment detection intervals
        frames_since_last_retinaface += 1
        frames_since_last_skeleton += 1

        # Write oldest frame when buffer is full
        if buffer_full:
            oldest_frame = frame_buffer.pop_frame()
            if oldest_frame:
                # Draw results using the detections and trackers that were active for this specific frame
                annotated_frame = draw_results_corrected(
                    oldest_frame.frame, 
                    oldest_frame.frame_detections,  # Use detections from this specific frame
                    oldest_frame.active_trackers    # Use trackers that were active for this frame
                )
                out.write(annotated_frame)

    # Process remaining frames in buffer
    while len(frame_buffer.buffer) > 0:
        oldest_frame = frame_buffer.pop_frame()
        if oldest_frame:
            annotated_frame = draw_results_corrected(
                oldest_frame.frame,
                oldest_frame.frame_detections,
                oldest_frame.active_trackers
            )
            out.write(annotated_frame)

    # Release resources
    cap.release()
    out.release()

    # Log completion
    with open(log_file, 'a') as f:
        f.write(f"[{datetime.datetime.now().strftime('%H:%M')}] Finished processing video {i}\n")

    return total_frames

def draw_results_corrected(frame, frame_detections, active_trackers):
    """Draw detections and trackers that were specifically active for this frame"""
    annotated_frame = frame.copy()
    
    # Draw detections that were found in this specific frame
    for det in frame_detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        
        if det['source'].startswith('retinaface'):
            color = RETINAFACE_COLOR
            label = f"RF: {det['confidence']:.2f}"
        elif det['source'].startswith('skeleton'):
            color = SKELETON_COLOR
            label = "Skeleton"
            # Draw skeleton if enabled and available
            if DRAW_ENTIRE_SKELETON and 'results' in det:
                if det['source'] == 'skeleton_multi':
                    skeleton.draw_multi_skeleton_landmarks(annotated_frame, [det['results'].pose_landmarks.landmark])
                else:
                    skeleton.draw_skeleton_landmarks(annotated_frame, det['results'])
        else:
            color = (128, 128, 128)  # Gray for unknown
            label = det['source']
            
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Draw trackers that were active for this frame
    for tracker in active_trackers:
        if tracker.bbox:
            x, y, w, h = map(int, tracker.bbox)
            color = TRACKER_COLOR
            tracker_text = f"Track ({tracker.detection_source}) SSD: {tracker.ssd:.2f}"
            cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(annotated_frame, tracker_text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return annotated_frame