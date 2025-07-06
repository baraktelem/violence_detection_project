import os
import sys
import datetime
import argparse
import ctypes
import threading
import time
import signal
from ctypes import wintypes
from face_detection_combined import process_video

# Windows API constants for preventing sleep
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002

# Global flag to control the sleep prevention thread
sleep_prevention_active = False
sleep_prevention_thread = None
status_thread = None

def signal_handler(signum, frame):
    """Handle interrupt signals to ensure proper cleanup"""
    print(f"\nReceived signal {signum}, cleaning up...")
    allow_sleep()
    sys.exit(0)

def status_worker():
    """Background thread that periodically shows script is still running"""
    global sleep_prevention_active
    try:
        while sleep_prevention_active:
            # Show status every 5 minutes
            time.sleep(300)  # 5 minutes
            if sleep_prevention_active:
                current_time = datetime.datetime.now().strftime("%H:%M:%S")
                print(f"[{current_time}] Script is still running - sleep prevention active")
    except Exception as e:
        print(f"Error in status thread: {e}")

def prevent_sleep_worker():
    """Background thread that continuously prevents sleep"""
    global sleep_prevention_active
    try:
        kernel32 = ctypes.windll.kernel32
        
        while sleep_prevention_active:
            # Renew the sleep prevention every 30 seconds
            result = kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
            )
            
            if result == 0:
                print("Warning: Failed to renew sleep prevention")
            
            # Sleep for 30 seconds before renewing
            time.sleep(30)
            
    except Exception as e:
        print(f"Error in sleep prevention thread: {e}")

def prevent_sleep():
    """Start continuous sleep prevention"""
    global sleep_prevention_active, sleep_prevention_thread, status_thread
    
    try:
        # Load the kernel32 library
        kernel32 = ctypes.windll.kernel32
        
        # Initial sleep prevention
        result = kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        )
        
        if result == 0:
            print("Warning: Initial sleep prevention failed")
        else:
            print("System sleep prevention enabled - script will continue running even when screen is off")
        
        # Start background thread for continuous prevention
        sleep_prevention_active = True
        sleep_prevention_thread = threading.Thread(target=prevent_sleep_worker, daemon=True)
        sleep_prevention_thread.start()
        print("Continuous sleep prevention thread started")
        
        # Start status monitoring thread
        status_thread = threading.Thread(target=status_worker, daemon=True)
        status_thread.start()
        print("Status monitoring thread started")
        
    except Exception as e:
        print(f"Warning: Could not prevent system sleep: {e}")
        print("Script will continue but system may go to sleep")

def allow_sleep():
    """Stop sleep prevention and allow system to go to sleep again"""
    global sleep_prevention_active, sleep_prevention_thread, status_thread
    
    try:
        # Stop the background threads
        sleep_prevention_active = False
        if sleep_prevention_thread and sleep_prevention_thread.is_alive():
            sleep_prevention_thread.join(timeout=5)
        if status_thread and status_thread.is_alive():
            status_thread.join(timeout=5)
        
        # Restore normal sleep behavior
        kernel32 = ctypes.windll.kernel32
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        print("System sleep prevention disabled")
    except Exception as e:
        print(f"Warning: Could not restore sleep settings: {e}")

def main():
    # Set up signal handlers for proper cleanup
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    parser = argparse.ArgumentParser(description='Process video(s) with face detection and tracking')
    parser.add_argument('path', help='Path to video file or directory containing videos')
    parser.add_argument('--output-dir', '-o', help='Base output directory (default: ./output)')
    parser.add_argument('--no-sleep-prevention', action='store_true', 
                       help='Disable sleep prevention (not recommended for long processing)')
    
    args = parser.parse_args()
    
    # Validate input path
    if not os.path.exists(args.path):
        print(f"Error: Path not found: {args.path}")
        sys.exit(1)
    
    # Prevent system sleep unless explicitly disabled
    if not args.no_sleep_prevention:
        prevent_sleep()
    
    try:
        # Set up output directory
        output_base_dir = args.output_dir if args.output_dir else os.path.join(os.path.dirname(__file__), 'output')
        
        if os.path.isfile(args.path):
            # Process single video file
            process_single_video(args.path, output_base_dir)
        elif os.path.isdir(args.path):
            # Process all videos in directory
            process_videos_in_directory(args.path, output_base_dir)
        else:
            print(f"Error: Path is neither a file nor directory: {args.path}")
            sys.exit(1)
    
    except KeyboardInterrupt:
        print("\nScript interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)
    finally:
        # Always restore sleep settings when script finishes
        if not args.no_sleep_prevention:
            allow_sleep()

def process_single_video(video_path: str, output_base_dir: str):
    """Process a single video file"""
    # Create timestamped output directory
    timestamp = datetime.datetime.now().strftime("%d_%m_%H_%M")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(output_base_dir, f"{video_name}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up log file
    log_file = os.path.join(output_dir, f'log_{video_name}_{timestamp}.txt')
    
    print(f"Processing video: {video_path}")
    print(f"Output directory: {output_dir}")
    
    # Process the video using the existing function
    total_frames = process_video(video_path, 1, "", output_dir, log_file)
    
    if total_frames > 0:
        print(f"Successfully processed {total_frames} frames")
    else:
        print("Processing failed")
        sys.exit(1)

def process_videos_in_directory(directory_path: str, output_base_dir: str):
    """Process all video files in a directory"""
    # Get all video files
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv')
    video_files = [f for f in os.listdir(directory_path) 
                   if f.lower().endswith(video_extensions)]
    
    if not video_files:
        print(f"No video files found in directory: {directory_path}")
        return
    
    print(f"Found {len(video_files)} video files in {directory_path}")
    
    # Create output directory using directory name and timestamp
    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%d_%m_%H_%M")
    dir_name = os.path.basename(directory_path)
    output_dir = os.path.join(output_base_dir, f"{dir_name}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up single log file in the same template as face_detection_combined
    log_file = os.path.join(output_dir, f'log_{timestamp}.txt')
    
    # Import constants for logging
    from face_detection_combined import (
        ENABLE_RETINAFACE, ENABLE_SKELETON, RETINAFACE_DETECTION_FREQUENCY_SECS,
        SKELETON_DETECTION_FREQUENCY_FRAMES, RETINAFACE_CONFIDENCE_THRESHOLD,
        SKELETON_MIN_DETECTION_CONFIDENCE, SKELETON_MIN_TRACKING_CONFIDENCE
    )
    
    retinaface_state_text = (f'RetinaFace detects every {RETINAFACE_DETECTION_FREQUENCY_SECS} seconds with min confidence: {RETINAFACE_CONFIDENCE_THRESHOLD}\n' 
                            ) if ENABLE_RETINAFACE else 'RetinaFace is disabled\n'
    skeleton_state_text = (f'Skeleton detects every {SKELETON_DETECTION_FREQUENCY_FRAMES} frames with min detection: {SKELETON_MIN_DETECTION_CONFIDENCE}, '
                           f'and min tracking confidence: {SKELETON_MIN_TRACKING_CONFIDENCE}\n') if ENABLE_SKELETON else 'Skeleton is disabled\n'
    
    # Initialize log file
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(
            f'Detected {len(video_files)} video files in {directory_path}\n'
            f'{retinaface_state_text}'
            f'{skeleton_state_text}'
        )
    
    total_frames_processed = 0
    
    # Process each video
    for i, video_file in enumerate(video_files, start=1):
        video_path = os.path.join(directory_path, video_file)
        print(f"\nProcessing video {i}/{len(video_files)}: {video_file}")
        
        # Process the video using the same log file
        total_frames = process_video(video_file, i, directory_path, output_dir, log_file)
        total_frames_processed += total_frames
    
    # Log completion in the same template as face_detection_combined
    processing_time = datetime.datetime.now() - start_time
    processing_time_secs = processing_time.total_seconds()
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(
            f"\n[{datetime.datetime.now().strftime('%H:%M')}] Finished processing all videos!\n"
            f"Total frames processed: {total_frames_processed}\n"
            f"Total processing time: {processing_time}\n"
            f"Average of {processing_time_secs / total_frames_processed:.2f} seconds for a frame\n"
            f"Output videos saved to: {output_dir}\n")
    
    print(f"\nBatch processing completed!")
    print(f"Total videos: {len(video_files)}")
    print(f"Total frames: {total_frames_processed}")
    print(f"Output saved to: {output_dir}")

if __name__ == "__main__":
    main() 