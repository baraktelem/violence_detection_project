import cv2
import numpy as np
from frame_buffer import FrameBuffer
from retinaface import RetinaFace

def test_frame_buffer():
    """Test the frame buffer functionality"""
    print("Testing Frame Buffer...")
    
    # Create a simple test frame (black image)
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Initialize frame buffer
    buffer = FrameBuffer(10)  # Buffer size of 10 frames
    
    # Add some test frames
    for i in range(5):
        frame = test_frame.copy()
        # Add some random noise to make frames different
        frame += np.random.randint(0, 50, frame.shape, dtype=np.uint8)
        buffer.add_frame(frame, i)
        print(f"Added frame {i}, buffer size: {len(buffer.buffer)}")
    
    # Test IoU calculation
    box1 = [100, 100, 200, 200]
    box2 = [150, 150, 250, 250]
    iou = buffer.calculate_iou(box1, box2)
    print(f"IoU between boxes: {iou:.3f}")
    
    # Test frame retrieval
    frames = buffer.get_frames_between(1, 3)
    print(f"Frames between 1 and 3: {len(frames)} frames")
    
    # Test pop frame
    oldest_frame = buffer.pop_frame()
    if oldest_frame:
        print(f"Popped frame {oldest_frame.frame_number}")
    
    print("Frame buffer test completed!")

if __name__ == "__main__":
    test_frame_buffer() 