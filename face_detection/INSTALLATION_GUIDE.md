# Face Anonymization Project - Installation Guide
# For users with limited technical knowledge

## Quick Installation (Windows):
1. Download and install Python from https://python.org (check "Add to PATH")
2. Open Command Prompt (cmd) and run:
   pip install -r requirements.txt

## Quick Installation (Mac/Linux):
1. Install Python using your system's package manager
2. Open Terminal and run:
   pip3 install -r requirements.txt

## Troubleshooting:
- If you get "pip not found" error, try: python -m pip install -r requirements.txt
- If you get permission errors, try: pip install --user -r requirements.txt
- If you get version conflicts, use this command: pip install --force-reinstall -r requirements_improved.txt
- For Mac users, you might need: pip3 install -r requirements.txt

## What each package does:
- opencv-contrib-python: Video processing and computer vision
- numpy: Mathematical operations for image processing  
- retina-face: AI-powered face detection
- mediapipe: Google's pose estimation for skeleton detection
