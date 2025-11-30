import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import subprocess
import sys
import os
import threading
from pathlib import Path
import glob
# PIL is imported only when needed for blur preview
# Remove heavy imports from startup - import only when needed:
# import cv2
# from face_detection_combined import process_video

class FaceAnonymizationGUI:
    # Playback mode constants
    PLAYBACK_MODE_STEPS = "Frame by Frame"
    PLAYBACK_STEP_DELAY_MS = 500  # 0.5 seconds per frame in Steps mode
    
    def __init__(self, root):
        self.root = root
        self.root.title("Face Anonymization Tool")
        self.root.geometry("800x600")
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create tabs
        self.setup_tab()
        self.anonymization_tab()
        self.manual_tab()
        
        # Check dependencies and venv after GUI is loaded
        self.root.after(100, self.check_dependencies_async)
        self.root.after(100, self.check_venv)
        
        # Try to import PIL after GUI is loaded (for blur preview)
        # If it fails, blur preview just won't work but GUI will still function
        self.root.after(100, self.try_import_pil)
    
    def try_import_pil(self):
        """Try to import PIL for blur preview functionality"""
        try:
            from PIL import Image, ImageTk
            # Store in globals for use by preview functions
            globals()['Image'] = Image
            globals()['ImageTk'] = ImageTk
        except ImportError:
            # PIL not installed - blur preview won't work but that's okay
            pass
    
    def create_scrollable_frame(self, parent):
        """Helper method to create a scrollable frame with mousewheel support
        
        Args:
            parent: The parent widget (usually a tab frame)
            
        Returns:
            tuple: (canvas, scrollable_frame, scrollbar) - Use scrollable_frame to add widgets
        """
        # Create canvas and scrollbar
        canvas = tk.Canvas(parent)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        # Configure scrollable frame
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        # Create window in canvas
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mousewheel for scrolling directly to the scrollable frame
        def on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        
        # Bind to the scrollable frame so it works when hovering over content
        scrollable_frame.bind("<MouseWheel>", on_mousewheel)
        # Also bind to canvas itself for areas without widgets
        canvas.bind("<MouseWheel>", on_mousewheel)
        
        return canvas, scrollable_frame, scrollbar
        
    def setup_tab(self):
        """Tab 1: Setup & Installation"""
        tab_container = ttk.Frame(self.notebook)
        self.notebook.add(tab_container, text="Setup & Installation")
        
        # Create scrollable frame
        _, self.setup_frame, _ = self.create_scrollable_frame(tab_container)
        
        # Title
        title_label = ttk.Label(self.setup_frame, text="Setup & Installation", 
                               font=('Arial', 16, 'bold'))
        title_label.pack(pady=20)
        
        # Virtual Environment section
        venv_frame = ttk.LabelFrame(self.setup_frame, text="1. Virtual Environment", padding=10)
        venv_frame.pack(fill='x', padx=20, pady=10)
        
        ttk.Label(venv_frame, text="Recommended: Use a virtual environment named 'face_anon_venv'", 
                 font=('Arial', 9, 'italic'), foreground='gray').pack(anchor='w', pady=(0, 10))
        
        venv_status_frame = ttk.Frame(venv_frame)
        venv_status_frame.pack(fill='x', pady=5)
        
        ttk.Label(venv_status_frame, text="Virtual Environment:", width=20).pack(side='left')
        self.venv_status_label = ttk.Label(venv_status_frame, text="Checking...", foreground='orange')
        self.venv_status_label.pack(side='left', padx=10)
        
        venv_buttons_frame = ttk.Frame(venv_frame)
        venv_buttons_frame.pack(pady=5)
        
        self.create_venv_btn = ttk.Button(venv_buttons_frame, text="Create Virtual Environment", 
                                         command=self.create_venv, state='disabled')
        self.create_venv_btn.pack(side='left', padx=5)
        
        ttk.Button(venv_buttons_frame, text="Refresh Check", 
                  command=self.check_venv).pack(side='left', padx=5)
        
        # Dependency Installation section
        deps_frame = ttk.LabelFrame(self.setup_frame, text="2. Package Installation", padding=10)
        deps_frame.pack(fill='x', padx=20, pady=10)
        
        ttk.Label(deps_frame, text="Install required Python packages (from requirements.txt):", 
                 font=('Arial', 9, 'italic'), foreground='gray').pack(anchor='w', pady=(0, 10))
        
        self.deps_status = {}
        # Read dependencies from requirements file
        self.dependencies_list = self.read_requirements_file()
        
        for dep in self.dependencies_list:
            frame = ttk.Frame(deps_frame)
            frame.pack(fill='x', pady=2)
            
            ttk.Label(frame, text=f"{dep}:", width=25).pack(side='left')
            status_label = ttk.Label(frame, text="Checking...", foreground='orange')
            status_label.pack(side='left', padx=10)
            self.deps_status[dep] = status_label
        
        # Install button
        install_btn = ttk.Button(deps_frame, text="Install All Dependencies", 
                                command=self.install_dependencies)
        install_btn.pack(pady=10)
        
        # System Verification section
        system_frame = ttk.LabelFrame(self.setup_frame, text="3. System Verification", padding=10)
        system_frame.pack(fill='x', padx=20, pady=10)
        
        ttk.Label(system_frame, text="Verify that all components are working correctly:", 
                 font=('Arial', 9, 'italic'), foreground='gray').pack(anchor='w', pady=(0, 10))
        
        # System check items
        self.system_checks = {}
        check_items = [
            ('imports', 'Package Imports'),
            ('opencv', 'OpenCV Functionality'),
            ('face_detection', 'Face Detection Models'),
            ('video_codecs', 'Video Codec Support'),
            ('gpu', 'GPU Availability (Optional)')
        ]
        
        for check_id, check_name in check_items:
            frame = ttk.Frame(system_frame)
            frame.pack(fill='x', pady=2)
            
            ttk.Label(frame, text=f"{check_name}:", width=25).pack(side='left')
            status_label = ttk.Label(frame, text="Not checked", foreground='gray')
            status_label.pack(side='left', padx=10)
            self.system_checks[check_id] = status_label
        
        check_btn = ttk.Button(system_frame, text="Run System Verification", 
                             command=self.run_system_verification)
        check_btn.pack(pady=10)
        
        # Overall status
        self.overall_status_label = ttk.Label(system_frame, text="", font=('Arial', 10, 'bold'))
        self.overall_status_label.pack(pady=10)
        
        # Model download info section
        model_frame = ttk.LabelFrame(self.setup_frame, text="4. Model Information", padding=10)
        model_frame.pack(fill='x', padx=20, pady=10)
        
        ttk.Label(model_frame, text="ℹ️ MediaPipe models will be downloaded automatically on first use.", 
                 wraplength=700, justify='left').pack(anchor='w', pady=5)
        ttk.Label(model_frame, text="ℹ️ RetinaFace models will be downloaded automatically on first detection.", 
                 wraplength=700, justify='left').pack(anchor='w', pady=5)
        
    def anonymization_tab(self):
        """Tab 2: Automatic Anonymization - NO real-time progress, NO statistics, sequential only"""
        # Main tab frame
        tab_frame = ttk.Frame(self.notebook)
        self.notebook.add(tab_frame, text="Automatic Anonymization")
        
        # Create canvas and scrollbar for the entire tab
        self.main_canvas = tk.Canvas(tab_frame)
        scrollbar = ttk.Scrollbar(tab_frame, orient="vertical", command=self.main_canvas.yview)
        self.anonymization_frame = ttk.Frame(self.main_canvas)
        
        self.anonymization_frame.bind(
            "<Configure>",
            lambda e: self.main_canvas.configure(scrollregion=self.main_canvas.bbox("all"))
        )
        
        self.main_canvas.create_window((0, 0), window=self.anonymization_frame, anchor="nw")
        self.main_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.main_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mousewheel for scrolling - local binding to avoid conflicts with other tabs
        def _on_main_mousewheel(event):
            self.main_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
        # Bind to the anonymization frame so it works when hovering over content
        self.anonymization_frame.bind("<MouseWheel>", _on_main_mousewheel)
        # Also bind to canvas itself for areas without widgets
        self.main_canvas.bind("<MouseWheel>", _on_main_mousewheel)
        
        # Title
        title_label = ttk.Label(self.anonymization_frame, text="Automatic Anonymization", 
                               font=('Arial', 16, 'bold'))
        title_label.pack(pady=20)
        
        # Input selection with smart detection
        input_frame = ttk.LabelFrame(self.anonymization_frame, text="Input Selection", padding=10)
        input_frame.pack(fill='x', padx=20, pady=10)
        
        # Path display and select button
        self.input_path = tk.StringVar()
        ttk.Label(input_frame, text="Selected:").pack(anchor='w')
        
        path_frame = ttk.Frame(input_frame)
        path_frame.pack(fill='x', pady=5)
        
        self.path_entry = ttk.Entry(path_frame, textvariable=self.input_path, width=60, state='readonly')
        self.path_entry.pack(side='left', padx=(0, 5))
        
        self.select_btn = ttk.Button(path_frame, text="Browse", command=self.select_input)
        self.select_btn.pack(side='left')
        
        # Selection type indicator
        self.selection_type_label = ttk.Label(input_frame, text="", font=('Arial', 9, 'italic'))
        self.selection_type_label.pack(anchor='w', pady=(5, 0))
        
        # File list for folder selection with checkboxes
        self.file_list_frame = ttk.LabelFrame(self.anonymization_frame, text="Video Files Found", padding=10)
        self.file_list_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Instructions and controls
        instructions_frame = ttk.Frame(self.file_list_frame)
        instructions_frame.pack(fill='x', pady=(0, 5))
        
        ttk.Label(instructions_frame, text="💡 Select videos to process:", 
                 font=('Arial', 8), foreground='gray').pack(side='left')
        
        # Control buttons
        controls_frame = ttk.Frame(instructions_frame)
        controls_frame.pack(side='right')
        
        ttk.Button(controls_frame, text="Select All", command=self.select_all_files).pack(side='left', padx=(0, 5))
        ttk.Button(controls_frame, text="Select None", command=self.select_none_files).pack(side='left')
        
        # Scrollable frame for checkboxes
        canvas_frame = ttk.Frame(self.file_list_frame)
        canvas_frame.pack(fill='both', expand=True)
        
        # Create canvas and scrollbar
        self.file_canvas = tk.Canvas(canvas_frame, height=150)
        scrollbar = ttk.Scrollbar(canvas_frame, orient='vertical', command=self.file_canvas.yview)
        self.scrollable_frame = ttk.Frame(self.file_canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.file_canvas.configure(scrollregion=self.file_canvas.bbox("all"))
        )
        
        self.file_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.file_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.file_canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Bind mousewheel to file list - independent scrolling with local binding
        def _on_file_mousewheel(event):
            self.file_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
        # Bind to file canvas and its scrollable frame - local bindings work automatically
        self.file_canvas.bind("<MouseWheel>", _on_file_mousewheel)
        self.scrollable_frame.bind("<MouseWheel>", _on_file_mousewheel)
        
        # Selection info
        self.selection_info_label = ttk.Label(self.file_list_frame, text="", font=('Arial', 9))
        self.selection_info_label.pack(anchor='w', pady=(5, 0))
        
        # Settings panel - SIMPLE dropdown only
        settings_frame = ttk.LabelFrame(self.anonymization_frame, text="Settings", padding=10)
        settings_frame.pack(fill='x', padx=20, pady=10)
        
        settings_grid = ttk.Frame(settings_frame)
        settings_grid.pack(fill='x')
        
        ttk.Label(settings_grid, text="Anonymization Method:").grid(row=0, column=0, sticky='w', padx=(0, 10))
        self.anonymization_method = tk.StringVar(value="Black Rectangle")
        method_combo = ttk.Combobox(settings_grid, textvariable=self.anonymization_method,
                                   values=["Black Rectangle", "Blur"],
                                   state="readonly", width=20)
        method_combo.grid(row=0, column=1, sticky='w')
        method_combo.bind('<<ComboboxSelected>>', self.on_anon_method_change)
        
        # Blur strength slider (only visible when Blur is selected)
        self.blur_frame = ttk.Frame(settings_grid)
        self.blur_frame.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(10, 0))
        self.blur_frame.grid_remove()  # Hidden by default
        
        blur_control_frame = ttk.Frame(self.blur_frame)
        blur_control_frame.pack(fill='x')
        
        ttk.Label(blur_control_frame, text="Blur Strength:").pack(side='left', padx=(0, 10))
        
        # Blur slider with labels
        blur_slider_frame = ttk.Frame(blur_control_frame)
        blur_slider_frame.pack(side='left', fill='x', expand=True)
        
        ttk.Label(blur_slider_frame, text="Low").pack(side='left', padx=2)
        self.blur_strength = tk.IntVar(value=15)
        self.blur_slider = ttk.Scale(blur_slider_frame, from_=1, to=99, orient='horizontal',
                                     variable=self.blur_strength, command=self.update_blur_preview)
        self.blur_slider.pack(side='left', fill='x', expand=True, padx=5)
        ttk.Label(blur_slider_frame, text="High").pack(side='left', padx=2)
        
        # Blur value display
        self.blur_value_label = ttk.Label(blur_control_frame, text="15", width=3)
        self.blur_value_label.pack(side='left', padx=(5, 0))
        
        # Blur preview
        blur_preview_frame = ttk.Frame(self.blur_frame)
        blur_preview_frame.pack(pady=(10, 0))
        
        ttk.Label(blur_preview_frame, text="Preview:").pack(side='left', padx=(0, 10))
        
        self.blur_preview_canvas = tk.Canvas(blur_preview_frame, width=100, height=100, bg='white')
        self.blur_preview_canvas.pack(side='left')
        
        # Initialize preview after widget is created
        self.root.after(100, self.update_blur_preview)
        
        # Output folder selection
        ttk.Label(settings_grid, text="Output Folder:").grid(row=2, column=0, sticky='w', padx=(0, 10), pady=(10, 0))
        self.output_path = tk.StringVar()
        output_frame = ttk.Frame(settings_grid)
        output_frame.grid(row=2, column=1, sticky='w', pady=(10, 0))
        
        self.output_entry = ttk.Entry(output_frame, textvariable=self.output_path, width=40, state='readonly')
        self.output_entry.pack(side='left', padx=(0, 5))
        ttk.Button(output_frame, text="Browse", command=self.select_output).pack(side='left')
        
        # Process button
        process_btn = ttk.Button(self.anonymization_frame, text="Start Processing", 
                               command=self.start_processing, style='Accent.TButton')
        process_btn.pack(pady=20)
        
        # Simple progress - NO real-time updates
        self.progress_label = ttk.Label(self.anonymization_frame, text="Ready to process", 
                                      font=('Arial', 10))
        self.progress_label.pack(pady=10)
        
        # Initialize selection type and file tracking
        self.selection_type = None  # Will be 'file' or 'folder'
        self.folder_video_files = []  # Store full paths of videos in folder
        self.file_checkboxes = []  # Store checkbox variables
        
    def manual_tab(self):
        """Tab 3: Manual Tracker Management - Full video controls, live anonymization, manual save"""
        tab_container = ttk.Frame(self.notebook)
        self.notebook.add(tab_container, text="Manual Tracker Management")
        
        # Create scrollable frame
        _, self.manual_frame, _ = self.create_scrollable_frame(tab_container)
        
        # Initialize video player state variables
        self.video_cap = None
        self.current_frame_number = 0
        self.total_frames = 0
        self.is_playing = False
        self.video_fps = 30
        self.playback_speed = 1.0
        self.current_frame_image = None
        self.updating_timeline = False  # Flag to prevent recursion
        self.last_manual_video_dir = os.path.dirname(os.path.abspath(__file__))  # Remember last directory
        
        # Title
        title_label = ttk.Label(self.manual_frame, text="Manual Anonymization", 
                               font=('Arial', 14, 'bold'))
        title_label.pack(pady=10)
        
        # Video selection section
        video_frame = ttk.LabelFrame(self.manual_frame, text="Video Selection", padding=10)
        video_frame.pack(fill='x', padx=20, pady=5)
        
        self.manual_video_path = tk.StringVar()
        video_path_frame = ttk.Frame(video_frame)
        video_path_frame.pack(fill='x', pady=5)
        
        ttk.Entry(video_path_frame, textvariable=self.manual_video_path, width=60).pack(side='left', padx=(0, 5), fill='x', expand=True)
        ttk.Button(video_path_frame, text="Browse", command=self.browse_video).pack(side='left')
        
        # Video info label
        self.video_info_label = ttk.Label(video_frame, text="No video loaded", foreground='gray')
        self.video_info_label.pack(anchor='w', pady=5)
        
        # Video display canvas
        canvas_frame = ttk.LabelFrame(self.manual_frame, text="Video Display", padding=10)
        canvas_frame.pack(fill='both', expand=True, padx=20, pady=5)
        
        self.video_canvas = tk.Canvas(canvas_frame, width=640, height=480, bg='black')
        self.video_canvas.pack(fill='both', expand=True)
        
        # Playback controls
        controls_frame = ttk.LabelFrame(self.manual_frame, text="Playback Controls", padding=10)
        controls_frame.pack(fill='x', padx=20, pady=5)
        
        # Playback buttons
        buttons_frame = ttk.Frame(controls_frame)
        buttons_frame.pack(pady=5)
        
        ttk.Button(buttons_frame, text="⏮️ First", command=self.first_frame, width=8).pack(side='left', padx=2)
        ttk.Button(buttons_frame, text="◀️ Prev", command=self.prev_frame, width=8).pack(side='left', padx=2)
        self.play_button = ttk.Button(buttons_frame, text="▶️ Play", command=self.play_pause, width=8)
        self.play_button.pack(side='left', padx=2)
        ttk.Button(buttons_frame, text="⏹️ Stop", command=self.stop_video, width=8).pack(side='left', padx=2)
        ttk.Button(buttons_frame, text="Next ▶️", command=self.next_frame, width=8).pack(side='left', padx=2)
        ttk.Button(buttons_frame, text="Last ⏭️", command=self.last_frame, width=8).pack(side='left', padx=2)
        
        # Frame counter and timeline
        timeline_frame = ttk.Frame(controls_frame)
        timeline_frame.pack(fill='x', pady=5)
        
        self.frame_counter_label = ttk.Label(timeline_frame, text="Frame: 0 / 0")
        self.frame_counter_label.pack(side='left', padx=5)
        
        # Timeline slider
        self.timeline_slider = ttk.Scale(timeline_frame, from_=0, to=100, orient='horizontal', 
                                         command=self.on_timeline_change)
        self.timeline_slider.pack(side='left', fill='x', expand=True, padx=5)
        
        # Playback speed control
        speed_frame = ttk.Frame(controls_frame)
        speed_frame.pack(pady=5)
        
        ttk.Label(speed_frame, text="Speed:").pack(side='left', padx=5)
        self.speed_var = tk.StringVar(value="1.0x")
        speed_combo = ttk.Combobox(speed_frame, textvariable=self.speed_var, 
                                   values=["0.25x", "0.5x", "1.0x", "2.0x", self.PLAYBACK_MODE_STEPS], 
                                   width=12, state='readonly')
        speed_combo.pack(side='left', padx=5)
        speed_combo.bind('<<ComboboxSelected>>', self.on_speed_change)
        
        # Tracker tools
        tracker_frame = ttk.LabelFrame(self.manual_frame, text="Tracker Tools", padding=10)
        tracker_frame.pack(fill='x', padx=20, pady=5)
        
        # Initialize tracker state variables
        self.trackers = {}  # Dictionary to store all trackers
        self.next_tracker_id = 1
        self.selected_tracker_id = None
        self.drawing_mode = False
        self.draw_start_pos = None
        self.temp_rect = None
        self.tracking_active = False
        
        # Tracker action buttons
        action_buttons = ttk.Frame(tracker_frame)
        action_buttons.pack(pady=5)
        
        self.add_tracker_btn = ttk.Button(action_buttons, text="Add Tracker", command=self.start_add_tracker)
        self.add_tracker_btn.pack(side='left', padx=2)
        
        self.track_forward_btn = ttk.Button(action_buttons, text="Track Forward", command=self.track_forward, state='disabled')
        self.track_forward_btn.pack(side='left', padx=2)
        
        self.stop_tracking_btn = ttk.Button(action_buttons, text="Stop Tracking", command=self.stop_tracking, state='disabled')
        self.stop_tracking_btn.pack(side='left', padx=2)
        
        # Selected tracker info and delete options
        selected_frame = ttk.Frame(tracker_frame)
        selected_frame.pack(pady=5, fill='x')
        
        self.selected_tracker_label = ttk.Label(selected_frame, text="Selected: None", foreground='gray')
        self.selected_tracker_label.pack(side='left', padx=5)
        
        self.delete_forward_btn = ttk.Button(selected_frame, text="Delete From Here Forward", 
                                            command=self.delete_tracker_forward, state='disabled')
        self.delete_forward_btn.pack(side='left', padx=2)
        
        self.delete_all_btn = ttk.Button(selected_frame, text="Delete Entire Tracker", 
                                        command=self.delete_tracker_all, state='disabled')
        self.delete_all_btn.pack(side='left', padx=2)
        
        # Anonymization method selection
        anon_frame = ttk.Frame(tracker_frame)
        anon_frame.pack(pady=5, fill='x')
        
        ttk.Label(anon_frame, text="Anonymization Method:").pack(side='left', padx=5)
        
        self.manual_anon_method = tk.StringVar(value='black_rectangle')
        ttk.Radiobutton(anon_frame, text="Black Rectangle", variable=self.manual_anon_method, 
                       value='black_rectangle', command=self.on_manual_anon_change).pack(side='left', padx=2)
        ttk.Radiobutton(anon_frame, text="Blur", variable=self.manual_anon_method, 
                       value='gaussian_blur', command=self.on_manual_anon_change).pack(side='left', padx=2)
        ttk.Radiobutton(anon_frame, text="Frame Only", variable=self.manual_anon_method, 
                       value='frame_only', command=self.on_manual_anon_change).pack(side='left', padx=2)
        
        # Blur strength slider for manual tab (only visible when Gaussian Blur is selected)
        self.manual_blur_frame = ttk.Frame(tracker_frame)
        self.manual_blur_frame.pack(pady=5, fill='x')
        self.manual_blur_frame.pack_forget()  # Hidden by default
        
        manual_blur_control_frame = ttk.Frame(self.manual_blur_frame)
        manual_blur_control_frame.pack(fill='x')
        
        ttk.Label(manual_blur_control_frame, text="Blur Strength:").pack(side='left', padx=(5, 10))
        
        # Blur slider with labels
        manual_blur_slider_frame = ttk.Frame(manual_blur_control_frame)
        manual_blur_slider_frame.pack(side='left', fill='x', expand=True)
        
        ttk.Label(manual_blur_slider_frame, text="Low").pack(side='left', padx=2)
        self.manual_blur_strength = tk.IntVar(value=15)
        self.manual_blur_slider = ttk.Scale(manual_blur_slider_frame, from_=1, to=99, orient='horizontal',
                                            variable=self.manual_blur_strength, command=self.update_manual_blur_preview)
        self.manual_blur_slider.pack(side='left', fill='x', expand=True, padx=5)
        ttk.Label(manual_blur_slider_frame, text="High").pack(side='left', padx=2)
        
        # Blur value display
        self.manual_blur_value_label = ttk.Label(manual_blur_control_frame, text="15", width=3)
        self.manual_blur_value_label.pack(side='left', padx=(5, 0))
        
        # Blur preview for manual tab
        manual_blur_preview_frame = ttk.Frame(self.manual_blur_frame)
        manual_blur_preview_frame.pack(pady=(10, 0))
        
        ttk.Label(manual_blur_preview_frame, text="Preview:").pack(side='left', padx=(0, 10))
        
        self.manual_blur_preview_canvas = tk.Canvas(manual_blur_preview_frame, width=100, height=100, bg='white')
        self.manual_blur_preview_canvas.pack(side='left')
        
        # Initialize preview after widget is created
        self.root.after(100, self.update_manual_blur_preview)
        
        # Active trackers count and save button
        save_frame = ttk.Frame(tracker_frame)
        save_frame.pack(pady=5, fill='x')
        
        self.active_trackers_label = ttk.Label(save_frame, text="Active Trackers: 0")
        self.active_trackers_label.pack(side='left', padx=5)
        
        self.save_video_btn = ttk.Button(save_frame, text="Save Video", command=self.save_video_with_trackers, state='disabled')
        self.save_video_btn.pack(side='left', padx=5)
        
        self.save_status_label = ttk.Label(save_frame, text="", foreground='gray')
        self.save_status_label.pack(side='left', padx=5)
        
        # Keyboard bindings
        self.root.bind('<Left>', lambda e: self.prev_frame())
        self.root.bind('<Right>', lambda e: self.next_frame())
        self.root.bind('<space>', lambda e: self.play_pause())
        self.root.bind('<Delete>', lambda e: self.delete_tracker_forward() if self.selected_tracker_id else None)
        
    # Helper function for anonymization method conversion
    def convert_method_to_internal(self, display_value):
        """Convert user-friendly display value to internal value"""
        method_map = {
            "Black Rectangle": "black_rectangle",
            "Blur": "gaussian_blur"
        }
        return method_map.get(display_value, "black_rectangle")  # Default to black_rectangle
    
    # Blur preview and method change handlers
    def on_anon_method_change(self, event=None):
        """Show/hide blur strength slider based on selected anonymization method"""
        if self.anonymization_method.get() == "Blur":
            self.blur_frame.grid()
        else:
            self.blur_frame.grid_remove()
    
    def create_blurred_smiley_image(self, blur_strength):
        """Create a blurred smiley face image with the specified blur strength
        
        Args:
            blur_strength: IntVar containing the blur kernel size
            
        Returns:
            PIL ImageTk.PhotoImage of the blurred smiley, or None if imports fail
        """
        try:
            import cv2
            import numpy as np
            from PIL import Image, ImageTk
        except ImportError:
            return None
        
        # Create a 100x100 image with a smiley face
        img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        
        # Draw smiley face
        cv2.circle(img, (50, 50), 40, (0, 255, 255), -1)  # Face (yellow)
        cv2.circle(img, (35, 40), 5, (0, 0, 0), -1)  # Left eye
        cv2.circle(img, (65, 40), 5, (0, 0, 0), -1)  # Right eye
        cv2.ellipse(img, (50, 60), (20, 10), 0, 0, 180, (0, 0, 0), 2)  # Smile
        
        # Apply blur
        blur_val = int(float(blur_strength.get()))
        if blur_val % 2 == 0:
            blur_val += 1
        blurred = cv2.GaussianBlur(img, (blur_val, blur_val), 0)
        
        # Convert to PIL Image
        img_rgb = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        return ImageTk.PhotoImage(pil_img)
    
    def update_blur_preview(self, value=None):
        """Update the blur preview when slider changes"""
        # Update the value label
        blur_val = int(float(self.blur_strength.get()))
        # Ensure blur value is odd
        if blur_val % 2 == 0:
            blur_val += 1
        self.blur_value_label.config(text=str(blur_val))
        
        # Create and update the smiley preview
        photo = self.create_blurred_smiley_image(self.blur_strength)
        if photo:
            self.blur_preview_canvas.delete("all")
            self.blur_preview_canvas.create_image(50, 50, image=photo)
            self.blur_preview_canvas.image = photo  # Keep a reference
    
    def on_manual_anon_change(self):
        """Show/hide blur strength slider based on selected anonymization method"""
        if self.manual_anon_method.get() == 'gaussian_blur':
            self.manual_blur_frame.pack(pady=5, fill='x')
        else:
            self.manual_blur_frame.pack_forget()
        self.update_frame_display()
    
    def update_manual_blur_preview(self, value=None):
        """Update the manual blur preview when slider changes"""
        # Update the value label
        blur_val = int(float(self.manual_blur_strength.get()))
        # Ensure blur value is odd
        if blur_val % 2 == 0:
            blur_val += 1
        self.manual_blur_value_label.config(text=str(blur_val))
        
        # Create and update the smiley preview
        photo = self.create_blurred_smiley_image(self.manual_blur_strength)
        if photo:
            self.manual_blur_preview_canvas.delete("all")
            self.manual_blur_preview_canvas.create_image(50, 50, image=photo)
            self.manual_blur_preview_canvas.image = photo  # Keep a reference
        
        # Update the frame display if video is loaded
        if self.video_cap is not None:
            self.update_frame_display()
    
    # File selection function
    def select_input(self):
        """Select video files - supports multiple file selection with Ctrl+Click"""
        filetypes = [
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
            ("MP4 files", "*.mp4"),
            ("AVI files", "*.avi"),
            ("MOV files", "*.mov"),
            ("All files", "*.*")
        ]
        
        filenames = filedialog.askopenfilenames(
            title="Select Video Files (Ctrl+Click for multiple)",
            filetypes=filetypes,
            initialdir=os.path.dirname(os.path.abspath(__file__))
        )
        
        if filenames:
            # User selected one or more files
            if len(filenames) == 1:
                self.selection_type = "file"
                self.input_path.set(filenames[0])
                self.selection_type_label.config(text="📁 Single video file selected", foreground='blue')
            else:
                self.selection_type = "multiple_files"
                # Show the folder containing the files
                folder_path = os.path.dirname(filenames[0])
                self.input_path.set(folder_path)
                self.selection_type_label.config(text=f"📁 {len(filenames)} video files selected", foreground='blue')
            
            # Clear existing checkboxes and create new ones for selected files
            self.clear_file_selection()
            self.create_file_checkboxes(filenames)
    
    def select_output(self):
        """Select output folder"""
        folder_path = filedialog.askdirectory(
            title="Select Output Folder",
            initialdir=os.path.dirname(os.path.abspath(__file__))  # Start in script directory
        )
        
        if folder_path:
            self.output_path.set(folder_path)
    
    def clear_file_selection(self):
        """Clear existing file checkboxes"""
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        self.file_checkboxes = []
        self.folder_video_files = []
    
    def create_file_checkboxes(self, file_paths):
        """Create checkboxes for specific file paths"""
        self.folder_video_files = file_paths
        
        for file_path in file_paths:
            filename = os.path.basename(file_path)
            var = tk.BooleanVar(value=True)  # All selected by default
            checkbox = ttk.Checkbutton(
                self.scrollable_frame, 
                text=filename, 
                variable=var,
                command=self.update_selection_info
            )
            checkbox.pack(anchor='w', padx=5, pady=2)
            self.file_checkboxes.append(var)
        
        self.update_selection_info()
    
    def scan_folder_for_videos(self, folder_path):
        """Scan folder for video files (non-recursive) and populate checkboxes"""
        # Clear existing checkboxes
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        self.file_checkboxes = []
        self.folder_video_files = []
        
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
        
        try:
            # Non-recursive scan - only files in the selected folder
            for file in os.listdir(folder_path):
                file_path = os.path.join(folder_path, file)
                if os.path.isfile(file_path) and any(file.lower().endswith(ext) for ext in video_extensions):
                    self.folder_video_files.append(file_path)
            
            # Sort files for consistent display
            self.folder_video_files.sort()
            
            if self.folder_video_files:
                for video_file in self.folder_video_files:
                    # Create checkbox for each video file
                    filename = os.path.basename(video_file)
                    var = tk.BooleanVar(value=True)  # All selected by default
                    checkbox = ttk.Checkbutton(
                        self.scrollable_frame, 
                        text=filename, 
                        variable=var,
                        command=self.update_selection_info
                    )
                    checkbox.pack(anchor='w', padx=5, pady=2)
                    self.file_checkboxes.append(var)
                
                self.update_selection_info()
                self.progress_label.config(text=f"Found {len(self.folder_video_files)} video file(s) in folder")
            else:
                ttk.Label(self.scrollable_frame, text="No video files found in this folder").pack(anchor='w', padx=5)
                self.progress_label.config(text="No video files found")
                self.selection_info_label.config(text="")
                
        except Exception as e:
            messagebox.showerror("Error", f"Error scanning folder: {str(e)}")
            ttk.Label(self.scrollable_frame, text="Error scanning folder").pack(anchor='w', padx=5)
    
    def select_all_files(self):
        """Select all files (checkbox method)"""
        for checkbox_var in self.file_checkboxes:
            checkbox_var.set(True)
        self.update_selection_info()
    
    def select_none_files(self):
        """Deselect all files (checkbox method)"""
        for checkbox_var in self.file_checkboxes:
            checkbox_var.set(False)
        self.update_selection_info()
    
    def update_selection_info(self):
        """Update the selection info label"""
        if not hasattr(self, 'folder_video_files') or not self.folder_video_files:
            self.selection_info_label.config(text="")
            return
        
        try:
            selected_count = sum(1 for var in self.file_checkboxes if var.get())
            total_files = len(self.folder_video_files)
            
            if selected_count == 0:
                self.selection_info_label.config(text="⚠️ No files selected", foreground='red')
            elif selected_count == total_files:
                self.selection_info_label.config(text=f"✅ All {total_files} files selected", foreground='green')
            else:
                self.selection_info_label.config(text=f"📁 {selected_count} of {total_files} files selected", foreground='blue')
                
        except Exception as e:
            print(f"Debug error: {e}")
    
    
    def start_processing(self):
        """Start processing - NO real-time progress, sequential only"""
        if not self.input_path.get():
            messagebox.showwarning("Warning", "Please select input file or folder")
            return
        
        if not self.output_path.get():
            messagebox.showwarning("Warning", "Please select output folder")
            return
        
        # Validate output folder exists
        output_dir = self.output_path.get()
        if not os.path.exists(output_dir):
            messagebox.showerror("Error", f"Output folder does not exist: {output_dir}")
            return
        
        # Check if we have files and no files selected
        if self.selection_type in ["folder", "multiple_files"]:
            selected_count = sum(1 for var in self.file_checkboxes if var.get())
            if selected_count == 0:
                messagebox.showwarning("Warning", "Please select at least one video file to process")
                return
        
        # Get anonymization method and convert to internal value
        method_display = self.anonymization_method.get()
        anonymization_method = self.convert_method_to_internal(method_display)
        
        # Process in separate thread to avoid GUI freezing
        self.progress_label.config(text="Processing...")
        self.root.config(cursor="wait")
        
        # Disable process button during processing
        for widget in self.anonymization_frame.winfo_children():
            if isinstance(widget, ttk.Button) and "Start Processing" in widget.cget("text"):
                widget.config(state="disabled")
        
        # Start processing thread
        thread = threading.Thread(target=self.process_videos_thread, 
                                args=(anonymization_method, output_dir))
        thread.daemon = True
        thread.start()
    
    def process_videos_thread(self, anonymization_method, output_dir):
        """Process videos in separate thread"""
        try:
            if self.selection_type == "file":
                # Single file processing
                input_file = self.input_path.get()
                self.process_single_video(input_file, anonymization_method, output_dir)
            elif self.selection_type in ["folder", "multiple_files"]:
                # Folder or multiple files processing - sequential only
                self.process_selected_videos(anonymization_method, output_dir)
            else:
                raise ValueError("No valid selection type")
            
            # Update GUI on main thread
            self.root.after(0, self.processing_complete)
            
        except Exception as e:
            self.root.after(0, lambda: self.processing_error(str(e)))
    
    def process_single_video(self, video_path, anonymization_method, output_dir):
        """Process a single video file"""
        try:
            # Import face detection module
            import face_detection_combined as fdc
            import tempfile
            
            # Set anonymization method in the module
            fdc.ANONYMIZATION_METHOD = anonymization_method
            
            # Set blur strength if using Gaussian blur
            if anonymization_method == 'gaussian_blur':
                blur_val = int(float(self.blur_strength.get()))
                if blur_val % 2 == 0:
                    blur_val += 1
                fdc.GAUSSIAN_BLUR_KERNEL_SIZE = blur_val
            
            # Create a temporary log file (required by process_video but we don't need it)
            temp_log = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
            log_file = temp_log.name
            temp_log.close()
            
            # Get video filename and create output directory structure
            video_filename = os.path.basename(video_path)
            input_dir = os.path.dirname(video_path)
            
            # Process the video using existing logic
            fdc.process_video(video_filename, 1, input_dir, output_dir, log_file)
            
            # Clean up temporary log file
            try:
                os.remove(log_file)
            except:
                pass
            
            self.root.after(0, lambda: self.progress_label.config(
                text=f"Processed: {os.path.basename(video_path)}"))
                
        except Exception as e:
            self.root.after(0, lambda: self.processing_error(f"Error processing {os.path.basename(video_path)}: {str(e)}"))
    
    def process_selected_videos(self, anonymization_method, output_dir):
        """Process selected videos sequentially - one at a time"""
        try:
            # Import face detection module
            import face_detection_combined as fdc
            import tempfile
            
            # Set anonymization method in the module
            fdc.ANONYMIZATION_METHOD = anonymization_method
            
            # Set blur strength if using Gaussian blur
            if anonymization_method == 'gaussian_blur':
                blur_val = int(float(self.blur_strength.get()))
                if blur_val % 2 == 0:
                    blur_val += 1
                fdc.GAUSSIAN_BLUR_KERNEL_SIZE = blur_val
            
            # Get selected video files based on checkboxes
            selected_video_files = []
            for i, checkbox_var in enumerate(self.file_checkboxes):
                if checkbox_var.get():  # If checkbox is checked
                    selected_video_files.append(self.folder_video_files[i])
            
            if not selected_video_files:
                self.root.after(0, lambda: self.processing_error("No files selected for processing"))
                return
            
            # Process each selected video sequentially (one at a time)
            for i, video_path in enumerate(selected_video_files, 1):
                self.root.after(0, lambda v=video_path, idx=i, total=len(selected_video_files): 
                              self.progress_label.config(
                                  text=f"Processing {idx}/{total}: {os.path.basename(v)}"))
                
                # Create a temporary log file (required by process_video but we don't need it)
                temp_log = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
                log_file = temp_log.name
                temp_log.close()
                
                # Get video filename and input directory
                video_filename = os.path.basename(video_path)
                input_dir = os.path.dirname(video_path)
                
                # Process the video using existing logic
                fdc.process_video(video_filename, i, input_dir, output_dir, log_file)
                
                # Clean up temporary log file
                try:
                    os.remove(log_file)
                except:
                    pass
                
        except Exception as e:
            self.root.after(0, lambda: self.processing_error(f"Error processing videos: {str(e)}"))
    
    def processing_complete(self):
        """Called when processing is complete"""
        self.progress_label.config(text="Processing completed successfully!")
        self.root.config(cursor="")
        
        # Re-enable process button
        for widget in self.anonymization_frame.winfo_children():
            if isinstance(widget, ttk.Button) and "Start Processing" in widget.cget("text"):
                widget.config(state="normal")
        
        messagebox.showinfo("Success", "Video processing completed!")
    
    def processing_error(self, error_msg):
        """Called when processing encounters an error"""
        self.progress_label.config(text=f"Error: {error_msg}")
        self.root.config(cursor="")
        
        # Re-enable process button
        for widget in self.anonymization_frame.winfo_children():
            if isinstance(widget, ttk.Button) and "Start Processing" in widget.cget("text"):
                widget.config(state="normal")
        
        messagebox.showerror("Error", f"Processing failed: {error_msg}")
    
    def check_dependencies_async(self):
        """Check dependencies asynchronously after GUI loads - reads from requirements file"""
        def check_deps():
            # Map package names to their import names
            import_mapping = {
                'opencv-contrib-python': 'cv2',
                'numpy': 'numpy',
                'retina-face': 'retinaface',
                'mediapipe': 'mediapipe',
                'pillow': 'PIL'
            }
            
            # Read requirements file
            requirements_file = os.path.join(os.path.dirname(__file__), 'requirements.txt')
            
            # Try to read from requirements file, fallback to hardcoded list
            packages_to_check = []
            try:
                with open(requirements_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        # Skip empty lines and comments
                        if line and not line.startswith('#'):
                            # Extract package name (before == or >=)
                            package = line.split('==')[0].split('>=')[0].strip()
                            if package in import_mapping:
                                packages_to_check.append((package, import_mapping[package]))
            except FileNotFoundError:
                # Fallback to hardcoded list if file not found
                packages_to_check = list(import_mapping.items())
            
            # Check each package
            for package_name, import_name in packages_to_check:
                try:
                    if import_name == 'cv2':
                        import cv2
                        status = "✓ Installed"
                        color = 'green'
                    elif import_name == 'numpy':
                        import numpy
                        status = "✓ Installed"
                        color = 'green'
                    elif import_name == 'retinaface':
                        from retinaface import RetinaFace
                        status = "✓ Installed"
                        color = 'green'
                    elif import_name == 'mediapipe':
                        import mediapipe as mp
                        # Verify needed components exist
                        mp.solutions.drawing_utils
                        mp.solutions.pose
                        status = "✓ Installed"
                        color = 'green'
                    elif import_name == 'PIL':
                        from PIL import Image, ImageTk
                        status = "✓ Installed"
                        color = 'green'
                    else:
                        # Generic import check
                        __import__(import_name)
                        status = "✓ Installed"
                        color = 'green'
                        
                except ImportError:
                    status = "✗ Not Found"
                    color = 'red'
                except Exception as e:
                    status = f"✗ Error"
                    color = 'red'
                
                # Update GUI on main thread (capture variables properly)
                self.root.after(0, lambda p=package_name, s=status, c=color: 
                              self.update_dependency_status(p, s, c))
        
        # Run in separate thread
        thread = threading.Thread(target=check_deps)
        thread.daemon = True
        thread.start()
    
    def update_dependency_status(self, package_name, status, color):
        """Update dependency status in GUI"""
        if package_name in self.deps_status:
            self.deps_status[package_name].config(text=status, foreground=color)
        
    # Helper function to read requirements file
    def read_requirements_file(self):
        """Read package names from requirements.txt"""
        requirements_file = os.path.join(os.path.dirname(__file__), 'requirements.txt')
        packages = []
        
        try:
            with open(requirements_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    # Skip empty lines and comments
                    if line and not line.startswith('#'):
                        # Extract package name (before == or >=)
                        package = line.split('==')[0].split('>=')[0].strip()
                        packages.append(package)
        except FileNotFoundError:
            # Fallback to hardcoded list if file not found
            packages = ['opencv-contrib-python', 'numpy', 'retina-face', 'mediapipe', 'pillow']
        
        return packages
    
    # Virtual Environment functions
    def check_venv(self):
        """Check if face_anon_venv exists"""
        # Show checking indicator
        self.venv_status_label.config(text="Checking...", foreground='orange')
        
        # Delay the actual check slightly so "Checking..." is visible
        def do_check():
            venv_path = os.path.join(os.path.dirname(__file__), 'face_anon_venv')
            abs_venv_path = os.path.abspath(venv_path)
            
            # Debug: Print paths for troubleshooting
            print(f"[DEBUG] Expected venv path: {abs_venv_path}")
            print(f"[DEBUG] Current sys.prefix: {os.path.abspath(sys.prefix)}")
            print(f"[DEBUG] Current sys.executable: {sys.executable}")
            
            if os.path.exists(venv_path):
                # Check if it's a valid venv
                if os.path.exists(os.path.join(venv_path, 'Scripts', 'python.exe')) or \
                   os.path.exists(os.path.join(venv_path, 'bin', 'python')):
                    
                    # Check if we're running in this venv
                    # sys.prefix points to the Python installation directory
                    current_venv = os.path.abspath(sys.prefix)
                    
                    # Check if current Python is running from this venv
                    # Compare absolute paths to handle different path formats
                    if current_venv == abs_venv_path or 'face_anon_venv' in current_venv.lower():
                        self.venv_status_label.config(text="✓ Active (Running in face_anon_venv)", foreground='green')
                        self.create_venv_btn.config(state='disabled')
                    else:
                        # Show current env for debugging
                        current_env_name = os.path.basename(current_venv)
                        self.venv_status_label.config(
                            text=f"⚠ Exists but not active (using: {current_env_name})", 
                            foreground='orange')
                        self.create_venv_btn.config(state='disabled')
                else:
                    self.venv_status_label.config(text="✗ Invalid venv folder", foreground='red')
                    self.create_venv_btn.config(state='normal')
            else:
                self.venv_status_label.config(text="✗ Not found", foreground='red')
                self.create_venv_btn.config(state='normal')
        
        # Schedule the check after 200ms so "Checking..." is visible
        self.root.after(200, do_check)
    
    def create_venv(self):
        """Create virtual environment"""
        venv_path = os.path.join(os.path.dirname(__file__), 'face_anon_venv')
        
        if os.path.exists(venv_path):
            if not messagebox.askyesno("Confirm", "face_anon_venv already exists. Delete and recreate?"):
                return
            import shutil
            shutil.rmtree(venv_path)
        
        self.venv_status_label.config(text="Creating...", foreground='orange')
        self.create_venv_btn.config(state='disabled')
        
        def create_venv_thread():
            try:
                import venv
                venv.create(venv_path, with_pip=True)
                self.root.after(0, lambda: self.venv_status_label.config(
                    text="✓ Created successfully", foreground='green'))
                
                # Ask user if they want to close the application now
                def ask_to_close():
                    result = messagebox.askyesno("Virtual Environment Created", 
                        f"Virtual environment created successfully at:\n{venv_path}\n\n"
                        "⚠️ IMPORTANT: To use it, you must:\n"
                        "1. Close this application\n"
                        "2. Activate the environment:\n"
                        "   Windows: face_anon_venv\\Scripts\\activate\n"
                        "   Linux/Mac: source face_anon_venv/bin/activate\n"
                        "3. Reopen this application\n\n"
                        "Close application now?",
                        icon='warning')
                    if result:
                        self.root.quit()
                
                self.root.after(0, ask_to_close)
            except Exception as e:
                self.root.after(0, lambda: self.venv_status_label.config(
                    text=f"✗ Error: {str(e)}", foreground='red'))
                self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to create venv:\n{str(e)}"))
            finally:
                self.root.after(0, lambda: self.create_venv_btn.config(state='normal'))
        
        thread = threading.Thread(target=create_venv_thread)
        thread.daemon = True
        thread.start()
    
    def install_dependencies(self):
        """Install all dependencies from requirements.txt"""
        requirements_file = os.path.join(os.path.dirname(__file__), 'requirements.txt')
        
        if not os.path.exists(requirements_file):
            messagebox.showerror("Error", f"Requirements file not found:\n{requirements_file}")
            return
        
        if messagebox.askyesno("Confirm Installation", 
                              "This will install all required packages from requirements.txt using pip.\n\n"
                              "This may take several minutes.\n\n"
                              "Continue?"):
            def install_thread():
                try:
                    import subprocess
                    
                    print("\n" + "="*80)
                    print("STARTING PACKAGE INSTALLATION")
                    print("="*80)
                    print(f"Requirements file: {requirements_file}")
                    print(f"Python executable: {sys.executable}")
                    print(f"Command: {sys.executable} -m pip install -r {requirements_file}")
                    print("="*80 + "\n")
                    
                    # Set all package statuses to "Installing..."
                    for pkg in self.dependencies_list:
                        if pkg in self.deps_status:
                            self.root.after(0, lambda p=pkg: self.deps_status[p].config(
                                text="Installing...", foreground='orange'))
                    
                    # Install from requirements file
                    self.root.after(0, lambda: messagebox.showinfo("Installing", 
                        "Installing packages from requirements.txt...\n\n"
                        "This may take a few minutes. Please wait.\n\n"
                        "Check the console/terminal for detailed progress."))
                    
                    result = subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', requirements_file],
                                          capture_output=True, text=True)
                    
                    # Print full output to console
                    print("\n" + "="*80)
                    print("INSTALLATION OUTPUT")
                    print("="*80)
                    print("STDOUT:")
                    print(result.stdout)
                    print("\nSTDERR:")
                    print(result.stderr)
                    print("\nRETURN CODE:", result.returncode)
                    print("="*80 + "\n")
                    
                    if result.returncode == 0:
                        print("✓ Installation completed successfully!")
                        # Re-check all dependencies after installation
                        self.root.after(0, self.check_dependencies_async)
                        self.root.after(0, lambda: messagebox.showinfo("Complete", 
                            "Installation complete!\n\nPlease restart the application."))
                    else:
                        print("✗ Installation failed!")
                        error_msg = result.stderr if result.stderr else "Unknown error"
                        # Show truncated error in dialog, full error is in console
                        self.root.after(0, lambda: messagebox.showerror("Error", 
                            f"Installation failed!\n\n"
                            f"Error (first 500 chars):\n{error_msg[:500]}\n\n"
                            f"See console/terminal for full error details."))
                    
                except Exception as e:
                    print(f"\n✗ Exception during installation: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    self.root.after(0, lambda: messagebox.showerror("Error", 
                        f"Installation failed:\n{str(e)}\n\n"
                        f"See console/terminal for full error details."))
            
            thread = threading.Thread(target=install_thread)
            thread.daemon = True
            thread.start()
    
    def run_system_verification(self):
        """Run comprehensive system verification"""
        def verify_thread():
            all_passed = True
            
            # 1. Check imports
            self.root.after(0, lambda: self.system_checks['imports'].config(
                text="Checking...", foreground='orange'))
            try:
                import cv2
                import numpy as np
                from retinaface import RetinaFace
                import mediapipe as mp
                from PIL import Image
                self.root.after(0, lambda: self.system_checks['imports'].config(
                    text="✓ Pass", foreground='green'))
            except Exception as e:
                self.root.after(0, lambda: self.system_checks['imports'].config(
                    text=f"✗ Fail: {str(e)[:30]}", foreground='red'))
                all_passed = False
            
            # 2. Check OpenCV functionality
            self.root.after(0, lambda: self.system_checks['opencv'].config(
                text="Checking...", foreground='orange'))
            try:
                import cv2
                import numpy as np
                # Test basic operations
                test_img = np.zeros((100, 100, 3), dtype=np.uint8)
                blurred = cv2.GaussianBlur(test_img, (5, 5), 0)
                self.root.after(0, lambda: self.system_checks['opencv'].config(
                    text="✓ Pass", foreground='green'))
            except Exception as e:
                self.root.after(0, lambda: self.system_checks['opencv'].config(
                    text=f"✗ Fail", foreground='red'))
                all_passed = False
            
            # 3. Check face detection models
            self.root.after(0, lambda: self.system_checks['face_detection'].config(
                text="Checking...", foreground='orange'))
            try:
                from retinaface import RetinaFace
                import mediapipe as mp
                # Just verify they can be instantiated
                mp_pose = mp.solutions.pose.Pose()
                mp_pose.close()
                self.root.after(0, lambda: self.system_checks['face_detection'].config(
                    text="✓ Pass", foreground='green'))
            except Exception as e:
                self.root.after(0, lambda: self.system_checks['face_detection'].config(
                    text=f"✗ Fail", foreground='red'))
                all_passed = False
            
            # 4. Check video codecs
            self.root.after(0, lambda: self.system_checks['video_codecs'].config(
                text="Checking...", foreground='orange'))
            try:
                import cv2
                # Check if video writer works
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                if fourcc != -1:
                    self.root.after(0, lambda: self.system_checks['video_codecs'].config(
                        text="✓ Pass", foreground='green'))
                else:
                    self.root.after(0, lambda: self.system_checks['video_codecs'].config(
                        text="⚠ Limited", foreground='orange'))
            except Exception as e:
                self.root.after(0, lambda: self.system_checks['video_codecs'].config(
                    text="⚠ Limited", foreground='orange'))
            
            # 5. Check GPU (optional)
            self.root.after(0, lambda: self.system_checks['gpu'].config(
                text="Checking...", foreground='orange'))
            try:
                import cv2
                gpu_count = cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2, 'cuda') else 0
                if gpu_count > 0:
                    self.root.after(0, lambda: self.system_checks['gpu'].config(
                        text=f"✓ Available ({gpu_count} device(s))", foreground='green'))
                else:
                    self.root.after(0, lambda: self.system_checks['gpu'].config(
                        text="○ Not available (CPU only)", foreground='gray'))
            except:
                self.root.after(0, lambda: self.system_checks['gpu'].config(
                    text="○ Not available (CPU only)", foreground='gray'))
            
            # Overall status
            if all_passed:
                self.root.after(0, lambda: self.overall_status_label.config(
                    text="✓ System Ready - All tests passed!", foreground='green'))
            else:
                self.root.after(0, lambda: self.overall_status_label.config(
                    text="⚠ Some checks failed - See above for details", foreground='orange'))
        
        thread = threading.Thread(target=verify_thread)
        thread.daemon = True
        thread.start()
        
    # === Video Player Functions (Phase 1) ===
    
    def browse_video(self):
        """Browse for video file to load in manual editor - remembers last directory"""
        filetypes = [
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
            ("MP4 files", "*.mp4"),
            ("All files", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=filetypes,
            initialdir=self.last_manual_video_dir
        )
        
        if filename:
            # Remember this directory for next time
            self.last_manual_video_dir = os.path.dirname(filename)
            self.manual_video_path.set(filename)
            self.load_video(filename)
    
    def load_video(self, video_path):
        """Load video file and initialize player"""
        try:
            # Import cv2 only when needed
            import cv2
            
            # Release previous video if any
            if self.video_cap is not None:
                self.video_cap.release()
            
            # Open new video
            self.video_cap = cv2.VideoCapture(video_path)
            
            if not self.video_cap.isOpened():
                messagebox.showerror("Error", "Failed to open video file")
                return
            
            # Get video properties
            self.total_frames = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.video_fps = int(self.video_cap.get(cv2.CAP_PROP_FPS))
            width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = self.total_frames / self.video_fps if self.video_fps > 0 else 0
            
            # Update UI
            self.video_info_label.config(
                text=f"Loaded: {os.path.basename(video_path)} | "
                     f"{width}x{height} | {self.video_fps} fps | "
                     f"{self.total_frames} frames | {duration:.1f}s",
                foreground='green'
            )
            
            # Reset player state
            self.current_frame_number = 0
            self.is_playing = False
            self.play_button.config(text="▶️ Play")
            
            # Configure timeline slider
            self.timeline_slider.config(to=self.total_frames - 1)
            self.timeline_slider.set(0)
            
            # Bind mouse events for tracker drawing and selection
            self.video_canvas.bind("<Button-1>", self.on_canvas_click)
            self.video_canvas.bind("<B1-Motion>", self.on_canvas_drag)
            self.video_canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
            
            # Display first frame
            self.show_frame(0)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load video: {str(e)}")
    
    def show_frame(self, frame_number):
        """Display a specific frame on the canvas"""
        if self.video_cap is None:
            return
        
        try:
            import cv2
            
            # Clamp frame number
            frame_number = max(0, min(frame_number, self.total_frames - 1))
            
            # Set video to specific frame
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = self.video_cap.read()
            
            if not ret:
                return
            
            # Store current frame number
            self.current_frame_number = frame_number
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Store original frame dimensions and scale for later use
            self.original_frame_width = frame.shape[1]
            self.original_frame_height = frame.shape[0]
            
            # Apply anonymization to trackers on this frame
            frame_rgb = self.apply_anonymization_to_frame(frame_rgb, frame_number)
            
            # Resize frame to fit canvas while maintaining aspect ratio
            canvas_width = self.video_canvas.winfo_width()
            canvas_height = self.video_canvas.winfo_height()
            
            # Handle case where canvas hasn't been drawn yet
            if canvas_width <= 1:
                canvas_width = 640
            if canvas_height <= 1:
                canvas_height = 480
            
            frame_height, frame_width = frame_rgb.shape[:2]
            self.display_scale = min(canvas_width / frame_width, canvas_height / frame_height)
            new_width = int(frame_width * self.display_scale)
            new_height = int(frame_height * self.display_scale)
            
            frame_resized = cv2.resize(frame_rgb, (new_width, new_height))
            
            # Convert to PhotoImage
            image = Image.fromarray(frame_resized)
            photo = ImageTk.PhotoImage(image)
            
            # Store reference to prevent garbage collection
            self.current_frame_image = photo
            self.display_offset_x = (canvas_width - new_width) // 2
            self.display_offset_y = (canvas_height - new_height) // 2
            
            # Update canvas
            self.video_canvas.delete("all")
            self.video_canvas.create_image(
                canvas_width // 2, canvas_height // 2,
                image=photo, anchor=tk.CENTER
            )
            
            # Draw tracker bounding boxes on canvas
            self.draw_trackers_on_canvas(frame_number)
            
            # Update frame counter and timeline
            self.frame_counter_label.config(
                text=f"Frame: {frame_number + 1} / {self.total_frames}"
            )
            # Set flag to prevent recursion when updating timeline
            self.updating_timeline = True
            self.timeline_slider.set(frame_number)
            self.updating_timeline = False
            
        except Exception as e:
            print(f"Error displaying frame: {e}")
    
    def first_frame(self):
        """Jump to first frame"""
        if self.video_cap is not None:
            self.is_playing = False
            self.play_button.config(text="▶️ Play")
            self.show_frame(0)
    
    def prev_frame(self):
        """Go to previous frame"""
        if self.video_cap is not None:
            self.is_playing = False
            self.play_button.config(text="▶️ Play")
            new_frame = self.current_frame_number - 1
            if new_frame >= 0:
                self.show_frame(new_frame)
    
    def next_frame(self):
        """Go to next frame"""
        if self.video_cap is not None:
            self.is_playing = False
            self.play_button.config(text="▶️ Play")
            new_frame = self.current_frame_number + 1
            if new_frame < self.total_frames:
                self.show_frame(new_frame)
    
    def last_frame(self):
        """Jump to last frame"""
        if self.video_cap is not None:
            self.is_playing = False
            self.play_button.config(text="▶️ Play")
            self.show_frame(self.total_frames - 1)
    
    def play_pause(self):
        """Toggle play/pause"""
        if self.video_cap is None:
            return
        
        self.is_playing = not self.is_playing
        
        if self.is_playing:
            self.play_button.config(text="⏸️ Pause")
            self.play_video()
        else:
            self.play_button.config(text="▶️ Play")
    
    def play_video(self):
        """Play video continuously"""
        if not self.is_playing or self.video_cap is None:
            return
        
        # Calculate delay based on FPS and playback speed
        # Special case: Steps mode with fixed delay per frame
        if self.speed_var.get() == self.PLAYBACK_MODE_STEPS:
            delay = self.PLAYBACK_STEP_DELAY_MS
        else:
            delay = int((1000 / self.video_fps) / self.playback_speed)
        
        # Move to next frame
        next_frame = self.current_frame_number + 1
        
        if next_frame < self.total_frames:
            self.show_frame(next_frame)
            # Schedule next frame
            self.root.after(delay, self.play_video)
        else:
            # Reached end of video
            self.is_playing = False
            self.play_button.config(text="▶️ Play")
    
    def stop_video(self):
        """Stop video and return to first frame"""
        if self.video_cap is not None:
            self.is_playing = False
            self.play_button.config(text="▶️ Play")
            self.show_frame(0)
    
    def on_timeline_change(self, value):
        """Handle timeline slider change"""
        # Ignore if we're programmatically updating the timeline (prevent recursion)
        if self.updating_timeline:
            return
            
        if self.video_cap is not None:
            frame_number = int(float(value))
            self.is_playing = False
            self.play_button.config(text="▶️ Play")
            self.show_frame(frame_number)
    
    def on_speed_change(self, event=None):
        """Handle playback speed change"""
        speed_str = self.speed_var.get()
        # Special case: Steps mode doesn't use playback_speed multiplier
        if speed_str == self.PLAYBACK_MODE_STEPS:
            self.playback_speed = 1.0  # Not used in Steps mode
        else:
            self.playback_speed = float(speed_str.replace('x', ''))
    
    # === Tracker Management Functions ===
    
    def start_add_tracker(self):
        """Enter drawing mode to add a new tracker"""
        if self.video_cap is None:
            messagebox.showwarning("Warning", "Please load a video first")
            return
        
        self.drawing_mode = True
        self.add_tracker_btn.config(state='disabled')
        self.video_canvas.config(cursor="cross")
        self.save_status_label.config(text="Click and drag to draw bounding box", foreground='blue')
    
    def on_canvas_click(self, event):
        """Handle mouse click on canvas"""
        if self.drawing_mode:
            # Start drawing new tracker
            self.draw_start_pos = (event.x, event.y)
        else:
            # Check if clicking on existing tracker to select it
            self.select_tracker_at_position(event.x, event.y)
    
    def on_canvas_drag(self, event):
        """Handle mouse drag on canvas"""
        if self.drawing_mode and self.draw_start_pos:
            # Draw temporary rectangle
            if self.temp_rect:
                self.video_canvas.delete(self.temp_rect)
            
            self.temp_rect = self.video_canvas.create_rectangle(
                self.draw_start_pos[0], self.draw_start_pos[1],
                event.x, event.y,
                outline='green', width=2
            )
    
    def on_canvas_release(self, event):
        """Handle mouse release on canvas"""
        if self.drawing_mode and self.draw_start_pos:
            # Finalize tracker creation
            end_pos = (event.x, event.y)
            
            # Convert canvas coordinates to frame coordinates
            bbox = self.canvas_to_frame_coords(
                self.draw_start_pos[0], self.draw_start_pos[1],
                end_pos[0], end_pos[1]
            )
            
            if bbox:
                # Create new tracker
                self.create_tracker(bbox)
            
            # Clean up
            if self.temp_rect:
                self.video_canvas.delete(self.temp_rect)
                self.temp_rect = None
            
            self.draw_start_pos = None
            self.drawing_mode = False
            self.add_tracker_btn.config(state='normal')
            self.video_canvas.config(cursor="")
            self.save_status_label.config(text="")
            
            # Redraw frame with new tracker
            self.update_frame_display()
    
    def canvas_to_frame_coords(self, x1, y1, x2, y2):
        """Convert canvas coordinates to original frame coordinates"""
        # Ensure proper ordering
        x1, x2 = (x1, x2) if x1 < x2 else (x2, x1)
        y1, y2 = (y1, y2) if y1 < y2 else (y2, y1)
        
        # Remove display offset
        x1 -= self.display_offset_x
        y1 -= self.display_offset_y
        x2 -= self.display_offset_x
        y2 -= self.display_offset_y
        
        # Scale to original frame size
        x1 = int(x1 / self.display_scale)
        y1 = int(y1 / self.display_scale)
        x2 = int(x2 / self.display_scale)
        y2 = int(y2 / self.display_scale)
        
        # Clamp to frame boundaries
        x1 = max(0, min(x1, self.original_frame_width))
        y1 = max(0, min(y1, self.original_frame_height))
        x2 = max(0, min(x2, self.original_frame_width))
        y2 = max(0, min(y2, self.original_frame_height))
        
        # Validate minimum size
        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return None
        
        return [x1, y1, x2, y2]
    
    def frame_to_canvas_coords(self, x1, y1, x2, y2):
        """Convert frame coordinates to canvas coordinates"""
        # Scale to display size
        x1 = int(x1 * self.display_scale) + self.display_offset_x
        y1 = int(y1 * self.display_scale) + self.display_offset_y
        x2 = int(x2 * self.display_scale) + self.display_offset_x
        y2 = int(y2 * self.display_scale) + self.display_offset_y
        
        return x1, y1, x2, y2
    
    def create_tracker(self, bbox):
        """Create a new tracker with the given bounding box"""
        tracker_id = self.next_tracker_id
        self.next_tracker_id += 1
        
        # Generate a unique color for this tracker
        import random
        color = (
            random.randint(100, 255),
            random.randint(100, 255),
            random.randint(100, 255)
        )
        
        # Create tracker data
        tracker_key = f'tracker_{tracker_id}'
        self.trackers[tracker_key] = {
            'id': tracker_id,
            'color': color,
            'created_at_frame': self.current_frame_number,
            'frames': {
                self.current_frame_number: bbox
            }
        }
        
        # Select the new tracker
        self.selected_tracker_id = tracker_key
        self.update_tracker_ui()
        
        self.save_status_label.config(text=f"Tracker #{tracker_id} created", foreground='green')
    
    def select_tracker_at_position(self, canvas_x, canvas_y):
        """Select a tracker if click position is within its bounding box"""
        frame_num = self.current_frame_number
        
        for tracker_key, tracker_data in self.trackers.items():
            if frame_num in tracker_data['frames']:
                bbox = tracker_data['frames'][frame_num]
                x1, y1, x2, y2 = self.frame_to_canvas_coords(*bbox)
                
                if x1 <= canvas_x <= x2 and y1 <= canvas_y <= y2:
                    self.selected_tracker_id = tracker_key
                    self.update_tracker_ui()
                    self.update_frame_display()
                    return
        
        # No tracker selected
        self.selected_tracker_id = None
        self.update_tracker_ui()
        self.update_frame_display()
    
    def update_tracker_ui(self):
        """Update UI elements based on tracker state"""
        # Update selected tracker label
        if self.selected_tracker_id and self.selected_tracker_id in self.trackers:
            tracker_id = self.trackers[self.selected_tracker_id]['id']
            self.selected_tracker_label.config(text=f"Selected: Tracker #{tracker_id}", foreground='blue')
            self.delete_forward_btn.config(state='normal')
            self.delete_all_btn.config(state='normal')
            self.track_forward_btn.config(state='normal')
        else:
            self.selected_tracker_label.config(text="Selected: None", foreground='gray')
            self.delete_forward_btn.config(state='disabled')
            self.delete_all_btn.config(state='disabled')
            self.track_forward_btn.config(state='disabled')
        
        # Update active trackers count
        self.active_trackers_label.config(text=f"Active Trackers: {len(self.trackers)}")
        
        # Enable save button if there are trackers
        if len(self.trackers) > 0:
            self.save_video_btn.config(state='normal')
        else:
            self.save_video_btn.config(state='disabled')
    
    def delete_tracker_forward(self):
        """Delete selected tracker from current frame forward"""
        if not self.selected_tracker_id or self.selected_tracker_id not in self.trackers:
            return
        
        tracker_data = self.trackers[self.selected_tracker_id]
        tracker_id = tracker_data['id']
        current_frame = self.current_frame_number
        
        # Count frames to be deleted
        frames_to_delete = [f for f in tracker_data['frames'].keys() if f >= current_frame]
        
        if not frames_to_delete:
            messagebox.showinfo("Info", "No frames to delete from current position forward")
            return
        
        result = messagebox.askyesno(
            "Confirm Delete",
            f"Delete Tracker #{tracker_id} from frame {current_frame + 1} forward?\n"
            f"({len(frames_to_delete)} frames will be removed)"
        )
        
        if result:
            # Remove frames from current frame forward
            for frame_num in frames_to_delete:
                del tracker_data['frames'][frame_num]
            
            # If no frames left, delete entire tracker
            if len(tracker_data['frames']) == 0:
                del self.trackers[self.selected_tracker_id]
                self.selected_tracker_id = None
            
            self.update_tracker_ui()
            self.update_frame_display()
            self.save_status_label.config(text=f"Deleted tracker #{tracker_id} from frame {current_frame + 1} forward", foreground='orange')
    
    def delete_tracker_all(self):
        """Delete selected tracker from all frames"""
        if not self.selected_tracker_id or self.selected_tracker_id not in self.trackers:
            return
        
        tracker_data = self.trackers[self.selected_tracker_id]
        tracker_id = tracker_data['id']
        frame_count = len(tracker_data['frames'])
        
        result = messagebox.askyesno(
            "Confirm Delete",
            f"Delete Tracker #{tracker_id} completely?\n"
            f"({frame_count} frames will be removed)"
        )
        
        if result:
            del self.trackers[self.selected_tracker_id]
            self.selected_tracker_id = None
            self.update_tracker_ui()
            self.update_frame_display()
            self.save_status_label.config(text=f"Deleted tracker #{tracker_id} completely", foreground='orange')
    
    def track_forward(self):
        """Start automatic forward tracking for selected tracker"""
        if not self.selected_tracker_id or self.selected_tracker_id not in self.trackers:
            return
        
        if self.tracking_active:
            return
        
        self.tracking_active = True
        self.stop_tracking_btn.config(state='normal')
        self.track_forward_btn.config(state='disabled')
        
        # Run tracking in separate thread
        thread = threading.Thread(target=self.track_forward_thread)
        thread.daemon = True
        thread.start()
    
    def track_forward_thread(self):
        """Thread function for forward tracking"""
        try:
            import cv2
            from tracker import Tracker
            
            tracker_data = self.trackers[self.selected_tracker_id]
            tracker_id = tracker_data['id']
            start_frame = self.current_frame_number
            
            # Get starting bbox
            if start_frame not in tracker_data['frames']:
                self.root.after(0, lambda: self.save_status_label.config(
                    text=f"No bbox for tracker #{tracker_id} on current frame", foreground='red'))
                self.tracking_active = False
                return
            
            bbox = tracker_data['frames'][start_frame]
            
            # Create CSRT tracker
            csrt_tracker = Tracker(bbox_color=tracker_data['color'])
            
            # Read start frame
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            ret, frame = self.video_cap.read()
            if not ret:
                self.tracking_active = False
                return
            
            # Initialize tracker
            detection = {'bbox': bbox}
            csrt_tracker.initialize_tracker(frame, detection)
            
            # Track forward
            for frame_num in range(start_frame + 1, self.total_frames):
                if not self.tracking_active:
                    break
                
                ret, frame = self.video_cap.read()
                if not ret:
                    break
                
                # Update tracker
                is_active, new_bbox = csrt_tracker.update_tracker(frame)
                
                if not is_active or new_bbox is None:
                    # Tracking failed
                    self.root.after(0, lambda f=frame_num: self.save_status_label.config(
                        text=f"Tracking stopped at frame {f} (lost confidence)", foreground='orange'))
                    break
                
                # Convert bbox from (x, y, w, h) to [x1, y1, x2, y2]
                x, y, w, h = map(int, new_bbox)
                bbox_xyxy = [x, y, x + w, y + h]
                
                # Store bbox
                tracker_data['frames'][frame_num] = bbox_xyxy
                
                # Update UI periodically
                if frame_num % 10 == 0:
                    self.root.after(0, lambda f=frame_num: self.save_status_label.config(
                        text=f"Tracking... frame {f}/{self.total_frames}", foreground='blue'))
            
            # Update UI
            self.root.after(0, lambda: self.save_status_label.config(
                text=f"Tracking completed for tracker #{tracker_id}", foreground='green'))
            
        except Exception as e:
            self.root.after(0, lambda: self.save_status_label.config(
                text=f"Tracking error: {str(e)}", foreground='red'))
        finally:
            self.tracking_active = False
            self.root.after(0, lambda: self.stop_tracking_btn.config(state='disabled'))
            self.root.after(0, lambda: self.track_forward_btn.config(state='normal'))
            # Return to current frame
            self.root.after(0, lambda: self.show_frame(self.current_frame_number))
    
    def stop_tracking(self):
        """Stop active tracking"""
        self.tracking_active = False
        self.stop_tracking_btn.config(state='disabled')
        self.track_forward_btn.config(state='normal')
        self.save_status_label.config(text="Tracking stopped by user", foreground='orange')
    
    def apply_anonymization_to_frame(self, frame_rgb, frame_number):
        """Apply anonymization to all trackers on the given frame"""
        import cv2
        
        anon_method = self.manual_anon_method.get()
        
        # If frame_only, don't apply any anonymization
        if anon_method == 'frame_only':
            return frame_rgb
        
        # Get frame dimensions
        height, width = frame_rgb.shape[:2]
        
        # Apply anonymization to each tracker
        for tracker_data in self.trackers.values():
            if frame_number in tracker_data['frames']:
                bbox = tracker_data['frames'][frame_number]
                x1, y1, x2, y2 = map(int, bbox)
                
                # Clamp coordinates to frame boundaries
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))
                
                # Ensure valid region
                if x2 <= x1 or y2 <= y1:
                    continue
                
                if anon_method == 'black_rectangle':
                    cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 0, 0), -1)
                
                elif anon_method == 'gaussian_blur':
                    face_region = frame_rgb[y1:y2, x1:x2]
                    if face_region.size > 0:
                        # Get blur strength from slider (ensure it's odd)
                        blur_val = int(float(self.manual_blur_strength.get()))
                        if blur_val % 2 == 0:
                            blur_val += 1
                        
                        # Ensure blur kernel is smaller than face region
                        region_h, region_w = face_region.shape[:2]
                        max_kernel = min(region_w, region_h)
                        if max_kernel < 3:
                            # Region too small to blur, skip
                            continue
                        blur_val = min(blur_val, max_kernel if max_kernel % 2 == 1 else max_kernel - 1)
                        
                        blurred = cv2.GaussianBlur(face_region, (blur_val, blur_val), 0)
                        frame_rgb[y1:y2, x1:x2] = blurred
        
        return frame_rgb
    
    def draw_trackers_on_canvas(self, frame_number):
        """Draw tracker bounding boxes on the canvas"""
        for tracker_key, tracker_data in self.trackers.items():
            if frame_number in tracker_data['frames']:
                bbox = tracker_data['frames'][frame_number]
                x1, y1, x2, y2 = self.frame_to_canvas_coords(*bbox)
                
                # Determine color and width based on selection
                color_rgb = tracker_data['color']
                color_hex = f'#{color_rgb[0]:02x}{color_rgb[1]:02x}{color_rgb[2]:02x}'
                width = 3 if tracker_key == self.selected_tracker_id else 2
                
                # Draw rectangle
                self.video_canvas.create_rectangle(
                    x1, y1, x2, y2,
                    outline=color_hex, width=width
                )
                
                # Draw tracker ID label
                tracker_id = tracker_data['id']
                self.video_canvas.create_text(
                    x1, y1 - 5,
                    text=f"#{tracker_id}",
                    fill=color_hex,
                    font=('Arial', 10, 'bold'),
                    anchor='sw'
                )
    
    def update_frame_display(self):
        """Refresh the current frame display (for when anonymization method changes)"""
        if self.video_cap is not None:
            self.show_frame(self.current_frame_number)
    
    def save_video_with_trackers(self):
        """Save video with all trackers anonymized"""
        if not self.trackers:
            messagebox.showwarning("Warning", "No trackers to save")
            return
        
        # Ask for output path
        original_name = os.path.splitext(os.path.basename(self.manual_video_path.get()))[0]
        default_name = f"{original_name}_manual.mp4"
        
        output_path = filedialog.asksaveasfilename(
            title="Save Anonymized Video",
            defaultextension=".mp4",
            initialfile=default_name,
            filetypes=[("MP4 files", "*.mp4"), ("All files", "*.*")]
        )
        
        if not output_path:
            return
        
        # Disable UI during save
        self.save_video_btn.config(state='disabled')
        
        # Run save in separate thread
        thread = threading.Thread(target=self.save_video_thread, args=(output_path,))
        thread.daemon = True
        thread.start()
    
    def save_video_thread(self, output_path):
        """Thread function for saving video"""
        try:
            import cv2
            
            # Open input video
            input_path = self.manual_video_path.get()
            cap = cv2.VideoCapture(input_path)
            
            if not cap.isOpened():
                self.root.after(0, lambda: messagebox.showerror("Error", "Failed to open input video"))
                return
            
            # Get video properties
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            anon_method = self.manual_anon_method.get()
            
            # Process each frame
            for frame_num in range(total):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Convert to RGB for processing
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Get frame dimensions
                frame_height, frame_width = frame_rgb.shape[:2]
                
                # Apply anonymization
                if anon_method != 'frame_only':
                    for tracker_data in self.trackers.values():
                        if frame_num in tracker_data['frames']:
                            bbox = tracker_data['frames'][frame_num]
                            x1, y1, x2, y2 = map(int, bbox)
                            
                            # Clamp coordinates to frame boundaries
                            x1 = max(0, min(x1, frame_width - 1))
                            y1 = max(0, min(y1, frame_height - 1))
                            x2 = max(0, min(x2, frame_width))
                            y2 = max(0, min(y2, frame_height))
                            
                            # Ensure valid region
                            if x2 <= x1 or y2 <= y1:
                                continue
                            
                            if anon_method == 'black_rectangle':
                                cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 0, 0), -1)
                            elif anon_method == 'gaussian_blur':
                                face_region = frame_rgb[y1:y2, x1:x2]
                                if face_region.size > 0:
                                    # Get blur strength from slider (ensure it's odd)
                                    blur_val = int(float(self.manual_blur_strength.get()))
                                    if blur_val % 2 == 0:
                                        blur_val += 1
                                    
                                    # Ensure blur kernel is smaller than face region
                                    region_h, region_w = face_region.shape[:2]
                                    max_kernel = min(region_w, region_h)
                                    if max_kernel < 3:
                                        # Region too small to blur, skip
                                        continue
                                    blur_val = min(blur_val, max_kernel if max_kernel % 2 == 1 else max_kernel - 1)
                                    
                                    blurred = cv2.GaussianBlur(face_region, (blur_val, blur_val), 0)
                                    frame_rgb[y1:y2, x1:x2] = blurred
                
                # Draw boxes if frame_only mode
                if anon_method == 'frame_only':
                    for tracker_data in self.trackers.values():
                        if frame_num in tracker_data['frames']:
                            bbox = tracker_data['frames'][frame_num]
                            x1, y1, x2, y2 = map(int, bbox)
                            
                            # Clamp coordinates to frame boundaries
                            x1 = max(0, min(x1, frame_width - 1))
                            y1 = max(0, min(y1, frame_height - 1))
                            x2 = max(0, min(x2, frame_width))
                            y2 = max(0, min(y2, frame_height))
                            
                            # Skip invalid regions
                            if x2 <= x1 or y2 <= y1:
                                continue
                            
                            color = tracker_data['color']
                            cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), color, 2)
                            tracker_id = tracker_data['id']
                            cv2.putText(frame_rgb, f"#{tracker_id}", (x1, y1-5),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Convert back to BGR
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                out.write(frame_bgr)
                
                # Update progress
                if frame_num % 30 == 0:
                    self.root.after(0, lambda f=frame_num, t=total: self.save_status_label.config(
                        text=f"Saving... {f}/{t} frames", foreground='blue'))
            
            # Cleanup
            cap.release()
            out.release()
            
            self.root.after(0, lambda: messagebox.showinfo("Success", f"Video saved to:\n{output_path}"))
            self.root.after(0, lambda: self.save_status_label.config(text="Video saved successfully", foreground='green'))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to save video:\n{str(e)}"))
            self.root.after(0, lambda: self.save_status_label.config(text=f"Save error: {str(e)}", foreground='red'))
        finally:
            self.root.after(0, lambda: self.save_video_btn.config(state='normal'))

def main():
    root = tk.Tk()
    app = FaceAnonymizationGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
