import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import numpy as np
import threading
import time

class PoseEngine:
    def __init__(self):
        base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False)
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        
        # State for caching
        self.latest_landmarks = None
        self.current_frame = None
        
        # Threading control
        self.running = True
        self.lock = threading.Lock()
        
        # Start inference thread
        self.thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.thread.start()
        
        # Define connections (simplified for visual demo)
        self.connections = [
            (11, 12), (11, 13), (13, 15), # Arms
            (12, 14), (14, 16),
            (11, 23), (12, 24), # Torso
            (23, 24),
            (23, 25), (25, 27), # Legs
            (24, 26), (26, 28),
            (10,9), (6,5), (2,3), # Face
            (20,18), (20,16), (18,16), # Hand 1
            (19,17), (17,15), (19,15), # Hand 2
        ]

    def _inference_loop(self):
        """Background loop that constantly runs inference on the freshest frame."""
        while self.running:
            frame_to_process = None
            
            # Safely grab the latest frame
            with self.lock:
                if self.current_frame is not None:
                    frame_to_process = self.current_frame.copy()
            
            if frame_to_process is not None:
                # Convert to mp.Image
                image_rgb = cv2.cvtColor(frame_to_process, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                
                # Detect
                detection_result = self.landmarker.detect(mp_image)
                
                if detection_result.pose_landmarks:
                    self.latest_landmarks = detection_result.pose_landmarks[0]
                else:
                    self.latest_landmarks = None
            
            # Small sleep to prevent CPU hogging if no new frame or extremely fast loop
            time.sleep(0.01)

    def _draw_landmarks(self, image, landmarks):
        """Helper to draw landmarks on an image."""
        h, w, _ = image.shape
        
        # Helper: get coord
        def get_pt(idx):
            lm = landmarks[idx]
            return (int(lm.x * w), int(lm.y * h))

        # Draw lines
        for start_idx, end_idx in self.connections:
            cv2.line(image, get_pt(start_idx), get_pt(end_idx), (0, 255, 0), 2)
            
        # Draw points
        for idx in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
            cv2.circle(image, get_pt(idx), 4, (0, 0, 255), -1)
            
    def process_frame(self, frame):
        """
        Non-blocking process frame.
        Updates the frame for the background thread and draws the last known state.
        """
        # Update the current frame for the background thread to pick up
        with self.lock:
            self.current_frame = frame
        
        annotated_image = frame.copy()
        
        # Draw whatever the latest result was (might be from a few ms ago, or previous frame)
        # This decouples render FPS from Inference FPS
        if self.latest_landmarks:
            self._draw_landmarks(annotated_image, self.latest_landmarks)
            
        return annotated_image, self.latest_landmarks
