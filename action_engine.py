import numpy as np
import threading
import time
import cv2
from PIL import Image

class ActionEngine:
    def __init__(self):
        # State
        self.latest_clip_label = "Initializing AI..."
        self.current_frame = None
        self.running = True
        self.lock = threading.Lock()
        
        # Zero-Shot Labels
        self.labels = [
            "person sitting",
            "person waving hands in the air",
            "person giving a thumbs up",
            "person with arms crossed",
            "person dancing",
            "empty room",
            "person writing",
            "person using cellphone",
            "person in deep thought",
            "person drinking",
            "person jumping",
            "person being cool",
        ]
        
        # Start AI thread
        self.thread = threading.Thread(target=self._ai_loop, daemon=True)
        self.thread.start()

    def _get_angle(self, a, b, c):
        """Calculates the angle at 'b' given three points a, b, c."""
        a = np.array(a) # First
        b = np.array(b) # Mid
        c = np.array(c) # End
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians*180.0/np.pi)
        
        if angle > 180.0:
            angle = 360-angle
            
        return angle

    def _ai_loop(self):
        """Background loop for heavy CLIP inference."""
        
        # Lazy Import to avoid blocking startup
        try:
            from transformers import CLIPProcessor, CLIPModel
            import torch
        except ImportError:
            self.latest_clip_label = "Error: Missing Dependencies"
            return
            
        print("Loading CLIP Model...")
        try:
            model_id = "openai/clip-vit-base-patch32"
            model = CLIPModel.from_pretrained(model_id, local_files_only=True)
            processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
            print("CLIP Model Loaded.")
            self.latest_clip_label = "Scanning (Model Loaded)..."
        except Exception as e:
            print(f"Failed to load model: {e}")
            self.latest_clip_label = f"Model Load Error: {str(e)[:20]}"
            return
        
        while self.running:
            # Get latest frame
            frame_input = None
            with self.lock:
                if self.current_frame is not None:
                    # Resize for speed (CLIP uses 224x224 anyway)
                    frame_input = cv2.resize(self.current_frame, (224, 224))
                    frame_input = cv2.cvtColor(frame_input, cv2.COLOR_BGR2RGB) # Ensure RGB
            
            if frame_input is not None:
                try:
                    pil_image = Image.fromarray(frame_input)
                    inputs = processor(
                        text=self.labels, 
                        images=pil_image, 
                        return_tensors="pt", 
                        padding=True
                    )
                    
                    with torch.no_grad():
                        outputs = model(**inputs)
                        
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=1)
                    
                    # Get top label
                    predicted_idx = probs.argmax()
                    score = probs[0, predicted_idx].item()
                    
                    label_text = self.labels[predicted_idx]
                    
                    # Clean up label for display
                    display_label = label_text.replace("person ", "")
                    
                    if score > 0.2:
                         # Format: "Squatting (85%)"
                         self.latest_clip_label = f"{display_label.title()} ({int(score*100)}%)"
                    else:
                         self.latest_clip_label = "Uncertain"
                         
                except Exception as e:
                    print(f"AI Error: {e}")
            
            # Run every 2 seconds
            time.sleep(2.0)

    def generate_description(self, landmarks, frame=None):
        """
        Generates a description.
        Args:
            landmarks: List of landmark objects.
            frame: Raw image frame (BGR) for CLIP analysis.
        """
        # Update frame for background thread
        if frame is not None:
            with self.lock:
                self.current_frame = frame.copy()
        
        # --- FAST GEOMETRIC ANALYSIS (Keep existing logic) ---
        descriptions = []
        
        if not landmarks:
            return ["No pose detected"], self.latest_clip_label

        # Helper to get [x, y]
        def get_pos(idx):
            # Tasks API landmarks have x, y, z
            return [landmarks[idx].x, landmarks[idx].y]

        # 1. ARM STATES
        l_shoulder = get_pos(11)
        r_shoulder = get_pos(12)
        l_wrist = get_pos(15)
        r_wrist = get_pos(16)
        
        left_hand_up = l_wrist[1] < l_shoulder[1]
        right_hand_up = r_wrist[1] < r_shoulder[1]
        
        if left_hand_up and right_hand_up:
            descriptions.append("Both arms raised")
        elif left_hand_up:
            descriptions.append("Left arm raised")
        elif right_hand_up:
            descriptions.append("Right arm raised")
        else:
            descriptions.append("Arms lowered")

        # Hands close
        wrist_dist = np.linalg.norm(np.array(l_wrist) - np.array(r_wrist))
        if wrist_dist < 0.1: 
            descriptions.append("Hands together")

        # 2. LEG STATES
        l_hip = get_pos(23)
        l_knee = get_pos(25)
        l_ankle = get_pos(27)
        r_hip = get_pos(24)
        r_knee = get_pos(26)
        r_ankle = get_pos(28)

        # Squat check
        l_leg_angle = self._get_angle(l_hip, l_knee, l_ankle)
        r_leg_angle = self._get_angle(r_hip, r_knee, r_ankle)
        
        if l_leg_angle < 100 and r_leg_angle < 100:
            descriptions.append("Legs bent (Squatting)")
        else:
             descriptions.append("Standing upright")
             
        # Return geometric descriptions AND the slow CLIP label
        return descriptions, self.latest_clip_label
