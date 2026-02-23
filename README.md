# MediaPipe_Demo
A quick MediaPipe + CLIP demo to show one-shot action recognition and pose estimation.

## How to run
- pip install -r requirements.txt
- streamlit run app.py

## How to define other keypoints
Open pose_engine.py, and define new connections in self.connections. The numbers correspond to the standard MediaPipe keypoionts.

## How to set up the action engine
You can define target labels at the top (self.labels).

You may need to set 'local_files_only' to false in `_ai_loop` for the first run to download the CLIP model weights. 
