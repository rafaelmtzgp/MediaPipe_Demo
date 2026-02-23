import streamlit as st
import cv2
import numpy as np
import time
from pose_engine import PoseEngine
from action_engine import ActionEngine
import segno
from io import BytesIO

# Page Config
st.set_page_config(page_title="Next Move in Movement Disorders", layout="wide", page_icon=":material/network_intelligence:")

# Segno QR creation
def get_qr(data, art):
    qr_code = segno.make(data, error="h", micro=False)
    out = BytesIO()
    qr_code.to_artistic(background=art, target=out, scale=5, kind="png")
    return out.getvalue()



# Custom CSS for Cyberpunk Look
st.markdown("""
<style>
    .stApp {
        background-color: #0b0f19;
        color: #00ffff;
    }
    h1, h2, h3 {
        color: #00ffff !important;
    }
    .stButton>button {
        color: #00ffff;
        border: 1px solid #00ffff;
        background-color: transparent;
    }
    .stButton>button:hover {
        background-color: rgba(0, 255, 255, 0.1);
        border: 1px solid #ffffff;
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Engines (Cached to persist across re-runs if needed, 
# though Streamlit re-runs the script top-down. 
# For true persistence in Streamlit we use st.cache_resource)

@st.cache_resource
def get_engines():
    return PoseEngine(), ActionEngine()

pose_engine, action_engine = get_engines()

def main():
    st.title("Next Move in Movement Disorders: :orange[NEMO]")
    st.markdown(" :gray[Movement disorders, like Parkinson's Disease, affect a large portion of the population every year. "
                "With Europe's aging population, these diseases are becoming more common. How do we detect them early?"
                " Our proposal: Using computer vision. Interested in helping?] Send me an email: r.martinez.garcia.pena@rug.nl")

    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("Live movement analysis")
        # Placeholder for the video feed
        video_placeholder = st.empty()
        
        # Controls
        # We use session state to track if we are running
        if 'run_camera' not in st.session_state:
            st.session_state.run_camera = False

        def start_cam():
            st.session_state.run_camera = True
        
        def stop_cam():
            st.session_state.run_camera = False

        c1, c2 = st.columns(2)
        with c1:
            st.button("RUN MEDIAPIPE", on_click=start_cam, width="stretch")
        with c2:
            st.button("STOP INFERENCE", on_click=stop_cam, width="stretch")

    with col2:
        st.subheader("Logs")
        log_placeholder = st.empty()
        log_placeholder.text("Waiting for video...")

        st.markdown("---")
        st.subheader("Our work (Scan me!)")
        # Assuming you have 'brand_bgS.jpg' in your directory
        qr_art1 = get_qr("https://movementdisorders.onlinelibrary.wiley.com/doi/10.1002/mds.30327", "nemo_logo_placeholder.png")
        st.image(qr_art1, caption="Survey on the SOTA", width=250)
        qr_art2 = get_qr("https://www.mdsabstracts.org/abstract/interpretable-video-analysis-for-movement-disorders-a-case-study-of-essential-tremor-vs-cortical-myoclonus/",
                         "Group 131.png")
        st.image(qr_art2, caption="Current model", width=250)

    # Main Loop
    if st.session_state.run_camera:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("Error: Could not open video source.")
            return

        while st.session_state.run_camera:
            ret, frame = cap.read()
            if not ret:
                st.warning("Video stream interrupted.")
                break

            # 1. Detect Pose
            # PoseEngine is threaded, so this returns immediately with latest available data
            annotated_image, landmark_list = pose_engine.process_frame(frame)

            # 2. Generate Description & Action
            descriptions = []
            action_label = "Scanning..."
            
            # Pass frame for AI analysis
            if landmark_list:
                descriptions, action_label = action_engine.generate_description(landmark_list, frame)
            else:
                descriptions = ["No subject detected."]
                # Still run AI on frame even if no landmarks? 
                # Ideally yes, but our method signature was (landmark, frame).
                # Let's call it if we have a frame, masking landmarks as empty
                _, action_label = action_engine.generate_description([], frame)

            # 3. Draw HUD Overlay (using CV2 on the image)
            h, w, _ = annotated_image.shape
            overlay_color = (255, 255, 0) # Cyan
            
            # Header
            cv2.putText(annotated_image, "SYSTEM: ONLINE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, overlay_color, 2)
            cv2.putText(annotated_image, f"AI-VIS: {action_label.upper()}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Draw description lines at the bottom
            start_y = h - 100
            for i, line in enumerate(descriptions):
                cv2.putText(annotated_image, f"> {line}", (20, start_y + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # 4. Display in Streamlit
            # Convert BGR to RGB for st.image
            frame_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", width="stretch")
            
            # Update Logs
            log_text = ""
            log_text += f"\n\n>> CLASSIFIED: {action_label}"
            log_placeholder.code(log_text)

            # Small sleep to yield slightly? Usually not needed for simple loop but good practice
            # time.sleep(0.001) 

        cap.release()
        st.write("Video off.")

if __name__ == "__main__":
    main()
