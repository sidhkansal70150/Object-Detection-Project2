"""
Streamlit Web Application:
AI-Based Object Detection and Voice Assistance for Visually Impaired People.
Features an accessible high-contrast UI, real-time 3-zone video feed,
speech controls, and detailed detection analytics.
"""

import os
import sys
import time
import platform
import threading
import numpy as np
import streamlit as st
import streamlit.components.v1 as st_components

os.environ["YOLO_CONFIG_DIR"] = os.path.join(os.path.dirname(__file__), ".ultralytics")

# Browser-side Text-To-Speech for Cloud Deployment
def speak_cloud_audio(text: str):
    """Speaks directly in the user's browser via Web Speech API (essential for cloud hosting)."""
    if not text:
        return
    safe_text = text.replace("'", "\\'").replace('"', '\\"').replace("\n", " ")
    st_components.html(f"""
        <script>
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                let utter = new SpeechSynthesisUtterance('{safe_text}');
                utter.rate = 1.0;
                utter.lang = 'en-US';
                window.speechSynthesis.speak(utter);
            }}
        </script>
    """, height=0)

# Configure page settings
st.set_page_config(
    page_title="AI-Based Smart Vision Assistant for Visually Impaired People",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-Contrast Accessibility CSS
st.markdown("""
<style>
    /* Main body readability */
    .main {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Prominent Card Styling */
    .assistive-card {
        background: #181c24;
        border: 2px solid #303642;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    
    /* Zone Badges */
    .badge-left {
        background-color: #0284c7;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .badge-center {
        background-color: #16a34a;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .badge-right {
        background-color: #ea580c;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    
    /* Big Start/Stop Buttons */
    div.stButton > button:first-child {
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        padding: 12px 24px !important;
        border-radius: 8px !important;
    }
    
    /* High contrast text */
    .high-contrast-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 0px;
    }
    .high-contrast-subtitle {
        font-size: 1.1rem;
        color: #94a3b8;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Import local modules with error handling
try:
    from detector import ObjectDetector, ZONE_COLORS, ASSISTIVE_CLASSES
    from voice_assistant import VoiceAssistant
except ImportError as e:
    st.error(f"Error importing helper modules: {e}")
    st.stop()


# Cache Voice Assistant instance across Streamlit reruns
@st.cache_resource
def get_voice_assistant(rate: int, cooldown: float) -> VoiceAssistant:
    assistant = VoiceAssistant(rate=rate, cooldown_seconds=cooldown, enabled=True)
    return assistant


# Cache Object Detector instance across Streamlit reruns
@st.cache_resource
def get_detector(model_name: str, conf_threshold: float, filter_assistive: bool) -> ObjectDetector:
    return ObjectDetector(
        model_name=model_name,
        confidence_threshold=conf_threshold,
        filter_assistive_only=filter_assistive
    )


def main():
    # Session state initialization
    if "camera_running" not in st.session_state:
        st.session_state.camera_running = False
    if "manual_announce_requested" not in st.session_state:
        st.session_state.manual_announce_requested = False
    if "last_detections" not in st.session_state:
        st.session_state.last_detections = []

    # Sidebar: Accessible Configuration
    with st.sidebar:
        st.markdown("## ⚙️ Control Panel")
        st.markdown("Adjust parameters for detection and voice feedback.")
        
        st.markdown("### 🔊 Voice Assistance")
        voice_enabled = st.toggle("Enable Voice Announcements", value=True)
        speech_rate = st.slider("Speech Rate (Words/Min)", min_value=120, max_value=240, value=175, step=5)
        speech_cooldown = st.slider("Announcement Cooldown (Seconds)", min_value=1.0, max_value=10.0, value=4.0, step=0.5)

        st.markdown("---")
        st.markdown("### 👁️ AI Vision Settings")
        video_source = st.selectbox(
            "Video Input Source",
            ["📹 Physical Webcam", "🎬 Demo Simulation Video (Auto-Loop)", "📁 Upload Video / File"],
            index=0,
            help="Select physical webcam or test with pre-loaded assistive video feed."
        )
        
        camera_index = 0
        uploaded_video_path = None
        if video_source == "📹 Physical Webcam":
            camera_index = st.number_input(
                "Camera Index", min_value=0, max_value=4, value=0, step=1,
                help="0 is usually your laptop's built-in webcam. 1 is an external USB camera."
            )
        elif video_source == "📁 Upload Video / File":
            user_video = st.file_uploader("Upload Video File (MP4, AVI, MOV):", type=["mp4", "avi", "mov"])
            if user_video is not None:
                import tempfile
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(user_video.read())
                uploaded_video_path = tfile.name

        model_choice = st.selectbox(
            "YOLO Model",
            ["yolov8n.pt", "yolo11n.pt", "yolov8s.pt"],
            index=0,
            help="yolov8n.pt is the fastest lightweight model (~6MB), ideal for real-time inference."
        )
        conf_thresh = st.slider("Detection Confidence", min_value=0.25, max_value=0.90, value=0.45, step=0.05)
        assistive_filter = st.checkbox("Focus on Assistive Objects Only", value=False,
                                       help="Filters detections for person, chair, bottle, phone, laptop, book, etc.")

        st.markdown("---")
        st.markdown("### ♿ Accessibility Info")
        st.info(
            "**Visual Field Division:**\n"
            "- **LEFT (0% - 33%):** Objects on your left.\n"
            "- **CENTER (33% - 66%):** Objects directly ahead.\n"
            "- **RIGHT (66% - 100%):** Objects on your right."
        )

    # Instantiate modules
    assistant = get_voice_assistant(speech_rate, speech_cooldown)
    assistant.enabled = voice_enabled
    assistant.set_rate(speech_rate)
    assistant.set_cooldown(speech_cooldown)

    detector = get_detector(model_choice, conf_thresh, assistive_filter)
    detector.confidence_threshold = conf_thresh
    detector.filter_assistive_only = assistive_filter

    # App Header
    col_head1, col_head2 = st.columns([3, 1])
    with col_head1:
        st.markdown('<div class="high-contrast-title">AI-Based Smart Vision Assistant</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="high-contrast-subtitle">Intelligent Real-Time Object Recognition, 3-Zone Spatial Positioning & Voice Guidance for Visually Impaired People</div>',
            unsafe_allow_html=True
        )
    with col_head2:
        if st.session_state.camera_running:
            st.success("🟢 Smart Vision Active")
        else:
            st.warning("⚪ Vision System Standby")

    st.markdown("---")

    # Mode Selector
    app_mode = st.radio(
        "Select Operating Mode:",
        ["🎥 Live Video Stream", "📱 Mobile / Web Camera (Cloud & Phone)", "📸 Photo File Inspector"],
        horizontal=True,
        label_visibility="collapsed"
    )

    def generate_smart_scene_summary(detections):
        if not detections:
            return "The camera view is clear. No obstacles or objects are detected in front of you."
        left_items = [d['class'] for d in detections if d['position'] == 'left']
        center_items = [d['class'] for d in detections if d['position'] == 'center']
        right_items = [d['class'] for d in detections if d['position'] == 'right']
        parts = []
        if center_items:
            parts.append(f"Directly in front of you, there is {', '.join(set(center_items))}")
        if left_items:
            parts.append(f"On your left side, there is {', '.join(set(left_items))}")
        if right_items:
            parts.append(f"On your right side, there is {', '.join(set(right_items))}")
        return "Environmental summary: " + ". ".join(parts) + "."

    # Main Grid: Left side Video Feed & Controls; Right side Detection Results & Stats
    left_col, right_col = st.columns([7, 5])

    with left_col:
        # Camera Action Buttons
        btn_col1, btn_col2, btn_col3, btn_col4 = st.columns([1, 1, 1, 1])
        with btn_col1:
            if not st.session_state.camera_running:
                if st.button("▶ Start Camera", use_container_width=True, type="primary"):
                    st.session_state.camera_running = True
                    assistant.speak("Smart Vision Assistant activated. Scanning surroundings.", force=True)
                    st.rerun()
            else:
                if st.button("⏹ Stop Camera", use_container_width=True):
                    st.session_state.camera_running = False
                    assistant.speak("Vision system paused.", force=True)
                    st.rerun()

        with btn_col2:
            if st.button("📢 Announce", use_container_width=True, help="Force immediate voice announcement of current scene"):
                st.session_state.manual_announce_requested = True

        with btn_col3:
            if st.button("🧠 Scene Brief", use_container_width=True, help="Generate full environmental audio summary"):
                summary = generate_smart_scene_summary(st.session_state.last_detections)
                assistant.speak(summary, force=True)

        with btn_col4:
            voice_toggle_label = "🔊 Mute" if voice_enabled else "🔈 Unmute"
            if st.button(voice_toggle_label, use_container_width=True):
                assistant.toggle()
                st.rerun()

        # Alert Placeholder for close proximity warnings
        proximity_alert_placeholder = st.empty()

        # Video / Image Player Container
        frame_window = st.empty()
        status_placeholder = st.empty()

    with right_col:
        st.markdown("### 📊 Detection Statistics")
        stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
        stat_total = stat_col1.empty()
        stat_left = stat_col2.empty()
        stat_center = stat_col3.empty()
        stat_right = stat_col4.empty()

        st.markdown("### 📍 Detected Objects & Locations")
        detection_list_placeholder = st.empty()

        st.markdown("### 💬 Spoken Announcements Log")
        speech_log_placeholder = st.empty()

    # Function to update right-hand metrics and lists
    def update_dashboard_panels(detections):
        total_count = len(detections)
        left_count = sum(1 for d in detections if d["position"] == "left")
        center_count = sum(1 for d in detections if d["position"] == "center")
        right_count = sum(1 for d in detections if d["position"] == "right")

        stat_total.metric("Total Objects", total_count)
        stat_left.metric("Left Zone", left_count)
        stat_center.metric("Center Zone", center_count)
        stat_right.metric("Right Zone", right_count)

        # Proximity obstacle warning
        close_hazards = [d for d in detections if d["position"] == "center" and d["proximity"] == "Close"]
        if close_hazards:
            hazard_names = ", ".join(set([h["class"].upper() for h in close_hazards]))
            proximity_alert_placeholder.error(f"⚠️ PROXIMITY WARNING: {hazard_names} is very close directly in front of you!")
        else:
            proximity_alert_placeholder.empty()

        if detections:
            cards_html = ""
            for det in detections:
                badge_class = f"badge-{det['position']}"
                cards_html += f"""
                <div class="assistive-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-size:1.15rem; font-weight:700; color:#ffffff;">{det['class'].upper()}</span>
                        <span class="{badge_class}">📍 {det['position_label']}</span>
                    </div>
                    <div style="margin-top:6px; font-size:0.92rem; color:#cbd5e1;">
                        <b>Confidence:</b> {det['confidence_pct']}% &nbsp;|&nbsp; 
                        <b>Proximity:</b> {det['proximity']}
                    </div>
                    <div style="margin-top:4px; font-size:0.95rem; color:#38bdf8;">
                        🗣️ <i>"{det['message']}"</i>
                    </div>
                </div>
                """
            detection_list_placeholder.markdown(cards_html, unsafe_allow_html=True)
        else:
            detection_list_placeholder.info("No objects currently in view. Point camera at a person, bottle, chair, or laptop.")

        # Update speech log
        recent_history = assistant.get_recent_history(5)
        if recent_history:
            log_html = "<div style='background:#0f172a; padding:10px 14px; border-radius:8px; border:1px solid #1e293b;'>"
            for item in recent_history:
                log_html += f"<div style='font-size:0.88rem; color:#94a3b8; margin-bottom:4px;'><b style='color:#38bdf8;'>[{item['timestamp']}]</b> {item['text']}</div>"
            log_html += "</div>"
            speech_log_placeholder.markdown(log_html, unsafe_allow_html=True)
        else:
            speech_log_placeholder.markdown("<div style='color:#64748b; font-size:0.9rem;'>No announcements made yet.</div>", unsafe_allow_html=True)

    # Initial render of dashboard panels
    update_dashboard_panels(st.session_state.last_detections)

    # Execution according to selected mode
    if app_mode == "📱 Mobile / Web Camera (Cloud & Phone)":
        st.session_state.camera_running = False
        cam_photo = st.camera_input("📸 Take a snapshot using your phone or laptop camera:")
        if cam_photo is not None:
            try:
                import cv2
                from PIL import Image
                img = Image.open(cam_photo).convert("RGB")
                frame_rgb = np.array(img)
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                annotated_bgr, detections = detector.detect(frame_bgr)
                st.session_state.last_detections = detections
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                frame_window.image(annotated_rgb, channels="RGB", use_container_width=True)
                update_dashboard_panels(detections)

                summary = generate_smart_scene_summary(detections)
                assistant.speak(summary, force=True)
                speak_cloud_audio(summary)
                status_placeholder.success(f"🗣️ **Voice Briefing:** \"{summary}\"")
            except Exception as err:
                st.error(f"Error processing camera snapshot: {err}")
        else:
            frame_window.markdown(
                """
                <div style="border: 2px dashed #475569; border-radius: 12px; height: 280px; display: flex; flex-direction: column; justify-content: center; align-items: center; background: #0f172a; text-align: center; padding: 20px;">
                    <div style="font-size: 2.8rem; margin-bottom: 8px;">📱 👁️</div>
                    <h3 style="color: #f8fafc; margin-bottom: 5px;">Browser Camera Ready</h3>
                    <p style="color: #94a3b8; max-width: 450px;">
                        Click <b>Take Photo</b> above using your phone or browser webcam. AI will analyze the surroundings and speak the results!
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    elif app_mode == "📸 Photo File Inspector":
        st.session_state.camera_running = False
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, PNG) to inspect surrounding objects and receive a voice briefing:",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            try:
                import cv2
                from PIL import Image
                img = Image.open(uploaded_file).convert("RGB")
                frame_rgb = np.array(img)
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                annotated_bgr, detections = detector.detect(frame_bgr)
                st.session_state.last_detections = detections
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                frame_window.image(annotated_rgb, channels="RGB", use_container_width=True)
                update_dashboard_panels(detections)

                summary = generate_smart_scene_summary(detections)
                assistant.speak(summary, force=True)
                speak_cloud_audio(summary)
                status_placeholder.success(f"🗣️ **Voice Briefing:** \"{summary}\"")
            except Exception as err:
                st.error(f"Error processing image: {err}")
        else:
            frame_window.markdown(
                """
                <div style="border: 2px dashed #475569; border-radius: 12px; height: 280px; display: flex; flex-direction: column; justify-content: center; align-items: center; background: #0f172a; text-align: center; padding: 20px;">
                    <div style="font-size: 2.8rem; margin-bottom: 8px;">📸 🔍</div>
                    <h3 style="color: #f8fafc; margin-bottom: 5px;">Smart Photo Inspector Ready</h3>
                    <p style="color: #94a3b8; max-width: 450px;">
                        Upload any photo above to analyze objects, classify their positions (Left, Center, Right), and hear an automated voice briefing.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    elif st.session_state.camera_running:
        try:
            import cv2
            cap = None
            is_file_video = False

            if video_source == "🎬 Demo Simulation Video (Auto-Loop)":
                demo_path = os.path.join(os.path.dirname(__file__), "sample_media", "demo_video.mp4")
                cap = cv2.VideoCapture(demo_path)
                is_file_video = True
            elif video_source == "📁 Upload Video / File":
                if uploaded_video_path and os.path.exists(uploaded_video_path):
                    cap = cv2.VideoCapture(uploaded_video_path)
                    is_file_video = True
                else:
                    st.warning("⚠️ Please upload a valid video file in the sidebar first.")
                    st.session_state.camera_running = False
                    return
            else:
                # Physical Webcam mode: attempt default and AVFoundation backend
                cap = cv2.VideoCapture(camera_index)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)

            if cap is None or not cap.isOpened():
                st.session_state.camera_running = False
                st.error(
                    f"❌ **Webcam Not Accessible (macOS Camera Protection Active)**\n\n"
                    "macOS has blocked video capture permissions for your Terminal / VS Code.\n\n"
                    "**Fix in 3 Steps:**\n"
                    "1. Open **System Settings -> Privacy & Security -> Camera**.\n"
                    "2. Enable toggle for **Visual Studio Code** and **Terminal**.\n"
                    "3. In terminal, run: `tccutil reset Camera`\n\n"
                    "💡 **Instant Alternative:** Change **Video Input Source** in the sidebar to **'🎬 Demo Simulation Video'** to test right now!"
                )
                assistant.speak("Camera permission blocked by macOS. Please enable camera in System Settings or select Demo Simulation Mode.", force=True)
                return

            status_placeholder.info(f"📹 Streaming active ({video_source}). Detecting objects...")
            disconnect_fail_count = 0

            while st.session_state.camera_running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    if is_file_video:
                        # Auto-loop video file
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        disconnect_fail_count += 1
                        # If camera drops frames continuously (~1 second), initiate auto-reconnect
                        if disconnect_fail_count >= 15:
                            status_placeholder.warning("⚠️ Camera connection lost! Attempting auto-reconnect...")
                            assistant.speak("Camera disconnected. Attempting to reconnect.", force=True)
                            cap.release()
                            reconnected = False

                            for attempt in range(1, 6):
                                status_placeholder.info(f"🔄 Reconnecting camera (Attempt {attempt}/5)... Please check cable/USB.")
                                time.sleep(1.2)
                                new_cap = cv2.VideoCapture(camera_index)
                                if not new_cap.isOpened():
                                    new_cap.release()
                                    new_cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)

                                if new_cap.isOpened():
                                    ret_test, _ = new_cap.read()
                                    if ret_test:
                                        cap = new_cap
                                        disconnect_fail_count = 0
                                        reconnected = True
                                        status_placeholder.success("🟢 Camera reconnected successfully!")
                                        assistant.speak("Camera reconnected successfully.", force=True)
                                        time.sleep(0.5)
                                        break
                                    else:
                                        new_cap.release()

                            if not reconnected:
                                st.session_state.camera_running = False
                                status_placeholder.error(
                                    "❌ **Camera Disconnected:** Auto-reconnect timed out.\n\n"
                                    "Plugs loose ya camera switch ho gaya ho toh reconnect karein aur dobara **'▶ Start Camera'** dabayein."
                                )
                                assistant.speak("Camera reconnection failed. Please reconnect camera device.", force=True)
                                return
                        else:
                            time.sleep(0.05)
                            continue
                else:
                    disconnect_fail_count = 0

                # Mirror horizontally for webcam for natural mirror feel
                if not is_file_video:
                    frame = cv2.flip(frame, 1)

                # Run detection and draw 3-zone visual overlay
                annotated_frame, detections = detector.detect(frame)
                st.session_state.last_detections = detections

                # Voice announcements
                if st.session_state.manual_announce_requested:
                    st.session_state.manual_announce_requested = False
                    assistant.manual_announce(detections)
                elif assistant.enabled and detections:
                    assistant.announce_detections(detections)

                # Convert BGR to RGB for Streamlit display
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                frame_window.image(rgb_frame, channels="RGB", use_container_width=True)

                # Update live statistics and cards
                update_dashboard_panels(detections)
                time.sleep(0.02)

            cap.release()
            status_placeholder.empty()

        except Exception as e:
            st.session_state.camera_running = False
            st.error(f"Camera streaming error: {e}")
    else:
        # Placeholder screen when camera is idle
        frame_window.markdown(
            """
            <div style="border: 2px dashed #475569; border-radius: 12px; height: 380px; display: flex; flex-direction: column; justify-content: center; align-items: center; background: #0f172a; text-align: center; padding: 20px;">
                <div style="font-size: 3rem; margin-bottom: 10px;">👁️ 🔊</div>
                <h3 style="color: #f8fafc; margin-bottom: 5px;">Camera Feed is Paused</h3>
                <p style="color: #94a3b8; max-width: 450px;">
                    Click the large <b>▶ Start Camera</b> button above to activate real-time object detection and spatial voice guidance.
                </p>
                <div style="display:flex; gap:15px; margin-top:15px;">
                    <span style="background:#0284c7; color:white; padding:4px 12px; border-radius:6px; font-size:0.85rem; font-weight:bold;">LEFT ZONE</span>
                    <span style="background:#16a34a; color:white; padding:4px 12px; border-radius:6px; font-size:0.85rem; font-weight:bold;">CENTER ZONE</span>
                    <span style="background:#ea580c; color:white; padding:4px 12px; border-radius:6px; font-size:0.85rem; font-weight:bold;">RIGHT ZONE</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


if __name__ == "__main__":
    main()
