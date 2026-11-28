"""
Standalone Desktop OpenCV Application for Live Object Detection & Voice Assistance.
Optimized for classroom presentations, viva demonstrations, and high-FPS local execution.
"""

import os
import sys
import time
import argparse
import logging
import cv2
import numpy as np

from detector import ObjectDetector, ZONE_COLORS
from voice_assistant import VoiceAssistant

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("OpenCVApp")


def run_opencv_app(
    camera_index: int = 0,
    model_name: str = "yolov8n.pt",
    conf_threshold: float = 0.45,
    cooldown_seconds: float = 4.0,
    voice_enabled: bool = True
):
    print("\n" + "=" * 65)
    print("  AI-BASED SMART VISION ASSISTANT FOR VISUALLY IMPAIRED PEOPLE")
    print("=" * 65)
    print("Keyboard Controls:")
    print("  [Q] or [ESC] : Quit application")
    print("  [V]          : Toggle Voice Announcements ON / OFF")
    print("  [A]          : Manually Announce all detected objects now")
    print("  [SPACE]      : Pause / Resume live detection")
    print("  [F]          : Toggle Assistive-only vs All COCO objects")
    print("  [C]          : Switch to next camera index")
    print("=" * 65 + "\n")

    # Initialize Voice Assistant
    assistant = VoiceAssistant(
        rate=175,
        cooldown_seconds=cooldown_seconds,
        enabled=voice_enabled
    )
    assistant.speak("Voice Assistant started. Initializing camera feed.", force=True)

    # Initialize Object Detector
    detector = ObjectDetector(
        model_name=model_name,
        confidence_threshold=conf_threshold,
        filter_assistive_only=False
    )

    # Open Camera or Fallback to Demo Video
    is_video_file = False
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        demo_path = os.path.join(os.path.dirname(__file__), "sample_media", "demo_video.mp4")
        if os.path.exists(demo_path):
            print("\n[!] Physical webcam not accessible (macOS Camera Permission required).")
            print("[*] Automatically falling back to Interactive Demo Simulation Video...")
            cap = cv2.VideoCapture(demo_path)
            is_video_file = True
            assistant.speak("Webcam locked. Starting demonstration video feed.", force=True)
        else:
            logger.error(f"Failed to open camera at index {camera_index}.")
            print("\n[!] Camera Access Error: Could not connect to camera.")
            print("[i] Troubleshooting:")
            print("    1. On macOS: Check System Settings -> Privacy & Security -> Camera.")
            print("    2. Try running with --camera 1 or --camera 2 if using an external webcam.")
            assistant.speak("Camera could not be opened. Please check camera permissions.", force=True)
            return

    # Set camera resolution (standard 720p or 640x480)
    if not is_video_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "AI Smart Vision Assistant - Live Detection & Voice Guidance"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1024, 600)

    is_paused = False
    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0.0

    last_subtitle = "System ready. Point camera at objects."
    subtitle_time = time.time()
    failed_disconnect_frames = 0

    try:
        while True:
            if not is_paused:
                ret, frame = cap.read()
                if not ret or frame is None:
                    if is_video_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    
                    failed_disconnect_frames += 1
                    if failed_disconnect_frames >= 20:  # ~1 sec of continuous lost frames
                        logger.warning("Camera disconnected. Attempting auto-reconnect...")
                        assistant.speak("Camera disconnected. Trying to reconnect.", force=True)

                        # Render disconnected screen on OpenCV window
                        disc_screen = np.zeros((600, 1024, 3), dtype=np.uint8)
                        cv2.putText(disc_screen, "CAMERA DISCONNECTED - ATTEMPTING RECONNECT...", (120, 290),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
                        cv2.putText(disc_screen, "Please check USB cable or camera toggle. Retrying (1 to 5)...", (180, 340),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                        cv2.imshow(window_name, disc_screen)
                        cv2.waitKey(500)

                        cap.release()
                        reconnected = False
                        for attempt in range(1, 6):
                            time.sleep(1.2)
                            new_cap = cv2.VideoCapture(camera_index)
                            if not new_cap.isOpened():
                                new_cap.release()
                                new_cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
                            if new_cap.isOpened():
                                t_ret, _ = new_cap.read()
                                if t_ret:
                                    cap = new_cap
                                    failed_disconnect_frames = 0
                                    reconnected = True
                                    assistant.speak("Camera reconnected successfully.", force=True)
                                    break
                                else:
                                    new_cap.release()

                        if not reconnected:
                            print("\n[!] Camera could not be reconnected. Press Q to exit.")
                            assistant.speak("Camera disconnected and could not be recovered.", force=True)
                            failed_disconnect_frames = 0

                    time.sleep(0.05)
                    continue

                # Reset on good frame
                failed_disconnect_frames = 0

                # Mirror frame horizontally for intuitive mirror view (webcam only)
                if not is_video_file:
                    frame = cv2.flip(frame, 1)

                # Run detection and draw 3-zone overlays
                annotated_frame, detections = detector.detect(frame)

                # Process voice announcements
                if assistant.enabled and detections:
                    assistant.announce_detections(detections)

                # Update recent announcement text for subtitle bar
                history = assistant.get_recent_history(1)
                if history:
                    last_subtitle = history[0]["text"]
                    subtitle_time = time.time()

                # FPS calculation
                fps_frame_count += 1
                now = time.time()
                if (now - fps_start_time) >= 1.0:
                    fps = fps_frame_count / (now - fps_start_time)
                    fps_frame_count = 0
                    fps_start_time = now

                # Draw top status bar
                h, w = annotated_frame.shape[:2]
                status_bar_h = 35
                overlay = annotated_frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, status_bar_h), (25, 25, 25), -1)
                cv2.addWeighted(overlay, 0.75, annotated_frame, 0.25, 0, annotated_frame)

                font = cv2.FONT_HERSHEY_SIMPLEX
                # Status badges
                voice_status = "VOICE: ON" if assistant.enabled else "VOICE: MUTED"
                voice_color = (80, 255, 80) if assistant.enabled else (80, 80, 255)
                
                cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (15, 24), font, 0.6, (0, 255, 255), 2)
                cv2.putText(annotated_frame, f"Objects: {len(detections)}", (140, 24), font, 0.6, (255, 255, 255), 2)
                cv2.putText(annotated_frame, voice_status, (290, 24), font, 0.6, voice_color, 2)
                mode_str = "FILTER: ASSISTIVE" if detector.filter_assistive_only else "FILTER: ALL COCO"
                cv2.putText(annotated_frame, mode_str, (w - 260, 24), font, 0.55, (200, 200, 200), 1)

                # Bottom Subtitle Bar (spoken text visualization for accessibility)
                if (time.time() - subtitle_time) < 6.0 and last_subtitle:
                    sub_h = 42
                    sub_overlay = annotated_frame.copy()
                    cv2.rectangle(sub_overlay, (0, h - 80), (w, h - 38), (10, 10, 10), -1)
                    cv2.addWeighted(sub_overlay, 0.75, annotated_frame, 0.25, 0, annotated_frame)
                    sub_text = f"Spoken: \"{last_subtitle}\""
                    cv2.putText(annotated_frame, sub_text, (20, h - 52), font, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

                display_img = annotated_frame
            else:
                # Paused screen indicator
                display_img = annotated_frame.copy()
                cv2.putText(display_img, "PAUSED - PRESS SPACE TO RESUME", (int(w/2 - 220), int(h/2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow(window_name, display_img)

            # Keyboard handler
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                break
            elif key == ord(' '):  # SPACE
                is_paused = not is_paused
            elif key == ord('v'):  # 'v' toggle voice
                new_state = assistant.toggle()
                status_msg = "Voice enabled." if new_state else "Voice muted."
                assistant.speak(status_msg, force=True)
            elif key == ord('a'):  # 'a' manual announce
                if detections:
                    assistant.manual_announce(detections)
                else:
                    assistant.speak("No objects currently in view.", force=True)
            elif key == ord('f'):  # 'f' toggle filter
                detector.filter_assistive_only = not detector.filter_assistive_only
                filt_msg = "Assistive filter active." if detector.filter_assistive_only else "Detecting all objects."
                assistant.speak(filt_msg, force=True)
            elif key == ord('c'):  # 'c' switch camera
                camera_index = (camera_index + 1) % 3
                cap.release()
                cap = cv2.VideoCapture(camera_index)

    except KeyboardInterrupt:
        pass
    finally:
        assistant.speak("Shutting down.", force=True)
        time.sleep(0.5)
        cap.release()
        cv2.destroyAllWindows()
        assistant.stop()
        print("\n[✓] Application closed gracefully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live AI Object Detection and Voice Assistant for Visually Impaired")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model path or name (default: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold (default: 0.45)")
    parser.add_argument("--cooldown", type=float, default=4.0, help="Speech cooldown in seconds (default: 4.0)")
    parser.add_argument("--no-voice", action="store_true", help="Start with voice muted")
    args = parser.parse_args()

    run_opencv_app(
        camera_index=args.camera,
        model_name=args.model,
        conf_threshold=args.conf,
        cooldown_seconds=args.cooldown,
        voice_enabled=not args.no_voice
    )
