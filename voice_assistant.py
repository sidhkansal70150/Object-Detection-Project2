"""
Voice Assistant Module for Visually Impaired Object Detection.
Supports thread-safe, non-blocking text-to-speech with smart cooldowns,
de-duplication, and dual backends (macOS native 'say' and cross-platform pyttsx3).
"""

import os
import sys
import time
import queue
import logging
import platform
import threading
import subprocess
from typing import List, Dict, Any, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VoiceAssistant")


class VoiceAssistant:
    """
    Thread-safe Text-to-Speech assistant designed for real-time assistive vision.
    
    Features:
      - Asynchronous queue: never blocks or slows down video streaming loops.
      - Intelligent cooldown: prevents irritating repetitions of the same object.
      - Spatial phrasing: generates clear natural language descriptions of object locations.
      - Dual TTS backend: macOS native 'say' command (zero latency) with pyttsx3 fallback.
    """

    def __init__(
        self,
        rate: int = 175,
        volume: float = 1.0,
        cooldown_seconds: float = 4.0,
        enabled: bool = True
    ):
        self.rate = rate
        self.volume = max(0.0, min(1.0, volume))
        self.cooldown_seconds = cooldown_seconds
        self.enabled = enabled
        
        # Audio worker queue
        self._speech_queue: queue.Queue = queue.Queue(maxsize=15)
        self._stop_event = threading.Event()
        
        # Cooldown tracker: {(class_name, position): last_spoken_time}
        self._last_spoken_map: Dict[tuple, float] = {}
        self._last_global_speech_time: float = 0.0
        self._global_cooldown: float = 2.0  # Minimum gap between any automatic announcements
        
        # History of recent announcements for UI display
        self.history: List[Dict[str, Any]] = []
        self._history_lock = threading.Lock()
        
        # Determine TTS backend
        self.is_mac = platform.system() == "Darwin"
        self._pyttsx3_engine = None
        self._init_tts_engine()
        
        # Start background worker thread
        self._worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._worker_thread.start()
        logger.info(f"VoiceAssistant initialized (OS: {platform.system()}, Cooldown: {cooldown_seconds}s)")

    def _init_tts_engine(self):
        """Initialize pyttsx3 if not using native macOS 'say' command."""
        # On macOS, native 'say' command is preferred because pyttsx3 Cocoa backend
        # has known GIL/threading conflicts inside OpenCV and Streamlit loops.
        if not self.is_mac:
            try:
                import pyttsx3
                self._pyttsx3_engine = pyttsx3.init()
                self._pyttsx3_engine.setProperty('rate', self.rate)
                self._pyttsx3_engine.setProperty('volume', self.volume)
            except Exception as e:
                logger.warning(f"Could not initialize pyttsx3: {e}. Will attempt fallback.")

    def _speech_worker(self):
        """Background thread worker to process speech requests sequentially without dropping frames."""
        while not self._stop_event.is_set():
            try:
                # Wait for up to 0.5s for new speech items
                item = self._speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            text = item.get("text", "").strip()
            if not text:
                self._speech_queue.task_done()
                continue

            try:
                self._speak_raw(text)
            except Exception as e:
                logger.error(f"Speech execution failed: {e}")
            finally:
                self._speech_queue.task_done()

    def _speak_raw(self, text: str):
        """Execute speech using the best available local engine."""
        if self.is_mac:
            # Native macOS 'say' command is fast, thread-safe, and crystal clear
            try:
                subprocess.run(
                    ["/usr/bin/say", "-r", str(self.rate), text],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                return
            except Exception as e:
                logger.debug(f"macOS 'say' failed, falling back: {e}")

        # pyttsx3 fallback
        if self._pyttsx3_engine is None:
            try:
                import pyttsx3
                self._pyttsx3_engine = pyttsx3.init()
            except Exception:
                pass

        if self._pyttsx3_engine:
            try:
                self._pyttsx3_engine.setProperty('rate', self.rate)
                self._pyttsx3_engine.setProperty('volume', self.volume)
                self._pyttsx3_engine.say(text)
                self._pyttsx3_engine.runAndWait()
            except Exception as err:
                logger.error(f"pyttsx3 speak failed: {err}")

    def speak(self, text: str, force: bool = False):
        """Queue a text message to be spoken asynchronously."""
        if not self.enabled and not force:
            return

        # Record in history
        with self._history_lock:
            self.history.insert(0, {
                "timestamp": time.strftime("%H:%M:%S"),
                "text": text,
                "forced": force
            })
            if len(self.history) > 30:
                self.history.pop()

        # Prevent queue overflow (clear older unsaid items if backing up)
        if self._speech_queue.full():
            try:
                self._speech_queue.get_nowait()
            except queue.Empty:
                pass

        try:
            self._speech_queue.put_nowait({"text": text, "force": force})
        except queue.Full:
            pass

    def announce_detections(self, detections: List[Dict[str, Any]], force: bool = False):
        """
        Evaluate current detected objects, apply spatial wording & cooldown logic,
        and speak the results.
        
        Args:
            detections: List of detection dicts containing 'class', 'position', 'confidence'.
            force: If True, bypass cooldowns and announce immediately (e.g. manual button click).
        """
        if not self.enabled and not force:
            return

        if not detections:
            if force:
                self.speak("No objects detected in front of the camera.", force=True)
            return

        now = time.time()

        # Check global throttle (avoid talking over itself in auto mode)
        if not force and (now - self._last_global_speech_time) < self._global_cooldown:
            return

        # Filter detections based on individual cooldown
        eligible_items = []
        for det in detections:
            cls_name = det.get("class", "object")
            position = det.get("position", "center")
            key = (cls_name, position)

            last_time = self._last_spoken_map.get(key, 0.0)
            if force or (now - last_time >= self.cooldown_seconds):
                eligible_items.append(det)
                self._last_spoken_map[key] = now

        if not eligible_items:
            return

        # Construct natural language speech
        phrases = []
        for det in eligible_items:
            cls_name = det.get("class", "object")
            pos = det.get("position", "center")
            
            # Natural phrasing based on position
            if pos == "left":
                phrases.append(f"{cls_name} on your left")
            elif pos == "right":
                phrases.append(f"{cls_name} on your right")
            else:
                phrases.append(f"{cls_name} in the center")

        # Combine into smooth sentence
        if len(phrases) == 1:
            announcement = f"{phrases[0].capitalize()}."
        elif len(phrases) == 2:
            announcement = f"{phrases[0].capitalize()}, and {phrases[1]}."
        else:
            first_part = ", ".join([p.capitalize() for p in phrases[:-1]])
            announcement = f"{first_part}, and {phrases[-1]}."

        self._last_global_speech_time = now
        self.speak(announcement, force=force)

    def manual_announce(self, detections: List[Dict[str, Any]]):
        """Manually trigger immediate announcement of all detected items."""
        self.announce_detections(detections, force=True)

    def toggle(self, state: Optional[bool] = None) -> bool:
        """Toggle or set voice ON/OFF state."""
        if state is None:
            self.enabled = not self.enabled
        else:
            self.enabled = state
        return self.enabled

    def set_rate(self, rate: int):
        """Update speech rate."""
        self.rate = int(rate)

    def set_cooldown(self, seconds: float):
        """Update announcement cooldown in seconds."""
        self.cooldown_seconds = float(seconds)

    def get_recent_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent announcements thread-safely."""
        with self._history_lock:
            return list(self.history[:limit])

    def stop(self):
        """Gracefully stop background thread."""
        self._stop_event.set()
        try:
            self._speech_queue.put_nowait({"text": ""})
        except queue.Full:
            pass


# Standalone quick test
if __name__ == "__main__":
    print("Testing VoiceAssistant...")
    va = VoiceAssistant(rate=180, cooldown_seconds=2.0)
    va.speak("AI Vision Voice Assistant initialized successfully.", force=True)
    time.sleep(2)
    sample_detections = [
        {"class": "person", "position": "left", "confidence": 0.92},
        {"class": "bottle", "position": "center", "confidence": 0.85},
    ]
    va.announce_detections(sample_detections, force=True)
    time.sleep(3)
    va.stop()
    print("Test completed.")
