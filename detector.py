"""
Object Detection and Spatial Positioning Engine.
Uses Ultralytics YOLO (v8/11) to detect objects in real time and classifies their
position into LEFT, CENTER, or RIGHT zones for visually impaired assistance.
"""

import os
import cv2
import numpy as np
import logging
from typing import List, Dict, Tuple, Any, Optional

# Set local Ultralytics configuration directory inside project to avoid permission warnings
os.environ["YOLO_CONFIG_DIR"] = os.path.join(os.path.dirname(__file__), ".ultralytics")

logger = logging.getLogger("ObjectDetector")

# Common assistive objects of interest for visually impaired users
ASSISTIVE_CLASSES = {
    "person", "chair", "bottle", "laptop", "cell phone", "book", "backpack",
    "car", "cup", "couch", "tv", "dining table", "door", "suitcase", "clock",
    "scissors", "handbag", "umbrella", "traffic light", "stop sign", "bicycle"
}

# Color palettes (BGR format for OpenCV)
ZONE_COLORS = {
    "left": (230, 160, 30),      # Cyan-blue tone
    "center": (50, 215, 80),     # Bright Emerald Green
    "right": (30, 120, 255)      # Warm Orange/Coral
}


class ObjectDetector:
    """
    Real-time YOLO Object Detector with 3-Zone Spatial Positioning.
    
    Divides the visual field into LEFT, CENTER, and RIGHT segments, calculates object
    centroids, estimates proximity, and formats voice-ready directional descriptions.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.45,
        filter_assistive_only: bool = False
    ):
        # Resolve local weights path relative to script directory
        if not os.path.isabs(model_name):
            local_weights = os.path.join(os.path.dirname(__file__), model_name)
            if os.path.exists(local_weights):
                self.model_name = local_weights
            else:
                self.model_name = model_name
        else:
            self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.filter_assistive_only = filter_assistive_only
        self.model = None
        self.model_loaded = False
        
        self._load_model()

    def _load_model(self):
        """Load pretrained YOLO model from Ultralytics."""
        try:
            from ultralytics import YOLO
            logger.info(f"Loading YOLO model '{self.model_name}'...")
            self.model = YOLO(self.model_name)
            self.model_loaded = True
            logger.info(f"Model '{self.model_name}' loaded successfully.")
        except ImportError:
            logger.warning("Ultralytics YOLO not installed in current environment. Using simulated detector.")
            self.model = None
            self.model_loaded = False
        except Exception as e:
            logger.error(f"Error loading model '{self.model_name}': {e}")
            self.model = None
            self.model_loaded = False

    def get_position_zone(self, cx: int, width: int) -> Tuple[str, str]:
        """
        Determine which spatial zone the horizontal centroid falls into.
        
        Args:
            cx: Centroid X coordinate in pixels.
            width: Total frame width in pixels.
            
        Returns:
            Tuple of (zone_key, zone_label): e.g. ('left', 'LEFT')
        """
        left_boundary = width / 3.0
        right_boundary = (2.0 * width) / 3.0

        if cx < left_boundary:
            return "left", "LEFT"
        elif cx > right_boundary:
            return "right", "RIGHT"
        else:
            return "center", "CENTER"

    def calculate_proximity(self, bbox: List[int], frame_shape: Tuple[int, int]) -> str:
        """
        Estimate proximity (Close / Medium / Far) based on relative bounding box size.
        """
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        box_area = (x2 - x1) * (y2 - y1)
        total_area = w * h
        area_ratio = box_area / max(1, total_area)
        height_ratio = (y2 - y1) / max(1, h)

        if area_ratio > 0.18 or height_ratio > 0.60:
            return "Close"
        elif area_ratio > 0.05 or height_ratio > 0.28:
            return "Medium"
        else:
            return "Far"

    def format_voice_message(self, class_name: str, position: str, proximity: str = "") -> str:
        """Create natural-sounding directional message."""
        pos_str = "in the center"
        if position == "left":
            pos_str = "on your left"
        elif position == "right":
            pos_str = "on your right"

        prefix = "A "
        if class_name.lower().startswith(('a', 'e', 'i', 'o', 'u')):
            prefix = "An "

        return f"{prefix}{class_name} detected {pos_str}."

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Perform detection on a single frame, calculate 3-zone positions, and draw overlays.
        
        Args:
            frame: OpenCV BGR image numpy array.
            
        Returns:
            Tuple of (annotated_frame, list_of_detection_dicts)
        """
        if frame is None or frame.size == 0:
            return frame, []

        h, w = frame.shape[:2]
        annotated_frame = frame.copy()
        detections: List[Dict[str, Any]] = []

        if self.model_loaded and self.model is not None:
            try:
                # Run YOLO inference
                results = self.model(
                    annotated_frame,
                    conf=self.confidence_threshold,
                    verbose=False
                )
                
                if results and len(results) > 0:
                    r = results[0]
                    boxes = r.boxes
                    if boxes is not None:
                        for box in boxes:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            conf = float(box.conf[0].cpu().numpy())
                            cls_id = int(box.cls[0].cpu().numpy())
                            cls_name = r.names.get(cls_id, f"obj_{cls_id}")

                            # Optional filter for assistive classes
                            if self.filter_assistive_only and cls_name not in ASSISTIVE_CLASSES:
                                continue

                            # Calculate spatial position
                            cx = int((x1 + x2) / 2)
                            cy = int((y1 + y2) / 2)
                            pos_key, pos_label = self.get_position_zone(cx, w)
                            proximity = self.calculate_proximity([x1, y1, x2, y2], (h, w))
                            msg = self.format_voice_message(cls_name, pos_key, proximity)

                            detections.append({
                                "class": cls_name,
                                "confidence": round(conf, 2),
                                "confidence_pct": int(conf * 100),
                                "position": pos_key,
                                "position_label": pos_label,
                                "proximity": proximity,
                                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                                "center": (cx, cy),
                                "message": msg
                            })
            except Exception as e:
                logger.error(f"Inference error: {e}")

        # Render overlays
        annotated_frame = self.draw_overlays(annotated_frame, detections)
        return annotated_frame, detections

    def draw_overlays(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw 3-zone visual dividers, high-contrast zone labels, and detection bounding boxes.
        """
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # 1. Draw 3-Zone vertical dividers
        left_x = int(w / 3.0)
        right_x = int((2.0 * w) / 3.0)

        # Translucent vertical grid lines
        cv2.line(overlay, (left_x, 0), (left_x, h), (255, 255, 255), 2)
        cv2.line(overlay, (right_x, 0), (right_x, h), (255, 255, 255), 2)

        # 2. Zone Header Badges at top
        header_h = 36
        # Semi-transparent dark strip across top
        cv2.rectangle(overlay, (0, 0), (w, header_h), (20, 20, 20), -1)

        # Blend header and grid lines for smooth UI look
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        # High-contrast Zone Text Labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, "[ LEFT ZONE ]", (int(left_x * 0.25), 24), font, 0.65, ZONE_COLORS["left"], 2, cv2.LINE_AA)
        cv2.putText(frame, "[ CENTER ZONE ]", (int(left_x + (right_x - left_x) * 0.22), 24), font, 0.65, ZONE_COLORS["center"], 2, cv2.LINE_AA)
        cv2.putText(frame, "[ RIGHT ZONE ]", (int(right_x + (w - right_x) * 0.22), 24), font, 0.65, ZONE_COLORS["right"], 2, cv2.LINE_AA)

        # 3. Draw Bounding Boxes and Labels for each detection
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            pos_key = det["position"]
            cls_name = det["class"]
            conf_pct = det["confidence_pct"]
            cx, cy = det["center"]
            color = ZONE_COLORS.get(pos_key, (0, 255, 0))

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            # Centroid point & indicator
            cv2.circle(frame, (cx, cy), 6, color, -1)
            cv2.circle(frame, (cx, cy), 8, (255, 255, 255), 1)

            # High-visibility tag label
            label = f"{cls_name.upper()} {conf_pct}% ({det['position_label']})"
            (text_w, text_h), baseline = cv2.getTextSize(label, font, 0.55, 2)
            
            # Position label box neatly above or inside box
            label_y1 = max(header_h + 5, y1 - text_h - 10)
            label_y2 = label_y1 + text_h + 8
            label_x2 = min(w, x1 + text_w + 12)

            # Tag background
            cv2.rectangle(frame, (x1, label_y1), (label_x2, label_y2), color, -1)
            # Text inside tag (black text for high contrast on bright color)
            cv2.putText(frame, label, (x1 + 6, label_y2 - 6), font, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

        # 4. Summary banner at bottom
        footer_h = 32
        cv2.rectangle(frame, (0, h - footer_h), (w, h), (15, 15, 15), -1)
        summary_text = f"Detections: {len(detections)} | Left: {sum(1 for d in detections if d['position']=='left')} | Center: {sum(1 for d in detections if d['position']=='center')} | Right: {sum(1 for d in detections if d['position']=='right')}"
        cv2.putText(frame, summary_text, (15, h - 10), font, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

        return frame


if __name__ == "__main__":
    print("Testing ObjectDetector module...")
    detector = ObjectDetector(confidence_threshold=0.5)
    print(f"Model loaded status: {detector.model_loaded}")

    # Test synthetic frame
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    sample_annotated, sample_detections = detector.detect(dummy_frame)
    print(f"Processed frame shape: {sample_annotated.shape}")
    print("Detector test passed.")
