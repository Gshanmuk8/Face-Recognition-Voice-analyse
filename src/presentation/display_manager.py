import cv2
import time
import logging
from typing import List, Dict, Any, Tuple
import numpy as np

from src.domain.face_tracker import TrackedFace
from src.domain.face_engine import FaceBoundingBox

logger = logging.getLogger("FaceRecognitionSystem")

class DisplayManager:
    """
    Renders high-quality visual annotations on top of the webcam feed.
    Highlights recognized individuals, unnamed visitors, liveness indicators,
    and displays system status telemetry.
    """
    
    # Premium Color Palette (BGR)
    COLOR_PRIMARY = (235, 156, 43)    # Bright Teal/Cyan
    COLOR_VISITOR = (41, 196, 255)    # Gold / Warm Orange
    COLOR_WARNING = (71, 71, 240)     # Vibrant Red
    COLOR_TEXT = (255, 255, 255)      # White
    COLOR_BOX_BG = (40, 40, 40)       # Dark Gray
    COLOR_SUCCESS = (100, 220, 100)   # Light Green
    
    def __init__(self, config_manager):
        self.cfg = config_manager
        
        self._last_time = time.time()
        self._fps = 0.0
        self._fps_smoothing = 0.9  # Exponential moving average factor
        
    def draw_overlay(
        self, 
        frame: np.ndarray, 
        tracked_faces: List[TrackedFace], 
        identities: Dict[int, Tuple[str, float, bool, int, str]], 
        system_status: str,
        backend_name: str
    ) -> np.ndarray:
        """
        Draws boxes, labels, and system status onto the BGR frame.
        
        Args:
            frame: OpenCV BGR frame (will be modified)
            tracked_faces: List of TrackedFace objects from the tracker
            identities: Dict mapping tracker_id -> (name, confidence, is_named, seen_count, last_seen_str)
            system_status: String describing current pipeline FSM state
            backend_name: Active detection/recognition engine description
            
        Returns:
            Annotated BGR frame
        """
        # Calculate FPS
        current_time = time.time()
        time_diff = current_time - self._last_time
        self._last_time = current_time
        if time_diff > 0:
            current_fps = 1.0 / time_diff
            self._fps = (self._fps_smoothing * self._fps) + ((1.0 - self._fps_smoothing) * current_fps)
            
        # 1. Draw Bounding Boxes and Labels for each face
        for trk in tracked_faces:
            identity = identities.get(trk.tracker_id)
            
            if identity:
                name, confidence, is_named, seen_count, last_seen_str = identity
            else:
                name, confidence, is_named, seen_count, last_seen_str = (
                    f"Visitor #{trk.tracker_id}", 
                    0.0, 
                    False, 
                    1, 
                    "Just now"
                )
                
            bbox = trk.bbox
            
            # Determine color scheme
            if "spoof" in name.lower() or "suspicious" in name.lower():
                color = self.COLOR_WARNING
            elif is_named:
                color = self.COLOR_SUCCESS
            else:
                color = self.COLOR_VISITOR
                
            # Draw premium bounding box (double thin lines + corner accents)
            self._draw_luxury_bbox(frame, bbox, color)
            
            # Formulate label strings
            if is_named:
                label_name = f"{name} ({int(confidence * 100)}%)"
                label_seen = f"Seen {seen_count}x | Last: {last_seen_str}"
            else:
                label_name = name
                label_seen = f"Seen {seen_count}x | Unregistered"
                
            # Draw label panel
            self._draw_label_panel(frame, bbox, label_name, label_seen, color)
            
        # 2. Draw System Status Dashboard (top-left)
        self._draw_dashboard(frame, system_status, backend_name)
        
        return frame

    def _draw_luxury_bbox(self, frame: np.ndarray, bbox: FaceBoundingBox, color: Tuple[int, int, int]) -> None:
        """Draws a sleek bounding box with thick corner brackets and thin borders."""
        top, right, bottom, left = bbox.top, bbox.right, bbox.bottom, bbox.left
        h, w, _ = frame.shape
        
        # Ensure within bounds
        top, left = max(0, top), max(0, left)
        bottom, right = min(h, bottom), min(w, right)
        
        # 1. Draw thin outer border
        cv2.rectangle(frame, (left, top), (right, bottom), color, 1, cv2.LINE_AA)
        
        # 2. Draw thick corner brackets
        line_len = min(20, int(bbox.width * 0.15))
        thickness = 3
        
        # Top-Left Corner
        cv2.line(frame, (left, top), (left + line_len, top), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (left, top), (left, top + line_len), color, thickness, cv2.LINE_AA)
        
        # Top-Right Corner
        cv2.line(frame, (right, top), (right - line_len, top), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (right, top), (right, top + line_len), color, thickness, cv2.LINE_AA)
        
        # Bottom-Left Corner
        cv2.line(frame, (left, bottom), (left + line_len, bottom), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (left, bottom), (left, bottom - line_len), color, thickness, cv2.LINE_AA)
        
        # Bottom-Right Corner
        cv2.line(frame, (right, bottom), (right - line_len, bottom), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (right, bottom), (right, bottom - line_len), color, thickness, cv2.LINE_AA)

    def _draw_label_panel(
        self, 
        frame: np.ndarray, 
        bbox: FaceBoundingBox, 
        line1: str, 
        line2: str, 
        accent_color: Tuple[int, int, int]
    ) -> None:
        """Draws a semi-transparent text box below the face bounding box."""
        top, right, bottom, left = bbox.top, bbox.right, bbox.bottom, bbox.left
        h, w, _ = frame.shape
        
        # Put labels below box, or above if there's no room below
        panel_height = 40
        if bottom + panel_height < h:
            y_start = bottom + 2
        else:
            y_start = max(0, top - panel_height - 2)
            
        x_start = left
        x_end = right
        
        # Ensure panel width is adequate for text
        min_width = 160
        if x_end - x_start < min_width:
            x_end = min(w, x_start + min_width)
            
        # Draw background panel with semi-transparency
        sub_img = frame[y_start:y_start + panel_height, x_start:x_end]
        if sub_img.size > 0:
            black_rect = np.zeros(sub_img.shape, dtype=np.uint8)
            # Fill panel with dark gray
            black_rect[:] = self.COLOR_BOX_BG
            # Blend original and black rect
            res = cv2.addWeighted(sub_img, 0.4, black_rect, 0.6, 0)
            frame[y_start:y_start + panel_height, x_start:x_end] = res
            
        # Draw accent left stripe
        cv2.line(frame, (x_start, y_start), (x_start, y_start + panel_height), accent_color, 2, cv2.LINE_AA)
        
        # Draw text lines
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            frame, 
            line1, 
            (x_start + 6, y_start + 16), 
            font, 
            0.45, 
            self.COLOR_TEXT, 
            1, 
            cv2.LINE_AA
        )
        cv2.putText(
            frame, 
            line2, 
            (x_start + 6, y_start + 32), 
            font, 
            0.35, 
            (170, 170, 170), 
            1, 
            cv2.LINE_AA
        )

    def _draw_dashboard(self, frame: np.ndarray, system_status: str, backend_name: str) -> None:
        """Draws the system dashboard overlay in the top-left corner."""
        h, w, _ = frame.shape
        
        panel_w = 230
        panel_h = 75
        
        # Background
        sub_img = frame[10:10+panel_h, 10:10+panel_w]
        if sub_img.size > 0:
            black_rect = np.zeros(sub_img.shape, dtype=np.uint8)
            black_rect[:] = self.COLOR_BOX_BG
            res = cv2.addWeighted(sub_img, 0.3, black_rect, 0.7, 0)
            frame[10:10+panel_h, 10:10+panel_w] = res
            
        # Draw border
        cv2.rectangle(frame, (10, 10), (10+panel_w, 10+panel_h), (80, 80, 80), 1, cv2.LINE_AA)
        
        # Draw green indicator stripe on dashboard
        cv2.line(frame, (10, 10), (10, 10+panel_h), self.COLOR_PRIMARY, 3, cv2.LINE_AA)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Titles
        cv2.putText(frame, "ASSISTANT DASHBOARD", (18, 25), font, 0.4, self.COLOR_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(
            frame, 
            f"FPS: {self._fps:.1f}", 
            (10 + panel_w - 70, 25), 
            font, 
            0.4, 
            self.COLOR_TEXT, 
            1, 
            cv2.LINE_AA
        )
        
        # Telemetry fields
        cv2.putText(
            frame, 
            f"Engine: {backend_name}", 
            (18, 43), 
            font, 
            0.38, 
            (200, 200, 200), 
            1, 
            cv2.LINE_AA
        )
        
        # Color code status
        status_color = self.COLOR_TEXT
        if "listening" in system_status.lower() or "confirm" in system_status.lower():
            status_color = self.COLOR_VISITOR
        elif "enrolling" in system_status.lower() or "saving" in system_status.lower():
            status_color = self.COLOR_SUCCESS
            
        cv2.putText(
            frame, 
            f"Status: {system_status}", 
            (18, 62), 
            font, 
            0.38, 
            status_color, 
            1, 
            cv2.LINE_AA
        )
        
        # Render a subtle keyboard tip if in idle status
        if "idle" in system_status.lower() or "ready" in system_status.lower():
            cv2.putText(
                frame, 
                "Press 'q' to quit | 'k' to enroll manually", 
                (15, h - 15), 
                font, 
                0.38, 
                (150, 150, 150), 
                1, 
                cv2.LINE_AA
            )
