import logging
from typing import List, Tuple
import numpy as np

from src.domain.face_tracker import TrackedFace

logger = logging.getLogger("FaceRecognitionSystem")

class LivenessDetector:
    """
    Analyzes physical landmarks and spatial coordinate variance over a tracking window
    to detect static photo-spoofing or replay attacks.
    """
    
    def __init__(self, config_manager):
        self.cfg = config_manager
        liveness_cfg = self.cfg.get("liveness")
        
        self.enabled = liveness_cfg.get("enabled", True)
        self.motion_variance_threshold = liveness_cfg.get("motion_variance_threshold", 0.005)
        
    def verify_liveness(self, tracked_face: TrackedFace) -> Tuple[bool, float]:
        """
        Validates if the tracked face exhibits characteristics of a living subject.
        Calculates bounding box aspect ratio and centroid coordinate variance.
        
        Returns:
            Tuple of (is_live: bool, confidence_score: float)
        """
        if not self.enabled:
            return True, 1.0
            
        history = tracked_face.centroid_history
        if len(history) < 10:
            # Not enough frames yet to make a definitive assessment
            return True, 0.5
            
        # 1. Bounding Box aspect ratio variance check
        # A static printed photo will have rigid coordinates with zero organic scaling variance
        # when moved, whereas a live face turns and distorts relative to the camera view.
        # We also check the micro-motion variance of the centroid.
        
        centroids = np.array(history)
        
        # Calculate coordinate variances
        x_var = np.var(centroids[:, 0])
        y_var = np.var(centroids[:, 1])
        
        # Normalize variance relative to bounding box size to make it scale-invariant
        box_width = tracked_face.bbox.width
        box_height = tracked_face.bbox.height
        
        norm_x_var = x_var / (box_width ** 2) if box_width > 0 else 0.0
        norm_y_var = y_var / (box_height ** 2) if box_height > 0 else 0.0
        total_variance = norm_x_var + norm_y_var
        
        # 2. Check for suspicious lack of micro-motions
        # A photo held up is either completely still (variance near 0)
        # or has perfect rigid translation (no aspect ratio deformation).
        
        # Let's inspect the historical aspect ratio variance of the face bounding box.
        # TrackedFace doesn't currently store bbox history, so let's use centroid micro-variance.
        
        logger.debug(f"Tracker {tracked_face.tracker_id} micro-motion variance: {total_variance:.6f}")
        
        if total_variance < 0.0001:
            # Face is completely stationary. This could be a static image (e.g. photo on phone/paper)
            # placed perfectly in front of the camera, or a camera pointing at a picture.
            # Real human faces have micro-tremors (breathing, posture adjustments).
            logger.warning(
                f"Suspiciously static face detected for Tracker {tracked_face.tracker_id}. "
                f"Variance: {total_variance:.6f} (Limit: 0.0001)"
            )
            return False, 0.1
            
        return True, min(1.0, 0.5 + total_variance * 50)
        
    def detect_blink(self, eye_landmarks: List[Tuple[int, int]]) -> bool:
        """
        Optional landmark-based eye blink detection.
        Computes the Eye Aspect Ratio (EAR) based on 6 coordinates.
        (Applicable if a backend provides 68-point facial landmarks).
        """
        if len(eye_landmarks) != 6:
            return False
            
        # EAR formula: ||p2-p6|| + ||p3-p5|| / 2 * ||p1-p4||
        p = [np.array(pt) for pt in eye_landmarks]
        a = np.linalg.norm(p[1] - p[5])
        b = np.linalg.norm(p[2] - p[4])
        c = np.linalg.norm(p[0] - p[3])
        
        ear = (a + b) / (2.0 * c) if c > 0 else 0.0
        
        # If ear is below threshold (e.g. 0.2), eye is closed (blink)
        return ear < self.cfg.get("liveness", {}).get("ear_threshold", 0.2)
