import logging
from typing import List
import numpy as np

# Lazy import to prevent crash at load-time if dlib/face_recognition is not installed
face_recognition = None

from src.domain.face_engine import FaceEngine, FaceBoundingBox, FaceDetectionResult

logger = logging.getLogger("FaceRecognitionSystem")

class DlibFaceEngine(FaceEngine):
    """
    Implements the FaceEngine interface using the dlib-based `face_recognition` library.
    Primary choice for high accuracy under standard lighting conditions.
    """
    
    def __init__(self, config_manager):
        global face_recognition
        if face_recognition is None:
            import face_recognition as fr
            face_recognition = fr
            
        self.cfg = config_manager
        rec_cfg = self.cfg.get("face_recognition")
        
        # Determine detection model: "hog" (CPU fast) or "cnn" (GPU accurate)
        self.detection_model = rec_cfg.get("model", "hog")
        self.upsample_times = rec_cfg.get("upsample_times", 1)
        self.num_jitters = rec_cfg.get("num_jitters", 1)
        
        # Test model loading
        logger.info(f"DlibFaceEngine initialized (Model: {self.detection_model})")

    def detect_faces(self, frame: np.ndarray) -> List[FaceBoundingBox]:
        """Detects face positions in BGR frame."""
        # Convert BGR (OpenCV default) to RGB (face_recognition expects RGB)
        rgb_frame = frame[:, :, ::-1]
        
        try:
            # face_locations returns list of (top, right, bottom, left)
            locations = face_recognition.face_locations(
                rgb_frame, 
                number_of_times_to_upsample=self.upsample_times, 
                model=self.detection_model
            )
            
            return [FaceBoundingBox(top, right, bottom, left) for (top, right, bottom, left) in locations]
        except Exception as e:
            logger.error(f"Dlib face detection failed: {e}", exc_info=True)
            return []

    def compute_embeddings(self, frame: np.ndarray, bboxes: List[FaceBoundingBox]) -> List[np.ndarray]:
        """Computes embeddings for bounding boxes."""
        if not bboxes:
            return []
            
        rgb_frame = frame[:, :, ::-1]
        raw_locations = [bbox.to_tuple() for bbox in bboxes]
        
        try:
            # face_encodings returns list of 128-dimensional numpy arrays
            encodings = face_recognition.face_encodings(
                rgb_frame, 
                known_face_locations=raw_locations,
                num_jitters=self.num_jitters,
                model="large"
            )
            return encodings
        except Exception as e:
            logger.error(f"Dlib embedding calculation failed: {e}", exc_info=True)
            return [np.zeros(128, dtype=np.float32) for _ in bboxes]

    def process_frame(self, frame: np.ndarray) -> List[FaceDetectionResult]:
        """Performs detection and embedding calculation in a single run (avoids redundant conversions)."""
        bboxes = self.detect_faces(frame)
        if not bboxes:
            return []
            
        embeddings = self.compute_embeddings(frame, bboxes)
        
        results = []
        for bbox, embedding in zip(bboxes, embeddings):
            results.append(FaceDetectionResult(bounding_box=bbox, embedding=embedding))
            
        return results

    def get_backend_name(self) -> str:
        return "Dlib / face_recognition"
