import logging
import os
import urllib.request
from typing import List, Optional
import cv2
import numpy as np

# Lazy import for ONNX Runtime to avoid failures if not installed
ort = None

from src.domain.face_engine import FaceEngine, FaceBoundingBox, FaceDetectionResult

logger = logging.getLogger("FaceRecognitionSystem")

class OnnxFaceEngine(FaceEngine):
    """
    Fallback FaceEngine implementation using:
    - OpenCV Haar Cascade for face detection (built-in, zero-dependency, works everywhere)
    - ONNX Runtime + MobileFaceNet for 128-d face embeddings (zero C++ compile requirements)
    
    Automatically downloads the MobileFaceNet ONNX model if missing.
    """
    
    MODEL_URL = "https://github.com/dondong/MobileFaceNet-ONNX/raw/master/model/mobilefacenet.onnx"
    MODEL_PATH = "data/database/mobilefacenet.onnx"
    
    def __init__(self, config_manager):
        global ort
        if ort is None:
            import onnxruntime as r
            ort = r
            
        self.cfg = config_manager
        
        # Ensure ONNX model exists
        self._ensure_model_exists()
        
        # Initialize OpenCV Haar Cascade Classifier
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        if self._face_cascade.empty():
            logger.error(f"Failed to load Haar Cascade from path: {cascade_path}")
            raise RuntimeError(f"Missing Haar Cascade XML file at {cascade_path}")
            
        # Initialize ONNX Session on CPU
        try:
            self._ort_session = ort.InferenceSession(
                self.MODEL_PATH, 
                providers=['CPUExecutionProvider']
            )
            logger.info("ONNX MobileFaceNet session created successfully")
        except Exception as e:
            logger.error(f"Failed to create ONNX session: {e}", exc_info=True)
            raise
            
        logger.info("OnnxFaceEngine initialized successfully using Haar Cascade + MobileFaceNet.")

    def _ensure_model_exists(self) -> None:
        """Downloads MobileFaceNet ONNX model if it is not present in local storage."""
        if os.path.exists(self.MODEL_PATH):
            return
            
        db_dir = os.path.dirname(self.MODEL_PATH)
        os.makedirs(db_dir, exist_ok=True)
        
        logger.info(f"Downloading ONNX face embedding model from {self.MODEL_URL}...")
        try:
            urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_PATH)
            logger.info(f"ONNX model saved to {self.MODEL_PATH}")
        except Exception as e:
            logger.critical(f"Failed to download ONNX face recognition model: {e}")
            raise RuntimeError(f"Missing ONNX embedding model: {e}")

    def detect_faces(self, frame: np.ndarray) -> List[FaceBoundingBox]:
        """Detects faces in BGR frame using OpenCV Haar Cascade Classifier."""
        h, w, _ = frame.shape
        # Convert to grayscale for Haar detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        try:
            min_size = self.cfg.get("face_recognition", "min_face_size", 40)
            faces = self._face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(min_size, min_size)
            )
            
            bboxes = []
            for (x, y, width, height) in faces:
                left = max(0, x)
                top = max(0, y)
                right = min(w, x + width)
                bottom = min(h, y + height)
                
                bboxes.append(FaceBoundingBox(top, right, bottom, left))
            return bboxes
        except Exception as e:
            logger.error(f"Haar Cascade face detection failed: {e}", exc_info=True)
            return []

    def compute_embeddings(self, frame: np.ndarray, bboxes: List[FaceBoundingBox]) -> List[np.ndarray]:
        """Computes embeddings using ONNX MobileFaceNet."""
        embeddings = []
        for bbox in bboxes:
            try:
                # 1. Crop face from frame
                crop = frame[bbox.top:bbox.bottom, bbox.left:bbox.right]
                if crop.size == 0:
                    embeddings.append(np.zeros(128, dtype=np.float32))
                    continue
                    
                # 2. Preprocess crop for MobileFaceNet
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(crop_rgb, (112, 112))
                
                # Normalize pixel values to range [-1, 1] as expected by MobileFaceNet
                normalized = (resized.astype(np.float32) - 127.5) / 128.0
                
                input_name = self._ort_session.get_inputs()[0].name
                input_shape = self._ort_session.get_inputs()[0].shape
                
                # Check shape to transpose accordingly
                if input_shape[1] == 3:  # NCHW: e.g. (1, 3, 112, 112)
                    input_data = np.transpose(normalized, (2, 0, 1))
                else:  # NHWC: e.g. (1, 112, 112, 3)
                    input_data = normalized
                    
                input_data = np.expand_dims(input_data, axis=0).astype(np.float32)
                
                # 3. ONNX Session Run
                outputs = self._ort_session.run(None, {input_name: input_data})
                raw_emb = outputs[0][0]
                
                # 4. L2-Normalize the output embedding
                norm = np.linalg.norm(raw_emb)
                if norm > 0:
                    normalized_emb = raw_emb / norm
                else:
                    normalized_emb = raw_emb
                    
                embeddings.append(normalized_emb)
            except Exception as e:
                logger.error(f"ONNX embedding computation failed: {e}", exc_info=True)
                embeddings.append(np.zeros(128, dtype=np.float32))
                
        return embeddings

    def process_frame(self, frame: np.ndarray) -> List[FaceDetectionResult]:
        bboxes = self.detect_faces(frame)
        if not bboxes:
            return []
            
        embeddings = self.compute_embeddings(frame, bboxes)
        
        results = []
        for bbox, embedding in zip(bboxes, embeddings):
            results.append(FaceDetectionResult(bounding_box=bbox, embedding=embedding))
            
        return results

    def get_backend_name(self) -> str:
        return "Haar Cascade + ONNX MobileFaceNet"
