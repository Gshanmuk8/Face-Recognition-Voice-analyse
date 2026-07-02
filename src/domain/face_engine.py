from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

@dataclass
class FaceBoundingBox:
    """Represents a bounding box around a detected face (top, right, bottom, left)."""
    top: int
    right: int
    bottom: int
    left: int

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.top, self.right, self.bottom, self.left)
        
    @property
    def width(self) -> int:
        return self.right - self.left
        
    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def centroid(self) -> Tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

@dataclass
class FaceDetectionResult:
    """Contains the bounding box and optional embedding array of a detected face."""
    bounding_box: FaceBoundingBox
    embedding: Optional[np.ndarray] = None  # 128-dimensional embedding if computed

class FaceEngine(ABC):
    """
    Abstract Base Class for face engines.
    Provides standard signatures to decouple face detection, embedding,
    and backend selection from the orchestrator logic.
    """
    
    @abstractmethod
    def detect_faces(self, frame: np.ndarray) -> List[FaceBoundingBox]:
        """
        Detects bounding boxes of all faces in the given frame.
        
        Args:
            frame: Input image frame (BGR format from OpenCV)
            
        Returns:
            List of FaceBoundingBox instances
        """
        pass
        
    @abstractmethod
    def compute_embeddings(self, frame: np.ndarray, bboxes: List[FaceBoundingBox]) -> List[np.ndarray]:
        """
        Computes 128-dimensional embeddings for specified face bounding boxes in a frame.
        
        Args:
            frame: Input image frame (BGR format)
            bboxes: Bounding boxes to compute embeddings for
            
        Returns:
            List of 128-dimensional float32/float64 embeddings
        """
        pass
        
    @abstractmethod
    def process_frame(self, frame: np.ndarray) -> List[FaceDetectionResult]:
        """
        Runs both detection and embedding in one step (optimized).
        
        Args:
            frame: Input image frame (BGR format)
            
        Returns:
            List of FaceDetectionResult instances containing bounding box and embedding
        """
        pass
        
    @abstractmethod
    def get_backend_name(self) -> str:
        """Returns the name of the active backend implementation (e.g., 'Dlib', 'ONNX')"""
        pass
