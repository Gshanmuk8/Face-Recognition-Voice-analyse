import logging
from typing import List, Dict, Tuple, Optional
import numpy as np

from src.domain.face_engine import FaceBoundingBox, FaceDetectionResult

logger = logging.getLogger("FaceRecognitionSystem")

class TrackedFace:
    """Represents a face currently being tracked across consecutive frames."""
    def __init__(self, tracker_id: int, bbox: FaceBoundingBox, embedding: Optional[np.ndarray] = None):
        self.tracker_id = tracker_id
        self.bbox = bbox
        self.embedding = embedding
        self.lost_count = 0
        self.stable_count = 1
        
        # Keep track of centroid history for motion/liveness analysis
        self.centroid_history: List[Tuple[int, int]] = [bbox.centroid]
        
    def update(self, bbox: FaceBoundingBox, embedding: Optional[np.ndarray] = None) -> None:
        """Updates the tracking box coordinates and centroid history."""
        self.bbox = bbox
        if embedding is not None:
            self.embedding = embedding
        self.lost_count = 0
        self.stable_count += 1
        self.centroid_history.append(bbox.centroid)
        # Keep only the last 20 frames of history
        if len(self.centroid_history) > 20:
            self.centroid_history.pop(0)

class FaceTracker:
    """
    Coordinates centroid and IoU-based matching to track faces across video frames.
    Maintains tracker state, identifies lost faces, and provides stability thresholds.
    """
    
    def __init__(self, config_manager):
        self.cfg = config_manager
        tracking_cfg = self.cfg.get("face_tracking")
        
        self.iou_threshold = tracking_cfg.get("iou_threshold", 0.3)
        self.max_lost_frames = tracking_cfg.get("max_lost_frames", 10)
        self.min_stable_frames = tracking_cfg.get("min_stable_frames", 5)
        
        self._next_id = 1
        self._tracked_faces: Dict[int, TrackedFace] = {}
        
    def update(self, detections: List[FaceDetectionResult]) -> List[TrackedFace]:
        """
        Updates trackers with a new set of face detections.
        Matches existing trackers to detections using Centroid Distance and IoU.
        """
        if not self._tracked_faces:
            # First frame or all trackers lost
            for det in detections:
                self._add_tracker(det.bounding_box, det.embedding)
            return list(self._tracked_faces.values())
            
        # Match current trackers to new detections
        tracker_ids = list(self._tracked_faces.keys())
        trackers = list(self._tracked_faces.values())
        
        # Calculate cost matrix (Euclidean centroid distance)
        cost_matrix = np.zeros((len(trackers), len(detections)))
        for i, trk in enumerate(trackers):
            for j, det in enumerate(detections):
                c_trk = trk.bbox.centroid
                c_det = det.bounding_box.centroid
                dist = np.sqrt((c_trk[0] - c_det[0])**2 + (c_trk[1] - c_det[1])**2)
                cost_matrix[i, j] = dist
                
        # Simple greedy match: find smallest distance matching
        matched_trackers = set()
        matched_detections = set()
        
        # Sort cost matrix indices
        flat_indices = np.argsort(cost_matrix, axis=None)
        for idx in flat_indices:
            i = idx // len(detections)
            j = idx % len(detections)
            
            if i in matched_trackers or j in matched_detections:
                continue
                
            # Check matching quality (IoU or threshold distance)
            iou = self._calculate_iou(trackers[i].bbox, detections[j].bounding_box)
            centroid_dist = cost_matrix[i, j]
            
            # Match is valid if IoU is above threshold OR centroid is close (e.g. within 100px)
            if iou >= self.iou_threshold or centroid_dist < 100.0:
                trackers[i].update(detections[j].bounding_box, detections[j].embedding)
                matched_trackers.add(i)
                matched_detections.add(j)
                
        # Handle unmatched trackers (mark lost)
        for i, trk in enumerate(trackers):
            if i not in matched_trackers:
                trk.lost_count += 1
                
        # Handle unmatched detections (create new trackers)
        for j, det in enumerate(detections):
            if j not in matched_detections:
                self._add_tracker(det.bounding_box, det.embedding)
                
        # Prune old trackers
        self._prune_trackers()
        
        return list(self._tracked_faces.values())
        
    def _add_tracker(self, bbox: FaceBoundingBox, embedding: Optional[np.ndarray]) -> None:
        """Spawns a new tracker with a unique incrementing ID."""
        self._tracked_faces[self._next_id] = TrackedFace(self._next_id, bbox, embedding)
        self._next_id += 1
        
    def _prune_trackers(self) -> None:
        """Removes trackers that have been lost for too many frames."""
        to_delete = []
        for tid, trk in self._tracked_faces.items():
            if trk.lost_count > self.max_lost_frames:
                to_delete.append(tid)
                
        for tid in to_delete:
            del self._tracked_faces[tid]
            
    def _calculate_iou(self, boxA: FaceBoundingBox, boxB: FaceBoundingBox) -> float:
        """Calculates Intersection over Union between two bounding boxes."""
        # Determine the coordinates of the intersection rectangle
        xA = max(boxA.left, boxB.left)
        yA = max(boxA.top, boxB.top)
        xB = min(boxA.right, boxB.right)
        yB = min(boxA.bottom, boxB.bottom)
        
        # Compute the area of intersection rectangle
        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0
            
        # Compute the area of both bounding boxes
        boxAArea = boxA.width * boxA.height
        boxBArea = boxB.width * boxB.height
        
        # Compute IoU
        iou = interArea / float(boxAArea + boxBArea - interArea)
        return iou
        
    def is_stable(self, trk: TrackedFace) -> bool:
        """Checks if a tracked face has been present long enough to be stable."""
        return trk.stable_count >= self.min_stable_frames and trk.lost_count == 0
