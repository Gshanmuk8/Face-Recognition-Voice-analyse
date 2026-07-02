import pytest
import numpy as np

from src.domain.face_tracker import FaceTracker, FaceBoundingBox, FaceDetectionResult

def test_tracker_creates_new_ids(mock_config, dummy_embedding):
    tracker = FaceTracker(mock_config)
    
    # Frame 1: One face detected
    box1 = FaceBoundingBox(top=10, right=50, bottom=50, left=10)
    det1 = FaceDetectionResult(bounding_box=box1, embedding=dummy_embedding)
    
    tracked1 = tracker.update([det1])
    assert len(tracked1) == 1
    assert tracked1[0].tracker_id == 1
    assert tracked1[0].stable_count == 1
    
    # Frame 2: Same face slight shift (should match tracker 1)
    box2 = FaceBoundingBox(top=12, right=52, bottom=52, left=12)
    det2 = FaceDetectionResult(bounding_box=box2, embedding=dummy_embedding)
    
    tracked2 = tracker.update([det2])
    assert len(tracked2) == 1
    assert tracked2[0].tracker_id == 1
    assert tracked2[0].stable_count == 2
    
def test_tracker_handles_multiple_faces(mock_config, dummy_embedding):
    tracker = FaceTracker(mock_config)
    
    # Face A and Face B far apart
    boxA = FaceBoundingBox(top=10, right=50, bottom=50, left=10)
    boxB = FaceBoundingBox(top=100, right=140, bottom=140, left=100)
    
    detA = FaceDetectionResult(bounding_box=boxA, embedding=dummy_embedding)
    detB = FaceDetectionResult(bounding_box=boxB, embedding=dummy_embedding)
    
    tracked = tracker.update([detA, detB])
    assert len(tracked) == 2
    ids = {t.tracker_id for t in tracked}
    assert ids == {1, 2}

def test_tracker_prunes_lost_faces(mock_config, dummy_embedding):
    tracker = FaceTracker(mock_config)
    # Configure max_lost_frames to 2 (from mock_config)
    
    box = FaceBoundingBox(top=10, right=50, bottom=50, left=10)
    det = FaceDetectionResult(bounding_box=box, embedding=dummy_embedding)
    
    # Step 1: Active
    tracker.update([det])
    
    # Step 2: Lost frame 1
    tracked = tracker.update([])
    assert len(tracked) == 1
    assert tracked[0].lost_count == 1
    
    # Step 3: Lost frame 2
    tracked = tracker.update([])
    assert len(tracked) == 1
    assert tracked[0].lost_count == 2
    
    # Step 4: Lost frame 3 (exceeds threshold, should delete)
    tracked = tracker.update([])
    assert len(tracked) == 0
