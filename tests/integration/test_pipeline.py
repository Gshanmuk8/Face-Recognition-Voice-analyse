import pytest
import numpy as np
import datetime
import uuid
from unittest.mock import MagicMock, patch

from src.application.orchestrator import MainOrchestrator
from src.models.person import Person
from src.domain.face_engine import FaceBoundingBox, FaceDetectionResult

@pytest.fixture
def registered_person(test_db, dummy_embedding):
    """Registers a dummy person in the database for pipeline testing."""
    person_id = str(uuid.uuid4())
    now = datetime.datetime.now() - datetime.timedelta(hours=2)
    
    person = Person(
        id=person_id,
        name="Rahul Integration",
        embedding=dummy_embedding,
        is_named=True,
        face_image_path=None,
        created_at=now,
        updated_at=now,
        last_seen=now,
        seen_count=1
    )
    test_db.add_person(person)
    return person

@patch("src.application.orchestrator.CameraManager")
@patch("src.application.orchestrator.TextToSpeech")
def test_orchestrator_pipeline_known_match(
    mock_tts_class, 
    mock_camera_class, 
    mock_config, 
    test_db, 
    registered_person,
    dummy_embedding
):
    """
    Tests the main pipeline flow. Mocks the webcam to return dummy frames,
    and mocks the face engine to return a match for the registered person.
    Verifies the pipeline updates the database and triggers a verbal greeting.
    """
    # 1. Setup mocks
    mock_camera = mock_camera_class.return_value
    mock_camera.initialize.return_value = True
    
    # Return a dummy BGR frame
    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    mock_camera.read_frame.return_value = (True, dummy_frame)
    
    mock_tts = mock_tts_class.return_value
    
    # 2. Instantiate orchestrator
    orchestrator = MainOrchestrator(mock_config, db_manager=test_db)
    
    # Mock face engine process_frame to return a detection matching the registered person
    # Note: MainOrchestrator uses detection_scale, so we mock process_frame on the downscaled frame
    mock_result = FaceDetectionResult(
        bounding_box=FaceBoundingBox(top=10, right=50, bottom=50, left=10),
        embedding=dummy_embedding
    )
    orchestrator.face_engine.process_frame = MagicMock(return_value=[mock_result])
    
    # 3. Run a single iteration of the pipeline (simulate 1 frame count)
    # We set detect_every_n_frames = 1 to run detection immediately
    mock_config.raw_config["face_recognition"]["detect_every_n_frames"] = 1
    
    # We patch the orchestrator start method or run its frame processing logic directly.
    # Let's run a single loop cycle manually by patching cv2.imshow and key checks.
    with patch("cv2.imshow"), patch("cv2.waitKey", return_value=ord('q')):
        orchestrator.start()
        
    # 4. Verify outcomes
    # Check that database records are updated (seen_count incremented, last_seen updated)
    updated_person = test_db.get_person(registered_person.id)
    assert updated_person is not None
    assert updated_person.seen_count == 2
    assert updated_person.last_seen > registered_person.last_seen
    
    # Check that TTS was called to greet the matched person
    mock_tts.speak.assert_called_once()
    greeting_arg = mock_tts.speak.call_args[0][0]
    assert "Rahul Integration" in greeting_arg
    assert "Last seen" in greeting_arg
