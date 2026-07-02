import pytest
import numpy as np
import tempfile
import os
import shutil

from src.infrastructure.config_manager import ConfigManager
from src.infrastructure.database_manager import DatabaseManager
from src.models.person import Person

@pytest.fixture
def mock_config():
    """Provides a temporary config manager with test settings."""
    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, "test_faces.db")
    image_dir = os.path.join(temp_dir, "test_images")
    log_dir = os.path.join(temp_dir, "test_logs")
    model_dir = os.path.join(temp_dir, "test_vosk")
    
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    config_data = {
        "backend": "onnx",
        "camera": {
            "device_index": 0,
            "frame_width": 320,
            "frame_height": 240,
            "target_fps": 30,
            "max_reconnect_attempts": 1,
            "reconnect_delay_base": 0.1
        },
        "database": {
            "db_path": db_path,
            "image_dir": image_dir
        },
        "face_recognition": {
            "recognition_threshold": 0.55,
            "duplicate_threshold": 0.45,
            "min_face_size": 10,
            "detect_every_n_frames": 1,
            "detection_scale": 1.0
        },
        "face_tracking": {
            "iou_threshold": 0.3,
            "max_lost_frames": 2,
            "min_stable_frames": 1
        },
        "liveness": {
            "enabled": False,
            "ear_threshold": 0.2,
            "motion_variance_threshold": 0.001
        },
        "voice": {
            "cooldown_seconds": 1.0,
            "stt_enabled": False,
            "vosk_model_path": model_dir,
            "vosk_model_url": "",
            "tts_rate": 150,
            "tts_volume": 0.0,
            "tts_voice_index": 0
        },
        "logging": {
            "level": "DEBUG",
            "log_dir": log_dir,
            "log_file": "test.log"
        }
    }
    
    # We subclass ConfigManager or mock its get method
    class MockConfigManager(ConfigManager):
        def __init__(self, c_data):
            self._config = c_data
            
    cm = MockConfigManager(config_data)
    
    yield cm
    
    # Cleanup temp directory
    shutil.rmtree(temp_dir, ignore_errors=True)

@pytest.fixture
def test_db(mock_config):
    """Provides a fresh temporary DatabaseManager instance."""
    db_path = mock_config.get("database", "db_path")
    db_mgr = DatabaseManager(db_path)
    yield db_mgr
    db_mgr.close()
    if os.path.exists(db_path):
        os.remove(db_path)

@pytest.fixture
def dummy_embedding():
    """Generates a sample 128-dimensional unit face embedding."""
    emb = np.random.rand(128).astype(np.float32)
    return emb / np.linalg.norm(emb)
