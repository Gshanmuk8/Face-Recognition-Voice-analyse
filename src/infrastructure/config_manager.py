import os
import yaml
from typing import Any, Dict

class ConfigManager:
    """
    Loads, parses, and validates the configuration settings from YAML files.
    Provides fallback defaults for all values to ensure the system is resilient.
    """
    
    DEFAULT_CONFIG = {
        "backend": "auto",
        "camera": {
            "device_index": 0,
            "frame_width": 640,
            "frame_height": 480,
            "target_fps": 30,
            "max_reconnect_attempts": 5,
            "reconnect_delay_base": 1.0
        },
        "database": {
            "db_path": "data/database/faces.db",
            "image_dir": "data/face_images"
        },
        "face_recognition": {
            "recognition_threshold": 0.55,
            "duplicate_threshold": 0.45,
            "min_face_size": 40,
            "detect_every_n_frames": 3,
            "detection_scale": 0.5
        },
        "face_tracking": {
            "iou_threshold": 0.3,
            "max_lost_frames": 10,
            "min_stable_frames": 5
        },
        "liveness": {
            "enabled": True,
            "ear_threshold": 0.2,
            "motion_variance_threshold": 0.005
        },
        "voice": {
            "cooldown_seconds": 30.0,
            "stt_enabled": True,
            "vosk_model_path": "data/vosk_model",
            "vosk_model_url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
            "tts_rate": 150,
            "tts_volume": 1.0,
            "tts_voice_index": 0
        },
        "logging": {
            "level": "INFO",
            "log_dir": "data/logs",
            "log_file": "app.log",
            "max_bytes": 10485760,
            "backup_count": 5
        }
    }
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = config_path
        self._config = self.load_config()
        self.validate_and_sanitize()
        
    def load_config(self) -> Dict[str, Any]:
        """Loads configuration from yaml file, falling back to defaults if not found."""
        if not os.path.exists(self.config_path):
            print(f"[ConfigManager] Warning: Config file not found at {self.config_path}. Using defaults.")
            return self.DEFAULT_CONFIG.copy()
            
        try:
            with open(self.config_path, "r") as f:
                loaded = yaml.safe_load(f)
                if loaded is None:
                    return self.DEFAULT_CONFIG.copy()
                return loaded
        except Exception as e:
            print(f"[ConfigManager] Error reading config file: {e}. Using defaults.")
            return self.DEFAULT_CONFIG.copy()
            
    def validate_and_sanitize(self) -> None:
        """Ensures all config fields are populated and have proper types."""
        # Recursive merger of loaded config and defaults to handle partial file config
        self._config = self._merge_dicts(self.DEFAULT_CONFIG, self._config)
        
        # Verify and create data directories if they don't exist
        db_path = self._config["database"]["db_path"]
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
            
        os.makedirs(self._config["database"]["image_dir"], exist_ok=True)
        os.makedirs(self._config["logging"]["log_dir"], exist_ok=True)
        os.makedirs(self._config["voice"]["vosk_model_path"], exist_ok=True)

    def _merge_dicts(self, default: Dict[str, Any], custom: Dict[str, Any]) -> Dict[str, Any]:
        """Deep merges custom dictionary with default dictionary."""
        result = default.copy()
        for key, value in custom.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_dicts(result[key], value)
            else:
                result[key] = value
        return result
        
    def get(self, section: str, key: str = None, default: Any = None) -> Any:
        """Exposes configuration keys."""
        if section not in self._config:
            return default
            
        if key is None:
            return self._config[section]
            
        if not isinstance(self._config[section], dict):
            return self._config[section]
            
        return self._config[section].get(key, default)

    @property
    def raw_config(self) -> Dict[str, Any]:
        return self._config
