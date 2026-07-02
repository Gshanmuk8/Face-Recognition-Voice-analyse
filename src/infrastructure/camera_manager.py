import cv2
import time
import logging
import threading
from typing import Tuple, Optional
import numpy as np

logger = logging.getLogger("FaceRecognitionSystem")

class CameraManager:
    """
    Interfaces with the system webcam using OpenCV.
    Ensures safe initialization, resolution configurations, and
    performs exponential backoff reconnection if the camera feed is interrupted.
    """
    
    def __init__(self, config_manager):
        self.cfg = config_manager
        camera_cfg = self.cfg.get("camera")
        
        self.device_index = camera_cfg.get("device_index", 0)
        self.frame_width = camera_cfg.get("frame_width", 640)
        self.frame_height = camera_cfg.get("frame_height", 480)
        self.target_fps = camera_cfg.get("target_fps", 30)
        self.max_reconnect_attempts = camera_cfg.get("max_reconnect_attempts", 5)
        self.reconnect_delay_base = camera_cfg.get("reconnect_delay_base", 1.0)
        
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._is_running = False
        
    def initialize(self) -> bool:
        """Attempts to open the camera device."""
        with self._lock:
            if self._cap is not None:
                self.release()
                
            logger.info(f"Opening camera index {self.device_index}...")
            # On Windows, using DSHOW (DirectShow) is often faster and resolves startup lag
            # On other platforms, default backend is chosen.
            try:
                self._cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
                if not self._cap.isOpened():
                    # Fallback to standard backend if DirectShow fails
                    self._cap = cv2.VideoCapture(self.device_index)
            except Exception as e:
                logger.error(f"Failed to capture camera interface: {e}")
                self._cap = cv2.VideoCapture(self.device_index)

            if not self._cap.isOpened():
                logger.error(f"Could not open camera device {self.device_index}")
                return False
                
            # Configure resolution and buffer parameters
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            # Minimize buffering lag (keep 1 frame in queue)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Read a test frame to ensure warm start
            ret, test_frame = self._cap.read()
            if not ret or test_frame is None:
                logger.warning("Camera opened but failed to capture first test frame.")
                return False
                
            self._is_running = True
            logger.info(
                f"Camera device {self.device_index} initialized successfully. "
                f"Resolution: {int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                f"{int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} at {self.target_fps} FPS"
            )
            return True

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Reads a frame from the webcam.
        Automatically triggers reconnection logic if frame reading fails.
        """
        with self._lock:
            if not self._is_running or self._cap is None:
                return False, None
                
            try:
                ret, frame = self._cap.read()
                if not ret or frame is None:
                    logger.warning("Webcam failed to read frame. Attempting reconnection...")
                    # Release lock temporarily during blocking reconnect to prevent locking application UI
                    self._is_running = False
                else:
                    return True, frame
            except Exception as e:
                logger.error(f"Exception encountered during frame capture: {e}")
                self._is_running = False
                
        # Reconnection triggered outside lock to avoid blockades
        reconnect_success = self._reconnect()
        if reconnect_success:
            # Try once more with the newly established capture
            with self._lock:
                if self._cap:
                    ret, frame = self._cap.read()
                    return ret, frame
                    
        return False, None

    def _reconnect(self) -> bool:
        """Attempts reconnection using exponential backoff."""
        logger.info("Initiating camera reconnect sequence...")
        self.release()
        
        attempt = 1
        delay = self.reconnect_delay_base
        
        while attempt <= self.max_reconnect_attempts:
            logger.info(f"Reconnection attempt {attempt}/{self.max_reconnect_attempts} in {delay:.1f}s...")
            time.sleep(delay)
            
            if self.initialize():
                logger.info(f"Camera successfully reconnected on attempt {attempt}")
                return True
                
            attempt += 1
            delay *= 2  # Exponential backoff
            
        logger.critical(f"Camera failed to reconnect after {self.max_reconnect_attempts} attempts.")
        return False

    def release(self) -> None:
        """Releases the camera device."""
        with self._lock:
            self._is_running = False
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception as e:
                    logger.error(f"Error releasing camera capture: {e}")
                self._cap = None
                logger.info("Camera device released.")
