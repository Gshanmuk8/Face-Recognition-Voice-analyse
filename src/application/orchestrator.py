import cv2
import time
import logging
import datetime
import numpy as np
import os
import uuid
from typing import Dict, Tuple, List, Optional

from src.infrastructure.camera_manager import CameraManager
from src.infrastructure.database_manager import DatabaseManager
from src.domain.face_engine import FaceEngine, FaceBoundingBox, FaceDetectionResult
from src.domain.dlib_face_engine import DlibFaceEngine
from src.domain.onnx_face_engine import OnnxFaceEngine
from src.domain.face_tracker import FaceTracker, TrackedFace
from src.domain.liveness_detector import LivenessDetector
from src.domain.text_to_speech import TextToSpeech
from src.domain.speech_to_text import SpeechToText
from src.application.enrollment_state_machine import EnrollmentStateMachine
from src.presentation.display_manager import DisplayManager
from src.models.person import Person

logger = logging.getLogger("FaceRecognitionSystem")

class MainOrchestrator:
    """
    Core application orchestrator.
    Manages resource lifecycles, runs the main video loop, applies skip-frame logic,
    and implements visitor memory workflows.
    """
    
    def __init__(self, config_manager, db_manager: Optional[DatabaseManager] = None):
        self.cfg = config_manager
        
        # 1. Initialize infrastructure
        self.db = db_manager or DatabaseManager(self.cfg.get("database", "db_path"))
        self.camera = CameraManager(self.cfg)
        
        # 2. Select Face Engine Backend (Automatic Fallback support)
        self.face_engine = self._initialize_face_engine()
        
        # 3. Initialize domain modules
        self.tracker = FaceTracker(self.cfg)
        self.liveness = LivenessDetector(self.cfg)
        
        self.tts = TextToSpeech(self.cfg)
        self.tts.start()
        
        self.stt = SpeechToText(self.cfg)
        
        # 4. Initialize state machines and display managers
        self.fsm = EnrollmentStateMachine(self.db, self.tts, self.stt, self.cfg)
        self.display = DisplayManager(self.cfg)
        
        # Running state flags
        self._is_running = False
        self._frame_count = 0
        
        # Announcements and track cooldown tracking
        # Dict mapping person_id/visitor_id -> last announced datetime
        self._announcement_cooldowns: Dict[str, datetime.datetime] = {}
        # Dict mapping tracker_id -> database person ID (once matched)
        self._tracker_to_db_id: Dict[int, str] = {}
        
    def _initialize_face_engine(self) -> FaceEngine:
        """Initializes primary dlib face engine, falling back to MediaPipe+ONNX if compilation failed."""
        backend_pref = self.cfg.get("backend", default="auto").lower()
        
        if backend_pref == "dlib":
            try:
                return DlibFaceEngine(self.cfg)
            except Exception as e:
                logger.error(f"Failed to load preferred dlib backend: {e}. System halting.")
                raise
                
        elif backend_pref == "onnx":
            try:
                return OnnxFaceEngine(self.cfg)
            except Exception as e:
                logger.error(f"Failed to load preferred ONNX backend: {e}. System halting.")
                raise
                
        # "auto" mode
        try:
            logger.info("Attempting to load primary Dlib Face Engine...")
            return DlibFaceEngine(self.cfg)
        except (ImportError, Exception) as e:
            logger.warning(
                f"Dlib engine loading failed (likely missing CMake/VS C++ compilers): {e}. "
                f"Automatically falling back to MediaPipe + ONNX MobileFaceNet engine."
            )
            try:
                return OnnxFaceEngine(self.cfg)
            except Exception as ex:
                logger.critical(f"Both face engines failed to initialize: {ex}")
                raise RuntimeError(f"No functional face engine backend found: {ex}")

    def start(self) -> None:
        """Launches the primary pipeline loop."""
        if not self.camera.initialize():
            logger.critical("Webcam capture failed to start. Orchestrator halting.")
            self.shutdown()
            return
            
        self._is_running = True
        logger.info("Main pipeline loop started successfully.")
        
        # Timing constants
        detect_every_n = self.cfg.get("face_recognition", "detect_every_n_frames", 3)
        scale_factor = self.cfg.get("face_recognition", "detection_scale", 0.5)
        
        while self._is_running:
            # Capture frame
            ret, frame = self.camera.read_frame()
            if not ret or frame is None:
                # Reconnection attempts are handled internally by camera manager
                time.sleep(0.01)
                continue
                
            self._frame_count += 1
            
            # Processing results
            detections: List[FaceDetectionResult] = []
            
            # Skip-frame optimization
            if self._frame_count % detect_every_n == 0:
                # Downscale frame for fast detection
                h, w, _ = frame.shape
                small_frame = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
                
                # Perform face detection and compute embeddings
                raw_results = self.face_engine.process_frame(small_frame)
                
                # Upscale bounding boxes back to original coordinates
                for res in raw_results:
                    box = res.bounding_box
                    upscaled_box = FaceBoundingBox(
                        top=int(box.top / scale_factor),
                        right=int(box.right / scale_factor),
                        bottom=int(box.bottom / scale_factor),
                        left=int(box.left / scale_factor)
                    )
                    detections.append(FaceDetectionResult(bounding_box=upscaled_box, embedding=res.embedding))
            else:
                # Intermediate frames: We don't run detection, we pass empty list to tracker
                # tracker will interpolate coordinates based on current active trackers
                pass
                
            # Update spatial face tracker
            tracked_faces = self.tracker.update(detections)
            
            # Match faces to DB and trigger Visitor Memory and Enrollment workflows
            identities = self._process_face_identities(frame, tracked_faces)
            
            # Render annotations via display overlay
            annotated_frame = self.display.draw_overlay(
                frame, 
                tracked_faces, 
                identities, 
                self.fsm.get_status(),
                self.face_engine.get_backend_name()
            )
            
            # Show output window
            cv2.imshow("Smart Face Recognition System", annotated_frame)
            
            # Key listeners
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("Quit command received via display interface.")
                self._is_running = False
            elif key == ord('k'):
                # Force keyboard enrollment for the first stable face found
                for trk in tracked_faces:
                    if self.tracker.is_stable(trk) and trk.embedding is not None:
                        crop = self._get_face_crop(frame, trk.bbox)
                        self.fsm.start_enrollment(trk.tracker_id, trk.embedding, crop, keyboard_mode=True)
                        break
                        
        self.shutdown()

    def _process_face_identities(
        self, 
        frame: np.ndarray, 
        tracked_faces: List[TrackedFace]
    ) -> Dict[int, Tuple[str, float, bool, int, str]]:
        """
        Scans all active trackers, matches embeddings with DB,
        implements visitor memory updates, and runs voice triggers.
        
        Returns:
            Dict mapping tracker_id -> (display_name, confidence, is_named, seen_count, last_seen_str)
        """
        identities = {}
        
        # Load all embeddings from DB for vectorized distance matrix comparisons
        db_records = self.db.get_all_embeddings()
        
        for trk in tracked_faces:
            # Skip matching if tracker has no embedding computed in this frame
            if trk.embedding is None:
                # Use cached identity from previous frames if present
                if trk.tracker_id in self._tracker_to_db_id:
                    db_id = self._tracker_to_db_id[trk.tracker_id]
                    person = self.db.get_person(db_id)
                    if person:
                        identities[trk.tracker_id] = self._make_identity_tuple(person)
                        continue
                continue
                
            # Perform liveness pre-checks
            is_live, liveness_score = self.liveness.verify_liveness(trk)
            if not is_live:
                identities[trk.tracker_id] = ("SUSPECTED SPOOF", 0.0, False, 0, "Suspicious")
                continue
                
            # Match embedding to DB
            match_id, match_dist, match_name, match_is_named = self._find_best_match(trk.embedding, db_records)
            
            rec_thresh = self.cfg.get("face_recognition", "recognition_threshold", 0.55)
            
            now = datetime.datetime.now()
            
            if match_id and match_dist < rec_thresh:
                # Match found in DB (either a named user or a previously tracked visitor)
                self._tracker_to_db_id[trk.tracker_id] = match_id
                
                # Check announcement cooldown to prevent loop greeting spam
                cooldown_key = match_id
                if self._should_announce(cooldown_key, now):
                    person = self.db.get_person(match_id)
                    if person:
                        person.record_visit()
                        self.db.update_person(person)
                        
                        # Formulate intelligent greeting based on visitor classification
                        last_seen_str = self._format_time_ago(person.last_seen)
                        if person.is_named:
                            greeting = f"Welcome back, {person.name}. Last seen {last_seen_str}."
                        else:
                            greeting = f"Welcome back, {person.name}. Last seen {last_seen_str}."
                            
                        self.tts.speak(greeting)
                        self._announcement_cooldowns[cooldown_key] = now
                        
                # Reload person record to show updated counts
                updated_person = self.db.get_person(match_id)
                if updated_person:
                    identities[trk.tracker_id] = self._make_identity_tuple(updated_person)
                    
                    # If this face is a persistent unnamed visitor, trigger enrollment dialogue
                    if not updated_person.is_named and self.tracker.is_stable(trk) and not self.fsm.enrollment_in_progress.is_set():
                        crop = self._get_face_crop(frame, trk.bbox)
                        # Trigger enrollment State Machine
                        self.fsm.start_enrollment(trk.tracker_id, trk.embedding, crop)
            else:
                # Fully unknown face (no matching database record)
                # Register immediately as a persistent Visitor (Visitor Memory feature)
                if self.tracker.is_stable(trk):
                    visitor_name = f"Visitor #{self.db.get_visitor_count() + 1}"
                    logger.info(f"Unknown stable face matching tracker {trk.tracker_id}. Creating new DB profile: {visitor_name}")
                    
                    crop = self._get_face_crop(frame, trk.bbox)
                    visitor_id = str(uuid.uuid4())
                    
                    # Save cropped image file
                    image_path = os.path.join(self.cfg.get("database", "image_dir"), f"{visitor_id}.jpg")
                    if crop is not None and crop.size > 0:
                        cv2.imwrite(image_path, crop)
                    else:
                        image_path = None
                        
                    # Save to DB as Unnamed Visitor
                    person = Person(
                        id=visitor_id,
                        name=visitor_name,
                        embedding=trk.embedding,
                        is_named=False,
                        face_image_path=image_path,
                        created_at=now,
                        updated_at=now,
                        last_seen=now,
                        seen_count=1
                    )
                    
                    if self.db.add_person(person):
                        self._tracker_to_db_id[trk.tracker_id] = visitor_id
                        
                        # Greet new visitor
                        self.tts.speak(f"Hello, I don't believe we've met. Let me register you as {visitor_name}.")
                        self._announcement_cooldowns[visitor_id] = now
                        
                        identities[trk.tracker_id] = self._make_identity_tuple(person)
                        
                        # Trigger enrollment immediately to ask for name
                        self.fsm.start_enrollment(trk.tracker_id, trk.embedding, crop)
                    else:
                        identities[trk.tracker_id] = ("Unknown", 0.0, False, 1, "Just now")
                else:
                    identities[trk.tracker_id] = ("Detecting...", 0.0, False, 1, "Just now")
                    
        return identities

    def _find_best_match(
        self, 
        face_embedding: np.ndarray, 
        db_records: List[Tuple[str, np.ndarray, str, bool, int, str]]
    ) -> Tuple[Optional[str], float, Optional[str], bool]:
        """Calculates distance between search embedding and all database items using numpy."""
        if not db_records:
            return None, 1.0, None, False
            
        ids = [rec[0] for rec in db_records]
        embeddings = [rec[1] for rec in db_records]
        names = [rec[2] for rec in db_records]
        is_nameds = [rec[3] for rec in db_records]
        
        # Calculate Euclidean distances
        distances = np.linalg.norm(np.array(embeddings) - face_embedding, axis=1)
        best_idx = np.argmin(distances)
        best_distance = distances[best_idx]
        
        return ids[best_idx], best_distance, names[best_idx], is_nameds[best_idx]

    def _should_announce(self, key: str, now: datetime.datetime) -> bool:
        """Evaluates if the announcement cooldown period has elapsed."""
        if key not in self._announcement_cooldowns:
            return True
        cooldown_s = self.cfg.get("voice", "cooldown_seconds", 30.0)
        elapsed = (now - self._announcement_cooldowns[key]).total_seconds()
        return elapsed > cooldown_s

    def _make_identity_tuple(self, person: Person) -> Tuple[str, float, bool, int, str]:
        """Convenience method to format DB details for drawing overlay."""
        # We don't have matching confidence score stored, we return 1.0 (will display name normally)
        return (
            person.name, 
            0.95 if person.is_named else 0.5, 
            person.is_named, 
            person.seen_count, 
            self._format_time_ago(person.last_seen)
        )

    def _format_time_ago(self, dt: datetime.datetime) -> str:
        """Converts datetime to a reader-friendly description (e.g. '10 seconds ago', '2 hours ago')."""
        diff = datetime.datetime.now() - dt
        seconds = diff.total_seconds()
        
        if seconds < 5:
            return "just now"
        elif seconds < 60:
            return f"{int(seconds)}s ago"
        elif seconds < 3600:
            return f"{int(seconds // 60)}m ago"
        elif seconds < 86400:
            return f"{int(seconds // 3600)}h ago"
        else:
            return f"{int(seconds // 86400)}d ago"

    def _get_face_crop(self, frame: np.ndarray, bbox: FaceBoundingBox) -> np.ndarray:
        """Extracts face region crop from frame, handling padding limits."""
        h, w, _ = frame.shape
        # Add 10% padding around bounding box for cleaner visual image review
        pad_h = int((bbox.bottom - bbox.top) * 0.1)
        pad_w = int((bbox.right - bbox.left) * 0.1)
        
        top = max(0, bbox.top - pad_h)
        bottom = min(h, bbox.bottom + pad_h)
        left = max(0, bbox.left - pad_w)
        right = min(w, bbox.right + pad_w)
        
        return frame[top:bottom, left:right]

    def shutdown(self) -> None:
        """Cleans up threads, camera handles, and database connections."""
        logger.info("Initiating orchestrator graceful shutdown sequence...")
        self._is_running = False
        
        self.camera.release()
        cv2.destroyAllWindows()
        
        # Stop background worker threads
        self.tts.stop()
        self.db.close()
        logger.info("Shutdown sequence completed. Application terminated cleanly.")
