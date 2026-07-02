import logging
import threading
import datetime
import os
import uuid
import cv2
import numpy as np
from typing import Optional

from src.models.person import Person
from src.domain.text_to_speech import TextToSpeech
from src.domain.speech_to_text import SpeechToText
from src.domain.name_extractor import NameExtractor
from src.infrastructure.database_manager import DatabaseManager

logger = logging.getLogger("FaceRecognitionSystem")

class EnrollmentStateMachine:
    """
    Manages the multi-step voice dialogue flow to enroll new users.
    Runs on-demand in a dedicated thread to prevent halting the camera feed.
    Coordinates speech input/output, name extraction, and database persistence.
    """
    
    # Static lock to ensure only one enrollment dialogue runs globally at any time
    _global_enrollment_lock = threading.Lock()
    enrollment_in_progress = threading.Event()
    
    def __init__(
        self, 
        db_manager: DatabaseManager,
        tts: TextToSpeech,
        stt: SpeechToText,
        config_manager
    ):
        self.db = db_manager
        self.tts = tts
        self.stt = stt
        self.cfg = config_manager
        self.extractor = NameExtractor()
        
        self.image_dir = self.cfg.get("database", "image_dir", "data/face_images")
        
        # State variables
        self.state = "IDLE"
        self._current_tracker_id: Optional[int] = None
        self._current_embedding: Optional[np.ndarray] = None
        self._current_face_crop: Optional[np.ndarray] = None
        self._keyboard_mode = False
        
    def start_enrollment(
        self, 
        tracker_id: int, 
        embedding: np.ndarray, 
        face_crop: np.ndarray,
        keyboard_mode: bool = False
    ) -> bool:
        """
        Attempts to launch an enrollment thread.
        Returns immediately. Returns True if spawned successfully,
        False if another enrollment is already active.
        """
        if self.enrollment_in_progress.is_set():
            return False
            
        self._current_tracker_id = tracker_id
        self._current_embedding = embedding
        self._current_face_crop = face_crop
        self._keyboard_mode = keyboard_mode
        
        # Spawn daemon thread to process enrollment asynchronously
        thread = threading.Thread(
            target=self._run_enrollment_loop,
            name=f"EnrollmentThread_Track{tracker_id}",
            daemon=True
        )
        thread.start()
        return True

    def get_status(self) -> str:
        """Returns string description of the FSM status for visual overlays."""
        if not self.enrollment_in_progress.is_set():
            return "IDLE (Ready)"
        return f"ENROLLING Tracker #{self._current_tracker_id} ({self.state})"

    def _run_enrollment_loop(self) -> None:
        """Asynchronous execution loop for the enrollment state machine."""
        # Acquire global lock
        acquired = self._global_enrollment_lock.acquire(blocking=False)
        if not acquired:
            logger.warning("Failed to start enrollment: global lock already held.")
            return
            
        self.enrollment_in_progress.set()
        logger.info(f"Enrollment dialogue initiated for Tracker {self._current_tracker_id}")
        
        try:
            self.state = "ASKING"
            name = None
            retries = 0
            max_retries = 2
            
            # Check for microphone availability before proceeding to voice interaction
            if not self.stt.is_microphone_available():
                logger.warning("No microphone detected. Switching automatically to keyboard input.")
                self._keyboard_mode = True
                
            while retries <= max_retries:
                if self._keyboard_mode:
                    name = self._keyboard_enrollment_dialog()
                    break
                else:
                    name = self._voice_enrollment_dialog(retries)
                    if name:
                        break
                    retries += 1
                    
            if name:
                self.state = "SAVING"
                success = self._save_profile(name)
                if success:
                    self.tts.speak(f"Successfully registered. Nice to meet you, {name}!")
                    # Allow brief time for TTS queue to play
                    time.sleep(2.0)
                else:
                    self.state = "FAILED"
                    self.tts.speak("Database write failed. Enrollment cancelled.")
            else:
                self.state = "FAILED"
                self.tts.speak("Enrollment timed out or was cancelled.")
                time.sleep(2.0)
                
        except Exception as e:
            logger.error(f"Error in enrollment process: {e}", exc_info=True)
            self.state = "FAILED"
        finally:
            # Reset states and release locks
            self.state = "IDLE"
            self._current_tracker_id = None
            self._current_embedding = None
            self._current_face_crop = None
            self._keyboard_mode = False
            self.enrollment_in_progress.clear()
            self._global_enrollment_lock.release()
            logger.info("Enrollment dialogue loop terminated and resources freed.")

    def _voice_enrollment_dialog(self, retry_count: int) -> Optional[str]:
        """Runs the verbal question-and-answer sequence."""
        if retry_count == 0:
            self.tts.speak("Hello. I don't believe we have met. Can I know your name?")
        else:
            self.tts.speak("Sorry, I didn't quite catch that. Could you please say your name again?")
            
        # Wait a moment for the TTS prompt to finish speaking
        time.sleep(3.0)
        
        self.state = "LISTENING"
        # Listen for up to 6 seconds
        speech_text = self.stt.listen(timeout_s=6.0)
        if not speech_text:
            return None
            
        self.state = "EXTRACTING"
        parsed_name = self.extractor.extract_name(speech_text)
        if not parsed_name:
            return None
            
        # Confirmation sequence
        self.state = "CONFIRMING"
        self.tts.speak(f"Did you say {parsed_name}?")
        # Wait for TTS to speak
        time.sleep(2.5)
        
        # Listen for yes/no response
        response = self.stt.listen(timeout_s=5.0)
        if response:
            clean_resp = response.lower()
            if "yes" in clean_resp or "yeah" in clean_resp or "yep" in clean_resp or "correct" in clean_resp:
                return parsed_name
            elif "no" in clean_resp or "nope" in clean_resp or "false" in clean_resp:
                logger.info("User rejected name confirmation.")
                
        return None

    def _keyboard_enrollment_dialog(self) -> Optional[str]:
        """Fallback enrollment using standard terminal input instead of voice."""
        self.state = "CONSOLE_INPUT"
        self.tts.speak("Please type your name in the terminal console.")
        
        print("\n" + "="*50)
        print(f"KEYBOARD ENROLLMENT (Tracker #{self._current_tracker_id})")
        print("="*50)
        
        try:
            name = input("Enter name to register: ").strip()
            # Basic validation
            clean_name = re.sub(r"[^a-zA-Z\s]", "", name)
            if len(clean_name) >= 2:
                # Capitalize words
                final_name = " ".join([w.capitalize() for w in clean_name.split()])
                return final_name
            else:
                print("Invalid name. Must contain at least 2 alphabetic characters.")
        except Exception as e:
            logger.error(f"Console input error: {e}")
            
        return None

    def _save_profile(self, name: str) -> bool:
        """Saves the person profile metadata and face crop image to disk and database."""
        person_id = str(uuid.uuid4())
        image_name = f"{person_id}.jpg"
        image_path = os.path.join(self.image_dir, image_name)
        
        # Save face crop to data/face_images/
        try:
            if self._current_face_crop is not None and self._current_face_crop.size > 0:
                cv2.imwrite(image_path, self._current_face_crop)
                logger.info(f"Saved enrolled face crop to {image_path}")
            else:
                image_path = None
        except Exception as e:
            logger.error(f"Failed to save face crop image: {e}")
            image_path = None
            
        # Create Person model
        now = datetime.datetime.now()
        person = Person(
            id=person_id,
            name=name,
            embedding=self._current_embedding,
            is_named=True,
            face_image_path=image_path,
            created_at=now,
            updated_at=now,
            last_seen=now,
            seen_count=1
        )
        
        # Check if the name already exists. If so, merge or update
        existing_person = self.db.get_person_by_name(name)
        if existing_person:
            logger.warning(f"A person with name {name} already exists. Updating existing entry instead.")
            # Update embedding and timestamps
            existing_person.embedding = person.embedding
            existing_person.face_image_path = person.face_image_path or existing_person.face_image_path
            existing_person.record_visit()
            return self.db.update_person(existing_person)
            
        return self.db.add_person(person)
