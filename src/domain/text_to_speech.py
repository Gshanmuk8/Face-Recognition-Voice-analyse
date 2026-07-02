import threading
import queue
import logging
import time
from typing import Optional

# Lazy import to avoid crash if pyttsx3 fails to load initially
pyttsx3 = None

logger = logging.getLogger("FaceRecognitionSystem")

class TextToSpeech:
    """
    Manages non-blocking Text-to-Speech announcements.
    Spawns a background worker thread and communicates via a thread-safe Queue.
    Engine initialization occurs within the worker thread to prevent COM threading errors on Windows.
    """
    
    def __init__(self, config_manager):
        global pyttsx3
        if pyttsx3 is None:
            import pyttsx3 as p3
            pyttsx3 = p3
            
        self.cfg = config_manager
        voice_cfg = self.cfg.get("voice")
        
        self.rate = voice_cfg.get("tts_rate", 150)
        self.volume = voice_cfg.get("tts_volume", 1.0)
        self.voice_index = voice_cfg.get("tts_voice_index", 0)
        
        self._queue = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._is_running = False
        self._engine = None
        
    def start(self) -> None:
        """Starts the background voice loop."""
        if self._is_running:
            return
            
        self._is_running = True
        self._worker_thread = threading.Thread(
            target=self._voice_worker, 
            name="TTSWorkerThread", 
            daemon=True
        )
        self._worker_thread.start()
        logger.info("TextToSpeech background worker started.")
        
    def speak(self, text: str) -> None:
        """
        Enqueues a text message to be spoken.
        Returns immediately without blocking the caller.
        """
        if not self._is_running:
            logger.warning(f"TTS not running, announcement ignored: '{text}'")
            return
            
        logger.debug(f"Enqueuing announcement: '{text}'")
        self._queue.put(text)
        
    def _voice_worker(self) -> None:
        """Runs the loop inside the background thread."""
        # Initialize pyttsx3 engine inside this thread to avoid COM apartment model crashes on Windows
        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
            self._engine.setProperty("volume", self.volume)
            
            # Select voice if index is valid
            voices = self._engine.getProperty("voices")
            if voices and 0 <= self.voice_index < len(voices):
                self._engine.setProperty("voice", voices[self.voice_index].id)
                logger.info(f"TTS voice set to: {voices[self.voice_index].name}")
        except Exception as e:
            logger.critical(f"Failed to initialize TTS engine inside worker thread: {e}", exc_info=True)
            self._is_running = False
            return
            
        while self._is_running:
            try:
                # Wait for a message with a 1-second timeout to check running flag
                text = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
                
            try:
                logger.debug(f"Speaking: '{text}'")
                self._engine.say(text)
                self._engine.runAndWait()
            except Exception as e:
                logger.error(f"Error speaking text '{text}': {e}", exc_info=True)
            finally:
                self._queue.task_done()
                
        # Clean up
        self._engine = None
        logger.info("TTS background worker thread stopped.")

    def stop(self) -> None:
        """Stops the background voice worker thread."""
        self._is_running = False
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None
        # Drain the queue
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
