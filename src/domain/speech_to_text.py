import os
import json
import queue
import logging
import urllib.request
import zipfile
from typing import Optional
import sounddevice as sd

# Lazy import of vosk to avoid failure on startup
vosk = None

logger = logging.getLogger("FaceRecognitionSystem")

class SpeechToText:
    """
    Manages offline speech-to-text transcription using the Vosk library.
    Automatically downloads and extracts the small English acoustic model if not present.
    Integrates with `sounddevice` for hardware audio streaming.
    """
    
    def __init__(self, config_manager):
        global vosk
        if vosk is None:
            import vosk as vk
            vosk = vk
            
        self.cfg = config_manager
        voice_cfg = self.cfg.get("voice")
        
        self.stt_enabled = voice_cfg.get("stt_enabled", True)
        self.model_path = voice_cfg.get("vosk_model_path", "data/vosk_model")
        self.model_url = voice_cfg.get("vosk_model_url")
        
        self._model = None
        self._audio_queue = queue.Queue()
        self._sample_rate = 16000  # Vosk models are optimized for 16kHz audio
        
        if self.stt_enabled:
            self._ensure_model_exists()
            self._init_model()

    def _ensure_model_exists(self) -> None:
        """Checks if a valid Vosk model directory exists, otherwise downloads it."""
        # Find any subfolder in model_path which contains 'am/final.mdl' or 'conf/'
        # Since we unzip the model, it might be inside a subfolder like 'vosk-model-small-en-us-0.15/'
        if os.path.exists(self.model_path) and len(os.listdir(self.model_path)) > 0:
            # Check if there is a model files inside
            for root, dirs, files in os.walk(self.model_path):
                if "am/final.mdl" in [f"{d}/final.mdl" for d in dirs] or "final.mdl" in files:
                    logger.info("Found existing Vosk model in local storage.")
                    return
                    
        # Download and extract the model
        os.makedirs(self.model_path, exist_ok=True)
        zip_path = os.path.join(self.model_path, "model.zip")
        
        logger.info(f"Downloading Vosk speech model from {self.model_url}...")
        try:
            # Custom download progress hook to write to logs/console
            def progress_hook(count, block_size, total_size):
                percent = int(count * block_size * 100 / total_size)
                if percent % 10 == 0:
                    logger.info(f"Vosk Download: {percent}% complete")
                    
            urllib.request.urlretrieve(self.model_url, zip_path, progress_hook)
            
            logger.info("Extracting model archive...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.model_path)
                
            os.remove(zip_path)
            logger.info("Vosk model successfully downloaded and extracted.")
        except Exception as e:
            logger.critical(f"Failed to retrieve offline STT model: {e}", exc_info=True)
            self.stt_enabled = False

    def _init_model(self) -> None:
        """Loads the Vosk Model from the disk directory."""
        if not self.stt_enabled:
            return
            
        try:
            # Locate the exact directory containing 'final.mdl'
            actual_model_dir = self.model_path
            for root, dirs, files in os.walk(self.model_path):
                if "final.mdl" in files:
                    actual_model_dir = root
                    break
                    
            logger.info(f"Loading Vosk model from: {actual_model_dir}")
            self._model = vosk.Model(actual_model_dir)
            logger.info("Vosk acoustic model successfully loaded into memory.")
        except Exception as e:
            logger.error(f"Failed to load Vosk model: {e}", exc_info=True)
            self.stt_enabled = False

    def listen(self, timeout_s: float = 6.0) -> Optional[str]:
        """
        Listens for audio using the default microphone input
        and returns the transcribed string result.
        
        Blocks the calling thread until text is recognized or timeout is reached.
        """
        if not self.stt_enabled or self._model is None:
            logger.warning("STT is disabled or model failed to load. Skipping transcription.")
            return None
            
        # Drain queue
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
                
        # Define callback for sounddevice stream
        def callback(indata, frames, time_info, status):
            if status:
                logger.warning(f"Audio stream status warning: {status}")
            self._audio_queue.put(bytes(indata))
            
        recognizer = vosk.KaldiRecognizer(self._model, self._sample_rate)
        
        logger.info("Microphone input active. Listening...")
        
        try:
            # Use raw 16-bit mono PCM stream
            with sd.RawInputStream(
                samplerate=self._sample_rate, 
                channels=1, 
                dtype='int16', 
                callback=callback
            ):
                start_time = time.time()
                while time.time() - start_time < timeout_s:
                    try:
                        # Non-blocking get with short timeout
                        data = self._audio_queue.get(timeout=0.5)
                    except queue.Empty:
                        continue
                        
                    if recognizer.AcceptWaveform(data):
                        result_json = recognizer.Result()
                        result = json.loads(result_json)
                        text = result.get("text", "")
                        if text:
                            logger.info(f"Voice Transcription matched: '{text}'")
                            return text
                            
                # Fallback to partial result at timeout
                partial_json = recognizer.FinalResult()
                partial = json.loads(partial_json)
                text = partial.get("text", "")
                if text:
                    logger.info(f"Final transcribed text: '{text}'")
                    return text
                    
                logger.warning("Listening timed out with no transcription results.")
                return None
        except Exception as e:
            logger.error(f"Microphone recording stream error: {e}", exc_info=True)
            return None
            
    def is_microphone_available(self) -> bool:
        """Queries sounddevice to see if any input devices exist."""
        try:
            devices = sd.query_devices()
            for d in devices:
                if d.get("max_input_channels", 0) > 0:
                    return True
            return False
        except Exception as e:
            logger.error(f"Error querying audio hardware: {e}")
            return False
            
    def get_input_device_name(self) -> str:
        """Returns the default recording device name."""
        try:
            default_device_idx = sd.default.device[0]
            if default_device_idx >= 0:
                return sd.query_devices(default_device_idx).get("name", "Unknown")
            return "None"
        except Exception:
            return "Error Querying Mic"
