import re
import logging
from typing import Optional

logger = logging.getLogger("FaceRecognitionSystem")

class NameExtractor:
    """
    Cleans spoken audio transcription transcripts and
    extracts the target name using natural language regex patterns.
    """
    
    # Common words or answers to filter out so they aren't parsed as names
    STOP_WORDS = {
        "yes", "no", "yeah", "yep", "nope", "sure", "ok", "okay", "hello", "hi", 
        "hey", "please", "thank", "thanks", "computer", "system", "please", "sir"
    }
    
    # Ordered patterns to match name phrases
    # Matches: "my name is Rahul", "i am Rahul", "i'm Rahul", "call me Rahul", "it is Rahul", "it's Rahul"
    NAME_PATTERNS = [
        re.compile(r"\bmy\s+name\s+is\s+([a-zA-Z]+)", re.IGNORECASE),
        re.compile(r"\bi\s+am\s+([a-zA-Z]+)", re.IGNORECASE),
        re.compile(r"\bi'm\s+([a-zA-Z]+)", re.IGNORECASE),
        re.compile(r"\bcall\s+me\s+([a-zA-Z]+)", re.IGNORECASE),
        re.compile(r"\bit\s+is\s+([a-zA-Z]+)", re.IGNORECASE),
        re.compile(r"\bit's\s+([a-zA-Z]+)", re.IGNORECASE),
        re.compile(r"\bthis\s+is\s+([a-zA-Z]+)", re.IGNORECASE),
    ]
    
    def __init__(self):
        pass
        
    def extract_name(self, text: str) -> Optional[str]:
        """
        Parses text to extract a person's name.
        If no sentence pattern matches, falls back to returning the first non-stopwords word.
        
        Args:
            text: Raw input transcript from STT
            
        Returns:
            Sanitized capitalized name string, or None if extraction fails
        """
        if not text:
            return None
            
        cleaned_text = text.strip()
        logger.debug(f"Parsing name from: '{cleaned_text}'")
        
        # 1. Test against sentence patterns
        for pattern in self.NAME_PATTERNS:
            match = pattern.search(cleaned_text)
            if match:
                potential_name = match.group(1).strip()
                if self._is_valid_name(potential_name):
                    return potential_name.capitalize()
                    
        # 2. Fallback: Split into words and evaluate
        # If the user just spoke a single word (e.g. "Rahul") or a short phrase,
        # extract the first word that is not a stop word.
        words = [w.strip() for w in re.split(r"\s+", cleaned_text) if w.strip()]
        
        # Check words from left to right
        for word in words:
            # Filter non-alphabetic characters
            clean_word = re.sub(r"[^a-zA-Z]", "", word)
            if self._is_valid_name(clean_word):
                return clean_word.capitalize()
                
        logger.warning(f"Could not extract a valid name from transcript: '{cleaned_text}'")
        return None
        
    def _is_valid_name(self, name: str) -> bool:
        """Checks if a string represents a valid name (length, characters, and not a stop word)."""
        if not name:
            return False
            
        # Limit name lengths to prevent memory attacks or noise capture
        if len(name) < 2 or len(name) > 25:
            return False
            
        # Must contain only alphabetic characters
        if not name.isalpha():
            return False
            
        # Cannot be a conversational command / stop word
        if name.lower() in self.STOP_WORDS:
            return False
            
        return True
