import pytest

from src.domain.name_extractor import NameExtractor

def test_name_extractor_patterns():
    extractor = NameExtractor()
    
    assert extractor.extract_name("my name is Rahul") == "Rahul"
    assert extractor.extract_name("i am Priya") == "Priya"
    assert extractor.extract_name("i'm Shanmuk") == "Shanmuk"
    assert extractor.extract_name("call me Rahul") == "Rahul"
    assert extractor.extract_name("this is Priya") == "Priya"

def test_name_extractor_fallbacks():
    extractor = NameExtractor()
    
    # Single word input
    assert extractor.extract_name("Rahul") == "Rahul"
    assert extractor.extract_name("  priya  ") == "Priya"
    
    # Words with noise
    assert extractor.extract_name("hello i am Rahul please") == "Rahul"

def test_name_extractor_filters_stopwords():
    extractor = NameExtractor()
    
    # Conversational answers should be filtered out
    assert extractor.extract_name("yes") is None
    assert extractor.extract_name("no") is None
    assert extractor.extract_name("hello") is None
    
    # Invalid characters or numbers
    assert extractor.extract_name("1234") is None
    assert extractor.extract_name("R") is None # Too short
