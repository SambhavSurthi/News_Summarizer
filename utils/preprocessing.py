# Preprocessing utilities
# utils/preprocessing.py
try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

try:
    from langdetect import detect
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

import re

def load_news_data(split="train", sample_size=500):
    """Load CNN/DailyMail dataset for summarization."""
    if load_dataset is None:
        raise ImportError("datasets library not available")
    try:
        dataset = load_dataset("ccdv/cnn_dailymail", "3.0.0", split=split)
        return dataset.select(range(min(sample_size, len(dataset))))
    except Exception as e:
        raise Exception(f"Failed to load news data: {e}")

def clean_text(text):
    """Basic text cleaning."""
    if not text:
        return ""
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove extra punctuation
    text = re.sub(r'\.{2,}', '.', text)
    return text.strip()

def detect_language(text):
    """Detect language of a given text."""
    if not LANGDETECT_AVAILABLE:
        return "unknown"
    try:
        if not text or len(text.strip()) < 10:
            return "unknown"
        return detect(text)
    except:
        return "unknown"
