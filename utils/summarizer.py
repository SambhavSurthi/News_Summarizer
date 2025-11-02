# Summarization logic with topic-awareness and length control
# utils/summarizer.py
from transformers import pipeline

def load_summarizer(model_name="facebook/bart-large-cnn"):
    """Load the summarization model."""
    try:
        return pipeline("summarization", model=model_name)
    except Exception as e:
        # Fallback to a smaller model if the main one fails
        print(f"Warning: Could not load {model_name}, trying facebook/bart-large-cnn")
        return pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(text, model, summary_length="medium"):
    """Generate summary with length control."""
    length_map = {
        "very_short": (15, 30),
        "short": (30, 60),
        "medium": (60, 120),
        "long": (120, 180),
        "detailed": (180, 250),
        "very_detailed": (250, 350)
    }
    min_len, max_len = length_map.get(summary_length, (60, 120))
    
    # Truncate input if too long (BART has token limits)
    max_input_length = 1024
    if len(text) > max_input_length:
        text = text[:max_input_length]
    
    try:
        result = model(text, max_length=max_len, min_length=min_len, do_sample=False)
        if isinstance(result, list) and len(result) > 0:
            return result[0]['summary_text']
        else:
            return str(result)
    except Exception as e:
        raise Exception(f"Summarization failed: {e}")
