# Text-to-Speech with gTTS or pyttsx3
# utils/audio_output.py
try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False
    print("Warning: gTTS not available. Install with: pip install gtts")

import os

# gTTS supported languages (with fallbacks for unsupported Indian languages)
GTTS_LANG_FALLBACK = {
    "hi": "hi",  # Hindi - supported
    "ta": "ta",  # Tamil - supported
    "te": "te",  # Telugu - supported
    "bn": "bn",  # Bengali - supported
    "mr": "mr",  # Marathi - supported
    "gu": "gu",  # Gujarati - supported
    "kn": "kn",  # Kannada - supported
    "ml": "ml",  # Malayalam - supported
    "pa": "pa",  # Punjabi - may not be supported, fallback to hi
    "ur": "ur",  # Urdu - may not be supported, fallback to hi
    "or": "hi",  # Odia - not supported, fallback to Hindi
    "as": "hi",  # Assamese - not supported, fallback to Hindi
}

def text_to_speech(summary, filename="summary.mp3", lang="en"):
    """Generate speech from text summary with Indian language support."""
    if not GTTS_AVAILABLE:
        raise ImportError("gTTS is not installed. Install with: pip install gtts")
    
    try:
        # Truncate if too long (gTTS has limits)
        max_length = 5000
        if len(summary) > max_length:
            summary = summary[:max_length] + "..."
        
        # Use fallback language if original not supported
        tts_lang = GTTS_LANG_FALLBACK.get(lang, lang)
        
        # For unsupported languages, try to use Hindi as fallback
        try:
            tts = gTTS(text=summary, lang=tts_lang, slow=False)
            tts.save(filename)
            return filename
        except Exception as e1:
            # If language not supported, try Hindi as fallback for Indian languages
            if lang in ["pa", "ur", "or", "as"] and lang != "hi":
                print(f"⚠️ Language {lang} not fully supported by gTTS, trying Hindi fallback")
                try:
                    tts = gTTS(text=summary, lang="hi", slow=False)
                    tts.save(filename)
                    return filename
                except Exception as e2:
                    # Last resort: English
                    print(f"⚠️ Hindi fallback also failed, using English")
                    tts = gTTS(text=summary, lang="en", slow=False)
                    tts.save(filename)
                    return filename
            else:
                # For other errors, try English
                print(f"⚠️ TTS error for {lang}, trying English fallback: {e1}")
                tts = gTTS(text=summary, lang="en", slow=False)
                tts.save(filename)
                return filename
    except Exception as e:
        raise Exception(f"TTS generation failed: {e}")
