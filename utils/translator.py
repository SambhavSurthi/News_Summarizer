# Multilingual translation logic
# utils/translator.py
from transformers import pipeline

def load_translator(src_lang="en", tgt_lang="fr"):
    """Load multilingual translation model."""
    model_name = f"Helsinki-NLP/opus-mt-{src_lang}-{tgt_lang}"
    return pipeline("translation", model=model_name)

def translate_text(text, translator):
    """Translate text using pipeline."""
    return translator(text)[0]["translation_text"]
