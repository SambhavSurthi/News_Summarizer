# Named Entity Recognition and validation
# utils/ner_checker.py
from transformers import pipeline

def load_ner_model():
    """Load pretrained NER pipeline."""
    try:
        return pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    except Exception as e:
        # Fallback to a different model if needed
        try:
            return pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
        except:
            raise Exception(f"Failed to load NER model: {e}")

def extract_entities(text, ner_pipe):
    """Return set of named entities from text."""
    try:
        if not text or len(text.strip()) == 0:
            return set()
        # Truncate if too long
        max_length = 512
        if len(text) > max_length:
            text = text[:max_length]
        entities = ner_pipe(text)
        # Extract entity words, filtering out common words
        entity_set = set()
        for e in entities:
            word = e.get('word', '').strip()
            if word and len(word) > 2:  # Filter very short entities
                entity_set.add(word)
        return entity_set
    except Exception as e:
        print(f"Entity extraction error: {e}")
        return set()

def entity_consistency(original, summary, ner_pipe):
    """Compare entity overlap between original and summary."""
    try:
        orig_entities = extract_entities(original, ner_pipe)
        summ_entities = extract_entities(summary, ner_pipe)
        
        if not orig_entities:
            return 100.0  # No entities to check
        
        overlap = len(orig_entities & summ_entities)
        ratio = overlap / max(1, len(orig_entities))
        return round(ratio * 100, 2)
    except Exception as e:
        print(f"Entity consistency error: {e}")
        return 0.0
