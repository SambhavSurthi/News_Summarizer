# Generate short AI headline
# utils/headline_generator.py
def generate_headline(model, text):
    """Generate a short headline from the article."""
    try:
        # Truncate input if too long
        max_input_length = 512
        if len(text) > max_input_length:
            text = text[:max_input_length]
        
        result = model(text, max_length=30, min_length=10, do_sample=False)
        if isinstance(result, list) and len(result) > 0:
            headline = result[0]['summary_text']
            # Clean up the headline
            headline = headline.strip()
            # Ensure it ends properly
            if not headline.endswith(('.', '!', '?')):
                headline = headline.rstrip('.') + '.'
            return headline
        else:
            return "AI-generated headline unavailable"
    except Exception as e:
        print(f"Headline generation error: {e}")
        return "AI-generated headline unavailable"
