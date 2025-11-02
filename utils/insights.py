# Summary insights: stats, sentiment, overlap
# utils/insights.py
try:
    from textblob import TextBlob
except ImportError:
    TextBlob = None
    print("Warning: TextBlob not available, sentiment analysis will be limited")

import time

def compute_insights(original, summary, entity_overlap, start_time=None):
    """Compute summarization insights."""
    if start_time is None:
        start_time = time.time()
    
    try:
        # Reduction ratio
        if len(original) > 0:
            reduction = round((1 - len(summary) / len(original)) * 100, 2)
        else:
            reduction = 0
        
        # Sentiment analysis
        if TextBlob is not None:
            try:
                sentiment_orig = TextBlob(original).sentiment.polarity
                sentiment_summ = TextBlob(summary).sentiment.polarity
                sentiment_shift = round(sentiment_summ - sentiment_orig, 2)
            except:
                sentiment_shift = 0.0
        else:
            # Simple heuristic if TextBlob unavailable
            sentiment_shift = 0.0
        
        duration = round(time.time() - start_time, 2)
        
        return {
            "reduction_ratio": f"{reduction}%",
            "entity_overlap": f"{entity_overlap}%",
            "sentiment_shift": sentiment_shift,
            "processing_time": f"{duration}s"
        }
    except Exception as e:
        return {
            "reduction_ratio": "N/A",
            "entity_overlap": f"{entity_overlap}%",
            "sentiment_shift": 0.0,
            "processing_time": "N/A"
        }
