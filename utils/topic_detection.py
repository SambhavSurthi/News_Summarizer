# Topic detection using improved classifier with keyword fallback
# utils/topic_detection.py
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import re

# Sports keywords for improved detection
SPORTS_KEYWORDS = [
    'sport', 'sports', 'game', 'games', 'player', 'players', 'team', 'teams', 
    'match', 'matches', 'tournament', 'championship', 'league', 'coach', 
    'football', 'soccer', 'basketball', 'baseball', 'tennis', 'cricket', 
    'hockey', 'golf', 'rugby', 'olympics', 'athlete', 'athletes', 'racing',
    'race', 'stadium', 'score', 'scored', 'win', 'won', 'victory', 'defeat',
    'playoff', 'season', 'quarter', 'halftime', 'referee', 'foul', 'goal',
    'touchdown', 'home run', 'match point', 'gold medal', 'silver medal'
]

# Business keywords
BUSINESS_KEYWORDS = [
    'business', 'company', 'companies', 'corporate', 'market', 'markets',
    'stock', 'stocks', 'trading', 'trade', 'economy', 'economic', 'profit',
    'revenue', 'sales', 'earnings', 'quarterly', 'financial', 'finance',
    'bank', 'banks', 'banking', 'investment', 'investor', 'investors',
    'ceo', 'executive', 'shareholder', 'merger', 'acquisition', 'ipo'
]

# Sci/Tech keywords
SCITECH_KEYWORDS = [
    'technology', 'tech', 'science', 'scientific', 'research', 'study',
    'computer', 'software', 'hardware', 'digital', 'artificial intelligence',
    'ai', 'machine learning', 'algorithm', 'data', 'innovation', 'startup',
    'internet', 'online', 'app', 'application', 'device', 'robot', 'robotics',
    'space', 'nasa', 'satellite', 'engineering', 'engineer', 'medical', 'medicine'
]

# World/Politics keywords
WORLD_KEYWORDS = [
    'political', 'politics', 'government', 'president', 'minister', 'election',
    'voting', 'vote', 'policy', 'law', 'legal', 'court', 'judge', 'war',
    'peace', 'country', 'countries', 'nation', 'international', 'diplomatic',
    'embassy', 'treaty', 'agreement', 'summit', 'conference', 'united nations'
]

def load_topic_dataset(sample_size=10000):
    """Load AG News dataset for topic classification."""
    try:
        dataset = load_dataset("ag_news", split="train")
        sample_size = min(sample_size, len(dataset))
        texts = dataset["text"][:sample_size]
        labels = dataset["label"][:sample_size]
        return texts, labels
    except Exception as e:
        raise Exception(f"Failed to load topic dataset: {e}")

def train_topic_model(texts, labels):
    """Train an improved topic model using TF-IDF and Logistic Regression."""
    try:
        # Use TF-IDF for better feature extraction
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=8000,
            ngram_range=(1, 3),  # Include unigrams, bigrams, and trigrams
            min_df=2,
            max_df=0.95
        )
        
        # Use Logistic Regression for better accuracy
        classifier = LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver='lbfgs',
            multi_class='multinomial'
        )
        
        # Create pipeline
        pipeline = Pipeline([
            ('tfidf', vectorizer),
            ('classifier', classifier)
        ])
        
        pipeline.fit(texts, labels)
        
        return pipeline, vectorizer
    except Exception as e:
        raise Exception(f"Failed to train topic model: {e}")

def keyword_based_topic(text):
    """Fallback topic detection using keywords."""
    text_lower = text.lower()
    
    # Count keyword matches
    sports_score = sum(1 for kw in SPORTS_KEYWORDS if kw in text_lower)
    business_score = sum(1 for kw in BUSINESS_KEYWORDS if kw in text_lower)
    scitech_score = sum(1 for kw in SCITECH_KEYWORDS if kw in text_lower)
    world_score = sum(1 for kw in WORLD_KEYWORDS if kw in text_lower)
    
    scores = {
        "Sports": sports_score,
        "Business": business_score,
        "Sci/Tech": scitech_score,
        "World": world_score
    }
    
    # Return topic with highest score, or "World" if tied/zero
    max_score = max(scores.values())
    if max_score > 0:
        return max(scores, key=scores.get)
    return "World"

def predict_topic(text, model, vectorizer):
    """Predict topic label for a given text with improved accuracy."""
    try:
        if text is None or len(text.strip()) < 20:
            return "General"
        
        # Use keyword-based fallback for very short texts
        if len(text) < 100:
            return keyword_based_topic(text)
        
        # Use ML model for prediction
        if model is not None:
            try:
                # If model is a pipeline
                if hasattr(model, 'predict'):
                    label_id = model.predict([text])[0]
                else:
                    # If separate model and vectorizer
                    X = vectorizer.transform([text])
                    label_id = model.predict(X)[0]
                
                topics = ["World", "Sports", "Business", "Sci/Tech"]
                predicted = topics[label_id]
                
                # Verify with keyword check - if ML prediction doesn't match keywords, 
                # use weighted average
                keyword_pred = keyword_based_topic(text)
                
                # If both agree, return that
                if predicted == keyword_pred:
                    return predicted
                
                # If they disagree, use keyword-based as it's more reliable for sports
                # (sports articles often have very distinct keywords)
                text_lower = text.lower()
                sports_indicators = ['sport', 'game', 'player', 'team', 'match', 'tournament']
                if any(indicator in text_lower for indicator in sports_indicators) and keyword_pred == "Sports":
                    return "Sports"
                
                # Otherwise trust the ML model
                return predicted
                
            except Exception as e:
                print(f"ML prediction error: {e}, using keyword fallback")
                return keyword_based_topic(text)
        else:
            return keyword_based_topic(text)
            
    except Exception as e:
        print(f"Topic prediction error: {e}")
        return keyword_based_topic(text)
