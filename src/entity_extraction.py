import nltk
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from tqdm import tqdm

# Initialize VADER (Download the lexicon first if needed)
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

sia = SentimentIntensityAnalyzer()

def analyze_sentiment(text):
    """
    Returns a sentiment score: Positive, Negative, or Neutral.
    """
    # Get the polarity scores (compound is the overall score)
    scores = sia.polarity_scores(text)
    compound = scores['compound']
    
    if compound >= 0.05:
        return "Positive", compound
    elif compound <= -0.05:
        return "Negative", compound
    else:
        return "Neutral", compound

def extract_entities(text):
    sentences = nltk.sent_tokenize(text)
    entities = []
    
    print("\nExtracting Entities...")
    for sent in tqdm(sentences, unit="sent", colour="green", ncols=80):
        tokens = nltk.word_tokenize(sent)
        tags = nltk.pos_tag(tokens)
        chunks = nltk.ne_chunk(tags)
        
        # Calculate sentiment for the sentence where the entity appears
        sentiment, score = analyze_sentiment(sent)
        
        for chunk in chunks:
            if hasattr(chunk, 'label'):
                entity_name = " ".join(c[0] for c in chunk)
                entities.append({
                    "text": entity_name, 
                    "label": chunk.label(),
                    "sentiment": sentiment, # <--- Added this
                    "sentiment_score": score
                })
            
    return pd.DataFrame(entities).drop_duplicates()

def detect_events(text):
    events = []
    sentences = nltk.sent_tokenize(text)
    
    keywords = {
        "Goal": ["score", "goal", "net"],
        "Foul": ["foul", "tackle", "trip"],
        "Card": ["yellow card", "red card", "booking"],
        "Substitution": ["substitution", "replacement", "coming off"]
    }
    
    print("\nDetecting Match Events...")
    for sent in tqdm(sentences, unit="sent", colour="blue", ncols=80):
        sent_lower = sent.lower()
        
        # Calculate sentiment for the event
        sentiment, score = analyze_sentiment(sent)
        
        for event_type, words in keywords.items():
            if any(w in sent_lower for w in words):
                events.append({
                    "event_type": event_type,
                    "description": sent,
                    "sentiment": sentiment, # <--- Added this
                    "intensity": abs(score) # Use absolute score as "Intensity"
                })
                break
                
    return pd.DataFrame(events)