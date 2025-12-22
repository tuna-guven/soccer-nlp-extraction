import nltk
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer

# Ensure VADER lexicon is present
try: nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError: nltk.download('vader_lexicon', quiet=True)

sia = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = sia.polarity_scores(text)['compound']
    sentiment = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
    return sentiment, score

def extract_entities(text):
    entities = []
    print("Extracting Entities...")
    
    for sent in nltk.sent_tokenize(text):
        for chunk in nltk.ne_chunk(nltk.pos_tag(nltk.word_tokenize(sent))):
            if hasattr(chunk, 'label'):
                entities.append({
                    "text": " ".join(c[0] for c in chunk),
                    "label": chunk.label()
                })
    return pd.DataFrame(entities).drop_duplicates()

def detect_events(text):
    events = []
    keywords = {
        "Goal": ["score", "goal", "net", "finish", "scores"],
        "Foul": ["foul", "tackle", "trip", "push", "free kick"],
        "Card": ["yellow card", "red card", "booking", "sent off"],
        "Offside": ["offside", "flag is up", "linesman"],
        "Substitution": ["substitution", "sub", "coming off"],
        "Injury": ["injury", "hurt", "stretcher", "medical"]
    }
    
    print("Detecting Events...")
    for sent in nltk.sent_tokenize(text):
        sentiment, score = get_sentiment(sent)
        for event, words in keywords.items():
            if any(w in sent.lower() for w in words):
                events.append({
                    "event": event,
                    "description": sent,
                    "sentiment": sentiment,
                    "intensity": abs(score)
                })
                break
    return pd.DataFrame(events)