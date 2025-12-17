import nltk
import pandas as pd
from tqdm import tqdm  # Import the progress bar library

# Initialize NLTK resources (Clean Setup)
try:
    nltk.data.find('chunkers/maxent_ne_chunker')
except LookupError:
    # Just in case setup_nlp.py wasn't run
    pass 

def extract_entities(text):
    """
    Extracts proper nouns (Players/Teams) with a progress bar.
    """
    # 1. Split text into sentences first so we can track progress
    sentences = nltk.sent_tokenize(text)
    entities = []
    
    print("\nExtracting Entities (Players, Teams)...")
    
    # 2. Loop with tqdm to show the progress bar
    # colour='green' makes it visually distinct
    for sent in tqdm(sentences, unit="sent", colour="green", ncols=80):
        
        tokens = nltk.word_tokenize(sent)
        tags = nltk.pos_tag(tokens)
        chunks = nltk.ne_chunk(tags)
        
        for chunk in chunks:
            if hasattr(chunk, 'label'):
                # Join multi-word entities (e.g., "Kevin De Bruyne")
                entity_name = " ".join(c[0] for c in chunk)
                entities.append({"text": entity_name, "label": chunk.label()})
            
    return pd.DataFrame(entities).drop_duplicates()

def detect_events(text):
    """
    Detects match events with a progress bar.
    """
    events = []
    sentences = nltk.sent_tokenize(text)
    
    keywords = {
        "Goal": ["score", "goal", "net"],
        "Foul": ["foul", "tackle", "trip"],
        "Card": ["yellow card", "red card", "booking"],
        "Substitution": ["substitution", "replacement", "coming off"]
    }
    
    print("\nDetecting Match Events...")
    
    # 2. Loop with tqdm (colour='blue' to distinguish from the step above)
    for sent in tqdm(sentences, unit="sent", colour="blue", ncols=80):
        sent_lower = sent.lower()
        for event_type, words in keywords.items():
            if any(w in sent_lower for w in words):
                events.append({
                    "event_type": event_type,
                    "description": sent
                })
                break
                
    return pd.DataFrame(events)