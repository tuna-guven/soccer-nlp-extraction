import spacy
import pandas as pd

nlp = spacy.load("en_core_web_sm")

def extract_entities(text):
    """
    Extracts PERSON (Players) and ORG (Teams) using NER.
    [cite: 29, 30]
    """
    doc = nlp(text)
    entities = []
    
    for ent in doc.ents:
        if ent.label_ in ["PERSON", "ORG"]:
            entities.append({"text": ent.text, "label": ent.label_})
            
    return pd.DataFrame(entities).drop_duplicates()

def detect_events(text):
    """
    Rule-based detection for Goals, Fouls, Cards, etc.
    [cite: 32, 33, 34, 35]
    """
    events = []
    doc = nlp(text.lower())
    
    # Simple keyword dictionary based on project description
    keywords = {
        "Goal": ["score", "goal", "net", "finishes"],
        "Foul": ["foul", "tackle", "trip"],
        "Card": ["yellow card", "red card", "booking", "sent off"],
        "Offside": ["offside", "flag is up"],
        "Substitution": ["substitution", "coming off", "replacement"]
    }
    
    for sent in doc.sents:
        for event_type, words in keywords.items():
            if any(w in sent.text for w in words):
                events.append({
                    "event_type": event_type,
                    "description": sent.text
                })
                break # Avoid double counting same sentence
                
    return pd.DataFrame(events)