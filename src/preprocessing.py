import spacy

nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    """
    Performs tokenization, stopword removal, and lemmatization.
    [cite: 23, 26, 27]
    """
    doc = nlp(text)
    
    clean_tokens = []
    for token in doc:
        # Filter noise: Not a stopword, not punctuation, and is alpha-numeric
        if not token.is_stop and not token.is_punct and token.is_alpha:
            clean_tokens.append(token.lemma_.lower())
            
    return " ".join(clean_tokens)

def get_sentences(text):
    """Segment text into sentences [cite: 24]"""
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents]