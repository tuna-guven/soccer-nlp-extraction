import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re

""" # Ensure NLTK resources are available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet') """

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    """
    Simple cleaning: Lowercase, remove non-alpha, remove stopwords.
    """
    # Remove punctuation/numbers using regex
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = nltk.word_tokenize(text.lower())
    
    clean_tokens = [
        lemmatizer.lemmatize(word) 
        for word in tokens 
        if word not in stop_words
    ]
    return " ".join(clean_tokens)

def get_sentences(text):
    """Segment text into sentences using NLTK."""
    return nltk.sent_tokenize(text)