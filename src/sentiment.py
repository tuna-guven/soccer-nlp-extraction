from transformers import pipeline

class SentimentAnalyzer:
    def __init__(self):
        # Using a generic sentiment model
        self.pipe = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
        
    def analyze(self, text):
        """
        Detects positive (exciting) vs negative/neutral moments.
        [cite: 40, 41]
        """
        # Truncate text to 512 tokens for BERT
        return self.pipe(text[:512])