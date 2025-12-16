from transformers import pipeline

class MatchSummarizer:
    def __init__(self):
        # Using T5 or BART for abstractive summarization [cite: 47]
        self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        
    def summarize(self, text):
        """
        Generates a summary of the match commentary.
        """
        # Chunk text if too long (simplified for this example)
        chunk = text[:1024] 
        summary = self.summarizer(chunk, max_length=130, min_length=30, do_sample=False)
        return summary[0]['summary_text']