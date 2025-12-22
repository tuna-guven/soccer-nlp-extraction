import torch
from transformers import pipeline

class Summarizer:
    def __init__(self, model="facebook/bart-large-cnn"):
        self.device = 0 if torch.cuda.is_available() else -1
        print(f"Loading Summarizer ({model}) on {'GPU' if self.device==0 else 'CPU'}...")
        
        self.pipe = pipeline(
            "summarization", 
            model=model, 
            device=self.device, 
            torch_dtype=torch.float16 if self.device == 0 else torch.float32
        )
        
        # Clear specific config to prevent "max_new_tokens" warnings
        if hasattr(self.pipe.model.generation_config, "max_new_tokens"):
            self.pipe.model.generation_config.max_new_tokens = None

    def summarize(self, text, chunk_size=3000):
        print(f"Summarizing {len(text)} chars...")
        # Create chunks
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        res = []
        
        for i, chunk in enumerate(chunks):
            if len(chunk.split()) < 20: continue
            
            try:
                # Dynamic length logic: target 140 words, but never more than 50% of source text
                d_max = min(140, int(len(chunk.split()) * 0.5))
                d_min = min(40, d_max - 1)
                
                out = self.pipe(chunk, max_length=d_max, min_length=d_min, truncation=True)
                res.append(out[0]['summary_text'])
                print(f"Part {i+1}/{len(chunks)} done", end="\r")
            except Exception: pass

        print("\nDone.")
        return " ".join(res)