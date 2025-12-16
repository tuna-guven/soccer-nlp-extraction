import torch
from transformers import pipeline

class ASREngine:
    def __init__(self, model_name="openai/whisper-small"):
        """
        Initializes the Whisper ASR pipeline.
        [cite: 21, 59]
        """
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"Loading ASR model ({model_name}) on {device}...")
        
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            chunk_length_s=30,
            device=device,
        )

    def transcribe(self, audio_path):
        print("Transcribing audio... (this may take a while)")
        prediction = self.pipe(audio_path, return_timestamps=True)
        return prediction  # Returns dict with 'text' and 'chunks'