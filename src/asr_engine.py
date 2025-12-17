import torch
from transformers import pipeline

class ASREngine:
    def __init__(self, model_name="openai/whisper-tiny.en"):
        # Check for GPU and get its specific name
        if torch.cuda.is_available():
            device = "cuda:0"
            gpu_name = torch.cuda.get_device_name(0)
            print(f"Loading ASR ({model_name}) on GPU: {gpu_name}")
            torch_dtype = torch.float16
        else:
            device = "cpu"
            print(f"Loading ASR ({model_name}) on CPU")
            torch_dtype = torch.float32

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=device,
            torch_dtype=torch_dtype,
            chunk_length_s=30, # Handles long audio files automatically
        )

    def transcribe(self, audio_path):
        print("Transcribing audio... (this may take a while)")
        # We pass return_timestamps=True to prevent the "long-form" error
        result = self.pipe(audio_path, batch_size=8, return_timestamps=True)
            
        return {"text": result["text"]}