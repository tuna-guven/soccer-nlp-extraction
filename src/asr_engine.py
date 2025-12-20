import torch
import numpy as np
import scipy.io.wavfile as wav
from transformers import WhisperProcessor, WhisperForConditionalGeneration

class ASREngine:
    def __init__(self, model="openai/whisper-tiny.en"):
        # Setup Device
        if torch.cuda.is_available():
            self.device = "cuda:0"
            device_name = torch.cuda.get_device_name(0)
        else:
            self.device = "cpu"
            device_name = "CPU"
            
        print(f"Loading ASR ({model}) on {device_name}...")
        
        self.processor = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model).to(self.device)
        
        # --- FIX: Clear deprecated settings from BOTH config locations ---
        self.model.config.forced_decoder_ids = None
        self.model.generation_config.forced_decoder_ids = None 

    def transcribe(self, audio_path):
        rate, data = wav.read(audio_path)
        # Normalize int16 audio to float32 (-1 to 1)
        if data.dtype == np.int16: data = data.astype(np.float32) / 32768.0

        chunk_len = 30 * 16000
        transcript = []
        print(f"Transcribing {len(data)/rate:.1f}s audio...")

        for i in range(0, len(data), chunk_len):
            # Process 30s chunk
            inputs = self.processor(data[i:i+chunk_len], sampling_rate=16000, return_tensors="pt").input_features.to(self.device)
            mask = torch.ones(inputs.shape[0], 3000, dtype=torch.long, device=self.device)
            
            # Generate (clean call without deprecated args)
            generated_ids = self.model.generate(inputs, attention_mask=mask, pad_token_id=self.processor.tokenizer.pad_token_id)
            transcript.append(self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0])
            
            print(f"Progress: {min((i+chunk_len)/len(data)*100, 100):.0f}%", end="\r")

        print("\nDone.")
        return {"text": " ".join(transcript)}