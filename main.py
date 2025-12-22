import os
import sys

sys.path.append(os.getcwd())

from src.audio_utils import extract_audio
from src.asr_engine import ASREngine
from src.preprocessing import clean_text, get_sentences
from src.entity_extraction import extract_entities, detect_events
from src.summarization import Summarizer

# Paths
VIDEO_PATH = "data/raw_videos/2018_FIFA_World_Cup.webm"
AUDIO_PATH = "data/extracted_audio/2018_FIFA_World_Cup.wav"

def main():
    print("=== Simple NLP Football Pipeline ===")
    
    # 1. Audio Extraction
    if not os.path.exists(AUDIO_PATH):
        print("Extracting audio...")
        extract_audio(VIDEO_PATH, AUDIO_PATH)
    
    # 2. Transcription (Directly from raw audio)
    asr = ASREngine()
    result = asr.transcribe(AUDIO_PATH)
    text = result['text']
    print(f"\nTRANSCRIPT:\n{text[:500]}...\n")
    
    # 3. Preprocessing
    print("Cleaning text...")
    cleaned = clean_text(text)
    
    # 4. Extraction
    print("Extracting insights...")
    events = detect_events(text)
    entities = extract_entities(text)
    
    print(f"\nFound {len(events)} events and {len(entities)} entities.")
    if not events.empty:
        print("\nTop Events:")
        print(events.head())
        
    if not entities.empty:
        print("\nTop Entities:")
        print(entities.head())

    # 5. Summarization
    summarizer = Summarizer()
    summary = summarizer.summarize(text)
    
    print("\n=== MATCH HIGHLIGHT SUMMARY ===")
    print(summary)

if __name__ == "__main__":
    main()