import os
from src.audio_utils import extract_audio
from src.asr_engine import ASREngine
from src.preprocessing import clean_text, get_sentences
from src.entity_extraction import extract_entities, detect_events
from src.sentiment import SentimentAnalyzer
from src.summarizer import MatchSummarizer

# Configuration
VIDEO_PATH = "data/raw_videos/match_clip.mp4" # Put your video here
AUDIO_PATH = "data/extracted_audio/match_audio.wav"

def main():
    print("=== NLP Sports Pipeline Started ===")
    
    # Step 1: Video to Audio 
    if not os.path.exists(AUDIO_PATH):
        extract_audio(VIDEO_PATH, AUDIO_PATH)
    
    # Step 2: ASR (Speech to Text) [cite: 19]
    asr = ASREngine()
    transcript_result = asr.transcribe(AUDIO_PATH)
    full_text = transcript_result['text']
    print(f"\n[Raw Text Sample]: {full_text[:200]}...\n")
    
    # Step 3: Preprocessing [cite: 22]
    sentences = get_sentences(full_text)
    
    # Step 4: Insight Extraction [cite: 28]
    print("--- Extracting Insights ---")
    
    # 4a. NER (Players/Teams) [cite: 29]
    entities_df = extract_entities(full_text)
    print(f"Entities Found:\n{entities_df.head()}\n")
    
    # 4b. Event Detection [cite: 31]
    events_df = detect_events(full_text)
    print(f"Events Detected:\n{events_df.head()}\n")
    
    # 4c. Sentiment Analysis [cite: 39]
    sentiment_tool = SentimentAnalyzer()
    # Analyze the sentiment of the first valid event found
    if not events_df.empty:
        example_event = events_df.iloc[0]['description']
        score = sentiment_tool.analyze(example_event)
        print(f"Sentiment of first event: {score}")

    # Step 5: Summarization [cite: 42]
    print("\n--- Generating Match Summary ---")
    summarizer = MatchSummarizer()
    summary = summarizer.summarize(full_text)
    print(f"SUMMARY: {summary}")
    
    print("\n=== Pipeline Complete ===")

if __name__ == "__main__":
    main()