# Automated Soccer Match Analysis Pipeline

## Overview
This project is an end-to-end Natural Language Processing (NLP) pipeline designed to automatically analyze full-length soccer match videos. It transforms raw commentary audio into structured insights, generating Match Summaries, Event Logs, and Entity Databases (Players/Teams).

The system overcomes the challenges of processing long-form audio (90+ minutes) on consumer hardware by utilizing Manual Chunking, Half-Precision (FP16) Inference, and Dynamic Text Segmentation.

---

## Key Features

### 1. Automatic Speech Recognition (ASR)
* **Engine:** OpenAI Whisper (`openai/whisper-tiny.en`).
* **Optimization:** Implements a custom **Manual Chunking** strategy (30s windows) with explicit attention masking to prevent hallucinations and repetition loops common in long audio files.

### 2. Named Entity Recognition (NER)
* **Engine:** NLTK Maximum Entropy Chunker.
* **Function:** Extracts and categorizes key entities:
    * **Players / Officials** (PERSON)
    * **Teams / Organizations** (ORGANIZATION)
    * **Stadiums / Locations** (GPE)

### 3. Event Detection & Sentiment Analysis
* **Engine:** Rule-based keywords + VADER Sentiment Analysis.
* **Function:** Detects key match events (Goals, Fouls, Offsides, Red Cards) and analyzes the **emotional intensity** of the commentary to distinguish routine plays from exciting moments.

### 4. Abstractive Summarization
* **Engine:** Facebook BART (`facebook/bart-large-cnn`).
* **Optimization:**
    * **FP16 Inference:** Runs the large 1.6GB model on 4GB VRAM GPUs (RTX 3050).
    * **Dynamic Chunking:** Intelligently splits the transcript into segments to respect the Transformer context window (1024 tokens) without cutting sentences mid-thought.

---

## Tech Stack & Requirements

* **Python:** 3.8+
* **Machine Learning:** PyTorch (CUDA supported), Hugging Face Transformers
* **NLP:** NLTK, VADER
* **Audio Processing:** FFmpeg, SciPy, NumPy

### Prerequisites
You must have **FFmpeg** installed and added to your system PATH.

### Installation

1.  Create a virtual environment:
    ```bash
    python -m venv .venv
    .venv\Scripts\activate  # Windows
    source .venv/bin/activate # Mac/Linux
    ```

2.  Install dependencies:
    ```bash
    pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
    pip install transformers nltk scipy numpy pandas
    ```

3.  Download NLTK Data (Run once in Python):
    ```python
    import nltk
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('maxent_ne_chunker')
    nltk.download('words')
    nltk.download('vader_lexicon')
    ```

---

## Project Structure

```plaintext
soccer-nlp-extraction/
├── input/                  # Place raw match videos here (.mp4)
├── output/                 # Generated results (Summaries, CSV logs)
├── src/
│   ├── asr_engine.py       # Whisper ASR with Manual Chunking
│   ├── entity_extraction.py# NER, Event Detection & VADER Sentiment
│   ├── summarization.py    # BART Summarizer with FP16 & Dynamic Chunking
│   └── utils.py            # Helper functions (File I/O)
├── main.py                 # Main execution pipeline
├── requirements.txt        # Python dependencies
└── README.md               # Project Documentation