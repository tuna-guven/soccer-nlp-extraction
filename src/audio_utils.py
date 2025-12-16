import subprocess
import os

def extract_audio(video_path, output_audio_path):
    """
    Extracts audio from video using FFmpeg.
    [cite: 17, 18, 58]
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Command to extract audio: -i input -vn (no video) -acodec pcm_s16le (wav)
    command = [
        "ffmpeg",
        "-i", video_path,
        "-vn", 
        "-acodec", "pcm_s16le",
        "-ar", "16000", # 16kHz is good for ASR
        "-ac", "1",     # Mono channel
        output_audio_path,
        "-y"            # Overwrite if exists
    ]
    
    try:
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Audio extracted successfully: {output_audio_path}")
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg Error: {e}")