import subprocess
import os

def extract_audio(video_path, output_audio_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
        
    command = [
        "ffmpeg", "-i", video_path, "-vn", 
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        output_audio_path, "-y"
    ]
    # Simple call using system FFmpeg
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Audio extracted: {output_audio_path}")