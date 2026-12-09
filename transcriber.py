"""Audio transcription pipeline: validate -> FFmpeg convert -> Faster-Whisper -> segments."""
import os
import subprocess

ALLOWED = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
MAX_MB = 100
SAMPLE_RATE = 16000

_model = None


def get_model():
    """Load the model once and reuse it."""
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel("base", device="cpu", compute_type="int8")
    return _model


def validate(path):
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED:
        raise ValueError(f"Unsupported format: {ext}")
    size = os.path.getsize(path)
    if size == 0:
        raise ValueError("File is empty")
    if size > MAX_MB * 1024 * 1024:
        raise ValueError(f"File larger than {MAX_MB} MB")


def load_audio(path):
    """FFmpeg converts any input to 16 kHz mono float32 and streams it to memory."""
    import numpy as np
    try:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-vn",
             "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
            check=True, capture_output=True).stdout
    except subprocess.CalledProcessError:
        raise ValueError("Could not decode file (corrupt or not audio)")
    audio = np.frombuffer(out, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("No audio found in file")
    return audio


def transcribe(path):
    validate(path)
    audio = load_audio(path)
    segments, info = get_model().transcribe(audio, vad_filter=True)
    result = {"language": info.language,
              "duration": round(len(audio) / SAMPLE_RATE, 2),
              "segments": []}
    for s in segments:  # lazy generator, 30 s windows internally
        result["segments"].append({"start": round(s.start, 2),
                                   "end": round(s.end, 2),
                                   "text": s.text.strip()})
    result["full_text"] = " ".join(x["text"] for x in result["segments"])
    return result


if __name__ == "__main__":
    import json, sys
    print(json.dumps(transcribe(sys.argv[1]), indent=2))
