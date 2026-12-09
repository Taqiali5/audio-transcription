# Audio Transcription Pipeline

Converts an audio file (WAV, MP3, M4A, OGG, FLAC) into text with timestamps per segment, using the open-source Faster-Whisper model on CPU.

## Run
```bash
pip install -r requirements.txt     # FFmpeg must be installed
python transcriber.py sample.mp3    # prints JSON
pytest tests/                       # bad-input tests
```

## Output
```json
{"language": "en", "duration": 17.38,
 "segments": [{"start": 4.0, "end": 9.36, "text": "..."}],
 "full_text": "..."}
```

## Part 1: Design decisions (tested in Google Colab)
1. **Accepting files:** `transcribe(path)` checks extension, empty file and size limit (100 MB) before any work. Tested: a .txt, a corrupt MP3 and an empty WAV were each rejected with a clear message.
2. **Transcription:** Faster-Whisper "base", int8, CPU. Local, no API key or per-minute cost, audio stays on the machine. VAD skips silence.
3. **Timestamps:** each segment returns `start`, `end`, `text`. On a 4.3 min file, timestamps were increasing and the last segment ended at 260.72 s vs a real 260.6 s.
4. **Formats:** FFmpeg converts everything to 16 kHz mono float32 and streams it to memory (no temp files). WAV, MP3, M4A and OGG of the same speech gave the same language, 4 segments and text.
   FFmpeg is used instead of letting Faster-Whisper decode the file because a PyAV version mismatch in Colab raised `open() got an unexpected keyword argument 'metadata_errors'`; passing a NumPy array avoids PyAV decoding.
5. **Long audio:** audio is held in RAM at about 3.8 MB/min (about 460 MB for 2 h). Faster-Whisper processes it in 30 s windows and yields segments lazily. Measured on 4.3 min: 60 segments in 74 s on CPU, peak process memory 878 MB including the model.

## Known limits
- Tested on one gTTS sentence repeated, not varied real speech. No accuracy test on real voices.
- No multi-hour test. The whole decoded audio is in memory.
- Part 2 below is a design only, not built.

## Part 2: System design (proposed, not built)
- **Concurrent uploads:** API validates, streams file to object storage, creates a `queued` job, returns `202` + `job_id`. Workers pull from a queue (Redis/RQ, Celery or SQS), one heavy job per worker, model loaded once. Rate limiting, max queue size (`429`), file-hash idempotency, atomic job claiming.
- **Storage:** audio in S3/MinIO with lifecycle deletion; job metadata and transcript (`jsonb` segments) in Postgres; encryption and per-user access.
- **Retries:** permanent errors fail immediately; transient errors retry with exponential backoff and jitter (max 3); visibility timeout recovers crashed workers; idempotent writes; dead-letter queue with alert and manual requeue; per-chunk checkpoints for very long files.
- **API (FastAPI):** `POST /v1/transcriptions` (202), `GET /v1/transcriptions/{id}` (status/result, `?format=srt|vtt`), `DELETE /v1/transcriptions/{id}`, optional `callback_url` webhook, `GET /health`. Codes: 400, 413, 415, 429.
- For files too long for memory: split at silence, queue chunks, add each chunk's start offset to its timestamps.
