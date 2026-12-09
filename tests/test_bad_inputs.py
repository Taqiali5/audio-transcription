import os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from transcriber import validate, load_audio


def test_unsupported_extension(tmp_path):
    p = tmp_path / "notes.txt"; p.write_text("hello")
    with pytest.raises(ValueError, match="Unsupported format"):
        validate(str(p))


def test_empty_file(tmp_path):
    p = tmp_path / "empty.wav"; p.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        validate(str(p))


def test_corrupt_mp3(tmp_path):
    p = tmp_path / "fake.mp3"; p.write_bytes(os.urandom(5000))
    validate(str(p))  # passes validation, fails at decode
    with pytest.raises(ValueError, match="Could not decode"):
        load_audio(str(p))
