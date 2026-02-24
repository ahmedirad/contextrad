"""
MedASR Audio Transcription Pipeline
Handles microphone capture and transcription using google/medasr.
Uses the direct AutoModelForCTC + AutoProcessor API as per the official MedASR notebook.
"""

import os
import tempfile
from typing import Optional

import numpy as np


SAMPLE_RATE = 16000   # MedASR requires 16kHz mono
CHANNELS = 1
DTYPE = "int16"


class MedASRTranscriber:
    """
    Wraps the google/medasr model for medical speech transcription.
    Uses AutoModelForCTC + AutoProcessor directly (official notebook pattern).
    Lazy-loads on first use.
    """

    DEFAULT_MODEL = os.environ.get(
        "MEDASR_MODEL_PATH",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "medasr"),
    )

    def __init__(self, model_id: str = None, device: str = "cuda"):
        if model_id is None:
            model_id = self.DEFAULT_MODEL
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        print(f"Loading MedASR model: {self.model_id} ...")
        dev = "cuda" if self.device == "cuda" and torch.cuda.is_available() else "cpu"
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForCTC.from_pretrained(self.model_id).to(dev)
        self._model.eval()
        self._dev = dev
        print("MedASR loaded.")

    def _ctc_decode(self, predicted_ids) -> str:
        """Proper CTC greedy decode: collapse repeated IDs, strip blanks, then decode."""
        import torch
        blank_id = self._processor.tokenizer.convert_tokens_to_ids("<epsilon>")
        ids = predicted_ids[0].tolist()
        # 1) Collapse consecutive duplicate token IDs
        collapsed = []
        prev = None
        for tid in ids:
            if tid != prev:
                collapsed.append(tid)
            prev = tid
        # 2) Remove blank tokens
        collapsed = [tid for tid in collapsed if tid != blank_id]
        if not collapsed:
            return ""
        decoded = self._processor.tokenizer.decode(collapsed, skip_special_tokens=True)
        return decoded

    def _infer(self, speech: np.ndarray) -> str:
        """Run CTC greedy inference and decode."""
        import torch, re
        inputs = self._processor(speech, sampling_rate=SAMPLE_RATE)
        inputs = {k: v.to(self._dev) if hasattr(v, 'to') else v for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self._model(**inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        raw = self._ctc_decode(predicted_ids)
        # Clean up punctuation markers
        text = raw.replace(" { period}", ".").replace("{period}", ".")
        text = text.replace(" { comma}", ",").replace("{comma}", ",")
        text = text.replace(" { colon}", ":").replace("{colon}", ":")
        text = text.replace(" { new paragraph}", "\n").replace("{new paragraph}", "\n")
        text = re.sub(r'\s+', ' ', text).strip()
        # Remove consecutive duplicate words (residual stutter)
        text = re.sub(r'\b(\w+)(\s+\1)+\b', r'\1', text, flags=re.IGNORECASE)
        return text

    def transcribe_file(self, audio_path: str) -> str:
        """Transcribe an audio file (WAV, FLAC, MP3, etc.) and return text."""
        import librosa
        self._load()
        speech, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        return self._infer(speech)

    def transcribe_array(self, audio_array: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        """Transcribe a numpy audio array (int16 or float32) and return text."""
        import librosa
        self._load()
        # Normalize to float32 [-1, 1]
        speech = audio_array.astype(np.float32)
        if speech.max() > 1.0:
            speech /= 32768.0
        # Resample if needed
        if sample_rate != SAMPLE_RATE:
            speech = librosa.resample(speech, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        return self._infer(speech)

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> str:
        """Transcribe raw audio bytes."""
        path = save_audio_bytes(audio_bytes, suffix)
        try:
            return self.transcribe_file(path)
        finally:
            os.unlink(path)

    def record_and_transcribe(self, duration_seconds: int = 15) -> str:
        """Record from microphone and transcribe."""
        try:
            import sounddevice as sd
        except ImportError:
            return "[sounddevice not available — upload an audio file instead]"

        print(f"Recording for {duration_seconds}s... Speak now.")
        audio = sd.rec(
            int(duration_seconds * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
        )
        sd.wait()
        print("Recording complete.")
        return self.transcribe_array(audio.flatten())


def save_audio_bytes(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """Save raw audio bytes to a temp file and return the path."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(audio_bytes)
    return path


def mock_transcription(text: str = None) -> str:
    """Return a canned clinical dictation for demo/testing."""
    if text:
        return text
    return (
        "Interval comparison with prior examination dated six months ago. "
        "The right hepatic lobe demonstrates a new hypodense lesion measuring "
        "approximately 2.3 centimeters in greatest dimension, previously not identified. "
        "The left lobe is unremarkable. No biliary dilatation. "
        "Impression: New focal hepatic lesion, recommend follow-up MRI with contrast."
    )
