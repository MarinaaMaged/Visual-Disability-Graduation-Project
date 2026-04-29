import time
import wave
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any, Dict, Union

import numpy as np

try:
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    import librosa
    TORCH_AVAILABLE = True
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    TRANSFORMERS_AVAILABLE = False

try:
    from faster_whisper import WhisperModel as FasterWhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
MODEL_ID = "MohamedRashad/Arabic-Whisper-CodeSwitching-Edition"
# FASTER_WHISPER_MODEL_PATH: Optional[str] = "/teamspace/studios/this_studio/nlu/arabic-whisper-ct2"  # Set path if you have converted it
FASTER_WHISPER_MODEL_PATH: Optional[str] = "None"

SAMPLE_RATE = 16_000

@dataclass
class STTResult:
    text: str
    language_detected: Optional[str] = None
    audio_duration_sec: float = 0.0
    timings: Dict[str, float] = field(default_factory=dict)
    backend: str = "unknown"
    success: bool = True
    error: Optional[str] = None

    def rtf(self) -> Optional[float]:
        """Real-Time Factor: $RTF = \frac{transcription\_sec}{audio\_duration\_sec}$"""
        t = self.timings.get("transcription_sec")
        if t and self.audio_duration_sec:
            return round(t / self.audio_duration_sec, 3)
        return None

# ─────────────────────────────────────────────────────────────────────────────
# STT Engine
# ─────────────────────────────────────────────────────────────────────────────

class VioraSTT:
    def __init__(self, device: Optional[str] = None, verbose: bool = True):
        self.verbose = verbose
        # Explicitly define types to stop Lightning AI Editor errors
        self._model: Any = None 
        self._processor: Any = None
        self._backend: str = "none"
        self._load_time: float = 0.0

        if device:
            self.device = device
        elif TORCH_AVAILABLE and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        self._log(f"Device selected: {self.device}")

    def _log(self, msg: str):
        if self.verbose:
            print(f"[VioraSTT] {msg}")

    def load(self) -> "VioraSTT":
        """Load logic as requested: Path check -> Faster Whisper -> Transformers"""
        t0 = time.perf_counter()

        # if FASTER_WHISPER_AVAILABLE and FASTER_WHISPER_MODEL_PATH:
        #     self._load_faster_whisper()
        if FASTER_WHISPER_AVAILABLE:
            self._log(
                "faster-whisper available but no converted model path set.\n"
                "  → Falling back to transformers."
            )
            self._load_transformers()
        elif TRANSFORMERS_AVAILABLE:
            self._load_transformers()
        else:
            raise RuntimeError("No STT backend found. Install faster-whisper or transformers.")

        self._load_time = time.perf_counter() - t0
        self._log(f"Model loaded in {self._load_time:.2f}s (backend: {self._backend})")
        return self

    # def _load_faster_whisper(self):
    #     compute = "float16" if self.device == "cuda" else "int8"
    #     self._log(f"Loading faster-whisper from '{FASTER_WHISPER_MODEL_PATH}'...")
    #     self._model = FasterWhisperModel(
    #         FASTER_WHISPER_MODEL_PATH,
    #         device=self.device,
    #         compute_type=compute,
    #     )
    #     self._backend = "faster-whisper"

    def _load_transformers(self):
        self._log(f"Loading transformers model '{MODEL_ID}'...")
        self._processor = WhisperProcessor.from_pretrained(MODEL_ID)
        dtype = torch.float16 if (TORCH_AVAILABLE and self.device == "cuda") else torch.float32
        self._model = WhisperForConditionalGeneration.from_pretrained(
            MODEL_ID,
            dtype=dtype,
        )
        if TORCH_AVAILABLE:
            self._model.to(self.device)
        self._model.eval()
        self._backend = "transformers"

    def transcribe_file(self, path: str) -> STTResult:
        try:
            audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            audio = audio.astype(np.float32)
            audio_dur = len(audio) / SAMPLE_RATE
            
            t0 = time.perf_counter()
            
            if self._backend == "faster-whisper":
                segments, info = self._model.transcribe(audio, beam_size=5, vad_filter=True)
                text = " ".join(seg.text.strip() for seg in segments)
                lang = info.language
            else:
                inputs = self._processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
                input_features = inputs.input_features.to(self.device)
                
                if self.device == "cuda":
                    input_features = input_features.to(torch.float16)
                
                with torch.no_grad():
                    predicted_ids = self._model.generate(input_features=input_features, num_beams=5)
                
                decoded = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)
                text = " ".join(decoded).strip()
                lang = "ar/en"

            return STTResult(
                text=text,
                language_detected=lang,
                audio_duration_sec=audio_dur,
                timings={"transcription_sec": time.perf_counter() - t0},
                backend=self._backend
            )
        except Exception as e:
            return STTResult(text="", success=False, error=str(e))