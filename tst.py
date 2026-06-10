import time
import os
import hashlib
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed

from google import genai
from google.genai import types
from google.oauth2 import service_account

# -------------------------
# CONFIG
# -------------------------
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "project-fc056ce9-ed14-4213-973-eb568b97de8e.json"
SERVICE_ACCOUNT_FILE = "project-fc056ce9-ed14-4213-973-eb568b97de8e.json"

credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE
)

client = genai.Client(
    vertexai=True,
    project="489852129770",
    location="us-central1"
)

VOICE_NAME = "Achernar"
LANG = "ar-EG"

CACHE_DIR = "tts_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# -------------------------
# WAV HEADER
# -------------------------
def write_wav_header(raw_data: bytes, sample_rate: int = 24000):
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw_data),
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        len(raw_data),
    )

    return header + raw_data

# -------------------------
# TEXT SPLITTING
# -------------------------
def split_text(text, max_chars=300):
    sentences = text.split(". ")
    chunks = []
    current = ""

    for s in sentences:
        if len(current) + len(s) < max_chars:
            current += s + ". "
        else:
            chunks.append(current.strip())
            current = s + ". "

    if current:
        chunks.append(current.strip())

    return chunks

# -------------------------
# CACHE KEY
# -------------------------
def cache_key(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()

# -------------------------
# SINGLE TTS CALL
# -------------------------
def tts_chunk(text: str):
    key = cache_key(text)
    cache_path = os.path.join(CACHE_DIR, f"{key}.bin")

    # cache hit
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return f.read()

    response = client.models.generate_content(
        model="gemini-3.1-flash-tts-preview",
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                language_code=LANG,
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=VOICE_NAME
                    )
                ),
            ),
        ),
        contents=text,
    )

    if not response.candidates or not response.candidates[0].content.parts:
        return b""

    part = response.candidates[0].content.parts[0]
    audio = part.inline_data.data

    if isinstance(audio, str):
        import base64
        audio = base64.b64decode(audio)

    # save cache
    with open(cache_path, "wb") as f:
        f.write(audio)

    return audio

# -------------------------
# PARALLEL TTS ENGINE
# -------------------------
def run_tts_fast(text: str, workers: int = 6):
    start = time.perf_counter()

    chunks = split_text(text)

    results = [None] * len(chunks)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(tts_chunk, chunk): i
            for i, chunk in enumerate(chunks)
        }

        for future in as_completed(future_map):
            idx = future_map[future]
            results[idx] = future.result()

    # merge audio
    full_audio = b"".join(results)
    wav = write_wav_header(full_audio)

    output_file = "output.wav"
    with open(output_file, "wb") as f:
        f.write(wav)

    end = time.perf_counter()

    print(f"⏱️ Total latency: {end - start:.3f} sec")
    print(f"🧩 Chunks: {len(chunks)}")
    print(f"📦 Audio size: {len(wav)/1024:.2f} KB")

    return output_file

# -------------------------
# RUN
# -------------------------
if __name__ == "__main__":
    text = (
        " الخوارزميات (Algorithms)  هي إجراءات فعالة لحل المشاكل. الهدف منها هو تعليمك إزاي تحل المشاكل وتوصل حلول صحيحة وفعالة.  "

    )

    run_tts_fast(text)