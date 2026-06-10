import os
import time
import hashlib
import base64
import struct
import re
import bisect
from concurrent.futures import ThreadPoolExecutor, as_completed

from google import genai
from google.genai import types


class GeminiTTS:
    def __init__(
        self,
        project: str,
        location: str = "us-central1",
        voice_name: str = "Achernar",
        language_code: str = "ar-EG",
        workers: int = 4,
        cache_dir: str = "tts_cache",
        verbose: bool = True,
        warmup: bool = False,
        oversplit_factor: int = 1,
        min_chunk_chars: int = 40,
    ):
        self.verbose = verbose
        self.voice_name = voice_name
        self.language_code = language_code
        self.workers = workers
        self.oversplit_factor = oversplit_factor
        self.min_chunk_chars = min_chunk_chars
        self.client = genai.Client(vertexai=True, project=project, location=location)

        os.makedirs(cache_dir, exist_ok=True)
        self.cache_dir = cache_dir

        # Warmup is now synchronous so it does not overlap with benchmark timing.
        if warmup:
            self._warmup()

    def _log(self, msg):
        if self.verbose:
            print(f"[GeminiTTS] {msg}")

    # ─────────────────────────────────────────
    # WARMUP
    # ─────────────────────────────────────────
    def _warmup(self):
        """Send a tiny request so the model/connection are hot before timing."""
        try:
            self._tts_chunk(".", use_cache=False)
            self._log("warmup done ✓")
        except Exception as e:
            self._log(f"warmup failed (non-fatal): {e}")

    # ─────────────────────────────────────────
    # WAV HEADER
    # ─────────────────────────────────────────
    def _write_wav_header(self, raw_data: bytes, sample_rate: int = 24000) -> bytes:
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

    # ─────────────────────────────────────────
    # HIERARCHICAL SPLITTER
    # sentence → clause → words
    # ─────────────────────────────────────────
    def _hierarchical_segments(self, text: str) -> list[str]:
        MAX_SEG = 200

        raw_sentences = re.split(r"(?<=[.!?؟])\s+", text.replace("\n", " "))

        segments: list[str] = []
        for sent in raw_sentences:
            sent = sent.strip()
            if not sent:
                continue

            if len(sent) <= MAX_SEG:
                segments.append(sent)
                continue

            clauses = re.split(r"(?<=[,;:،؛])\s+", sent)
            for clause in clauses:
                clause = clause.strip()
                if not clause:
                    continue

                if len(clause) <= MAX_SEG:
                    segments.append(clause)
                    continue

                words = clause.split()
                current_words: list[str] = []
                current_len = 0

                for word in words:
                    if current_words and current_len + len(word) + 1 > MAX_SEG:
                        segments.append(" ".join(current_words))
                        current_words = []
                        current_len = 0

                    current_words.append(word)
                    current_len += len(word) + 1

                if current_words:
                    segments.append(" ".join(current_words))

        segments = [s for s in segments if len(s) >= self.min_chunk_chars]
        return segments if segments else [text]

    # ─────────────────────────────────────────
    # ORDER-PRESERVING CHUNK BALANCER
    # ─────────────────────────────────────────
    def _balance_chunks(self, segments: list[str]) -> list[str]:
        """
        Create contiguous chunks in original order.

        Important:
        - oversplit_factor now actually increases the number of target chunks
        - chunks preserve text order, which is required for TTS
        """
        if not segments:
            return []

        target_chunks = max(1, min(self.workers * self.oversplit_factor, len(segments)))
        if target_chunks == 1:
            return [" ".join(segments)]

        lengths = [len(s) for s in segments]
        prefix = [0]
        for n in lengths:
            prefix.append(prefix[-1] + n)

        total_chars = prefix[-1]
        if total_chars == 0:
            return [" ".join(segments)]

        cuts: list[int] = []
        prev_cut = 0

        # Choose cut points close to equal character mass, but keep order.
        for k in range(1, target_chunks):
            target = total_chars * k / target_chunks

            # The boundary index i means chunk ends before segment i.
            # We must keep at least one segment for each remaining chunk.
            left = prev_cut + 1
            right = len(segments) - (target_chunks - k)

            if left > right:
                break

            i = bisect.bisect_left(prefix, target, lo=left, hi=right + 1)
            if i > right:
                i = right
            if i <= prev_cut:
                i = prev_cut + 1

            cuts.append(i)
            prev_cut = i

        indices = [0] + cuts + [len(segments)]
        chunks = [
            " ".join(segments[a:b]).strip()
            for a, b in zip(indices, indices[1:])
            if a < b
        ]
        return chunks

    def _split_text_smart(self, text: str) -> list[str]:
        segments = self._hierarchical_segments(text)
        return self._balance_chunks(segments)

    # ─────────────────────────────────────────
    # DEBUG
    # ─────────────────────────────────────────
    def debug_chunks(self, text: str) -> list[str]:
        chunks = self._split_text_smart(text)
        total_chars = sum(len(c) for c in chunks)
        ideal = total_chars / self.workers if self.workers else 1

        RED, YELLOW, GREEN, RESET, BOLD = (
            "\033[91m",
            "\033[93m",
            "\033[92m",
            "\033[0m",
            "\033[1m",
        )

        def colour(n: int) -> str:
            ratio = n / ideal if ideal else 1
            if ratio > 1.4 or ratio < 0.6:
                return RED
            if ratio > 1.2 or ratio < 0.8:
                return YELLOW
            return GREEN

        print(
            f"\n{BOLD}[GeminiTTS] debug_chunks — workers={self.workers}, "
            f"oversplit_factor={self.oversplit_factor}{RESET}"
        )
        print(f"  Total chars  : {total_chars}")
        print(f"  Ideal/worker : {ideal:.0f} chars")
        print(f"  Chunks       : {len(chunks)}")
        print()

        header = f"  {'#':<3} {'chars':>6} {'words':>6} {'vs ideal':>8}  preview"
        print(header)
        print("  " + "-" * (len(header) - 2))

        for i, chunk in enumerate(chunks):
            n_chars = len(chunk)
            n_words = len(chunk.split())
            ratio = n_chars / ideal if ideal else 1
            bar = "█" * max(1, min(int(ratio * 10), 20))
            preview = (chunk[:65] + "…") if len(chunk) > 65 else chunk
            c = colour(n_chars)
            print(
                f"  {i+1:<3} {c}{n_chars:>6}{RESET} {n_words:>6} "
                f"{c}{ratio:>7.2f}x{RESET} [{c}{bar:<20}{RESET}] {preview}"
            )
        print()
        return chunks

    # ─────────────────────────────────────────
    # CACHE
    # ─────────────────────────────────────────
    def _cache_path(self, text: str) -> str:
        key = hashlib.md5(
            f"{self.voice_name}|{self.language_code}|{text}".encode("utf-8")
        ).hexdigest()
        return os.path.join(self.cache_dir, f"{key}.bin")

    # ─────────────────────────────────────────
    # SINGLE API REQUEST
    # ─────────────────────────────────────────
    def _tts_chunk(self, text: str, *, use_cache: bool = True) -> bytes:
        path = self._cache_path(text)

        if use_cache and os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()

        response = self.client.models.generate_content(
            model="gemini-3.1-flash-tts-preview",
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    language_code=self.language_code,
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=self.voice_name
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
            audio = base64.b64decode(audio)

        if use_cache:
            with open(path, "wb") as f:
                f.write(audio)

        return audio

    # ─────────────────────────────────────────
    # MAIN API
    # ─────────────────────────────────────────
    def synthesize(self, text: str) -> bytes:
        start = time.perf_counter()

        chunks = self._split_text_smart(text)

        if len(chunks) == 1:
            raw_audio = self._tts_chunk(chunks[0])
        else:
            results: list[bytes | None] = [None] * len(chunks)
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                futures = {
                    executor.submit(self._tts_chunk, chunk): i
                    for i, chunk in enumerate(chunks)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    results[idx] = future.result()

            raw_audio = b"".join(r for r in results if r)

        wav = self._write_wav_header(raw_audio)
        duration = time.perf_counter() - start
        self._log(f"⏱ {duration:.3f}s | chunks={len(chunks)}")
        return wav


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK 
# ─────────────────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     import sys
#     import shutil
#     import statistics

#     PROJECT = "489852129770"
#     RUNS = 3
#     WORKERS = 4
#     OUT_DIR = "benchmark_out"
#     CACHE = "tts_cache"
#     os.makedirs(OUT_DIR, exist_ok=True)

#     TEXTS = {
#         "SHORT (6 sentences)": (
#             "مرحباً بكم في اختبار نظام تحويل النص إلى كلام. "
#             "هذا النظام يستخدم نماذج الذكاء الاصطناعي لإنتاج صوت طبيعي وسلس. "
#             "سنقوم بمقارنة أداء الإصدار  القديم والإصدار الجديد المحسّن "
#             "الذي يعتمد على التقسيم الهرمي وتوازن الأحمال الجشع والتقسيم الزائد والإحماء. "
#             "الهدف الرئيسي هو تقليل زمن الاستجابة الإجمالي وضمان توزيع متوازن للعمل بين الخيوط المتوازية. "
#             "يُعدّ هذا الاختبار مرجعاً مهماً لقياس التحسينات الفعلية في الأداء."
#         ),
#         "LONG  (12 sentences)": (
#             "مرحباً بكم في اختبار شامل لنظام تحويل النص إلى كلام. "
#             "هذا النظام يستخدم نماذج الذكاء الاصطناعي المتقدمة لإنتاج صوت طبيعي وسلس وعالي الجودة. "
#             "يعتمد النظام على معالجة متوازية لتقليل زمن الاستجابة بشكل ملحوظ. "
#             "سنقوم بمقارنة أداء الإصدار القديم  والإصدار الجديد المحسّن بدقة عالية. "
#             "الإصدار الجديد يعتمد على التقسيم الهرمي للنص على مستوى الجمل والعبارات والكلمات. "
#             "كما يستخدم خوارزمية توازن الأحمال الجشع لتوزيع العمل بالتساوي بين الخيوط. "
#             "يُضاف إلى ذلك التقسيم الزائد الذي يتيح مرونة أكبر في جدولة المهام. "
#             "الهدف الرئيسي هو تقليل زمن الاستجابة الإجمالي من بداية الطلب حتى اكتمال الصوت. "
#             "يضمن النظام الجديد توزيعاً متوازناً للعمل بين الخيوط المتوازية المتاحة. "
#             "كما يوفر آلية إحماء تلقائية تُقلّل من زمن البدء البارد عند أول استخدام. "
#             "يُعدّ هذا الاختبار مرجعاً مهماً لقياس التحسينات الفعلية في الأداء والكفاءة. "
#             "نأمل أن تُسهم هذه التحسينات في تقديم تجربة مستخدم أفضل وأسرع في جميع الحالات."
#         ),
#     }

#     VARIANTS = [

#         (
#             "OLD  (no oversplit, no warmup)",
#             dict(project=PROJECT, workers=WORKERS, warmup=False, oversplit_factor=1, verbose=False),
#         ),
#         # (
#         #     "NEW  (oversplit×2 + warmup)",
#         #     dict(project=PROJECT, workers=WORKERS, warmup=True, oversplit_factor=2, verbose=False),
#         # ),
#         # (
#         #     "NEW+ (oversplit×3 + warmup)",
#         #     dict(project=PROJECT, workers=WORKERS, warmup=True, oversplit_factor=3, verbose=False),
#         # ),
#     ]

#     SEP = "─" * 72
#     BOLD = "\033[1m"
#     GREEN = "\033[92m"
#     RESET = "\033[0m"

#     def fmt_ms(s: float) -> str:
#         return f"{s * 1000:8.1f} ms"

#     def wipe_cache():
#         """Delete all cached audio so every run hits the real API."""
#         if os.path.isdir(CACHE):
#             shutil.rmtree(CACHE)
#         os.makedirs(CACHE, exist_ok=True)

#     def run_variant(label: str, kwargs: dict, text: str) -> dict:
#         tts = GeminiTTS(**kwargs)

#         times: list[float] = []
#         for run in range(1, RUNS + 1):
#             wipe_cache()
#             t0 = time.perf_counter()
#             wav = tts.synthesize(text)
#             elapsed = time.perf_counter() - t0
#             times.append(elapsed)
#             print(f"    run {run}  → {fmt_ms(elapsed)}")

#         slug = label.split("(")[0].strip().replace(" ", "_").lower()
#         out_path = os.path.join(OUT_DIR, f"{slug}.wav")
#         with open(out_path, "wb") as f:
#             f.write(wav)
#         print(f"    saved → {out_path}")

#         mean = statistics.mean(times)
#         median = statistics.median(times)
#         stdev = statistics.stdev(times) if len(times) > 1 else 0.0
#         print(f"    mean={fmt_ms(mean)}  median={fmt_ms(median)}  stdev={fmt_ms(stdev)}")
#         return {"label": label, "mean": mean, "median": median, "stdev": stdev}

#     for text_label, text in TEXTS.items():
#         print(f"\n{BOLD}{'═'*72}")
#         print(f"  TEXT: {text_label}  ({len(text)} chars)")
#         print(f"{'═'*72}{RESET}")

#         results = []
#         for label, kwargs in VARIANTS:
#             print(f"\n{SEP}")
#             print(f"{BOLD}{label}{RESET}")

#             GeminiTTS(**{**kwargs, "warmup": False, "verbose": False}).debug_chunks(text)

#             try:
#                 results.append(run_variant(label, kwargs, text))
#             except Exception as exc:
#                 print(f"  ✗ failed: {exc}", file=sys.stderr)

#         if not results:
#             continue

#         baseline = results[0]["mean"]
#         print(f"\n{BOLD}  SUMMARY — {text_label}{RESET}")
#         print(f"  {'Variant':<30} {'mean':>10} {'median':>10} {'stdev':>10}  speedup")
#         print(f"  {'-'*30} {'-'*10} {'-'*10} {'-'*10}  {'-'*7}")

#         for r in results:
#             speedup = baseline / r["mean"] if r["mean"] else 1.0
#             c = GREEN if speedup >= 1.05 else RESET
#             print(
#                 f"  {r['label']:<30} {fmt_ms(r['mean']):>10} "
#                 f"{fmt_ms(r['median']):>10} {fmt_ms(r['stdev']):>10}  "
#                 f"{c}{speedup:.2f}×{RESET}"
#             )

#         best = min(results, key=lambda r: r["mean"])
#         print(f"\n  {GREEN}{BOLD}fastest → {best['label']}{RESET}")

#     print(f"\n{'═'*72}\n")