"""
PDF Processor
Routing logic:
  TEXT  → PyMuPDF native extraction (always, any language)
  IMAGE / MIXED (English) → Tesseract OCR  (free, local, fast)
  IMAGE / MIXED (Arabic)  → Vision API     (Gemma via OpenRouter)

Set LANGUAGE = "arabic" to force API for all OCR pages,
or  LANGUAGE = "english" to use Tesseract only (zero API calls),
or  LANGUAGE = "auto"    to detect per-page from native text.
"""

import os, sys, io, base64, time, unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import fitz
from PIL import Image, ImageFilter, ImageEnhance
import requests

_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS  # type: ignore[attr-defined]

OPENROUTER_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
VISION_MODEL       = "google/gemma-3-27b-it:free"
LANGUAGE           = "auto"   # "english" | "arabic" | "auto"

RICH_TEXT_THRESHOLD = 80
SPARSE_TEXT_MIN     = 15
MIN_IMAGE_PX        = 100
BACKGROUND_COVERAGE = 0.80
MAX_RETRIES         = 4
BASE_BACKOFF        = 65
MIN_CALL_GAP        = 65
OCR_DPI             = 200
MAX_IMG_SIDE        = 1280
JPEG_QUALITY        = 82

try:
    import pytesseract
    pytesseract.get_tesseract_version()
    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False
    print("[warn] pytesseract not found — all OCR will use the vision API.")
    print("       Install: pip install pytesseract  +  tesseract from https://github.com/UB-Mannheim/tesseract/wiki")


def detect_language(text: str) -> str:
    """
    Returns "arabic", "english", or "unknown".
    "unknown" means no native text was available to detect from —
    caller should use the vision API (handles both) rather than Tesseract.
    """
    if LANGUAGE != "auto":
        return LANGUAGE
    if not text.strip():
        return "unknown"
    arabic_chars = sum(
        1 for c in text
        if unicodedata.category(c) == "Lo" and "\u0600" <= c <= "\u06FF"
    )
    ratio = arabic_chars / max(len(text.strip()), 1)
    return "arabic" if ratio > 0.15 else "english"


# Global rate limiter
_last_call_time: float = 0.0

def _wait_for_slot() -> None:
    global _last_call_time
    elapsed = time.time() - _last_call_time
    gap = MIN_CALL_GAP - elapsed
    if gap > 0:
        print(f"    [rate-limiter] cooling down {gap:.1f}s …")
        time.sleep(gap)
    _last_call_time = time.time()


# Image preparation
def prepare_image_for_api(img: Image.Image) -> str:
    """Sanitize → RGB → resize → JPEG base64 for API."""
    if img.mode == "P":
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "LA":
            img = img.convert("RGBA")
        bg.paste(img, mask=img.split()[3])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")

    if img.width < MIN_IMAGE_PX or img.height < MIN_IMAGE_PX:
        raise ValueError(f"Image too small: {img.width}x{img.height}")

    w, h = img.size
    ratio = MAX_IMG_SIDE / max(w, h)
    if ratio < 1.0:
        img = img.resize((int(w * ratio), int(h * ratio)), _LANCZOS)

    img = img.filter(ImageFilter.SHARPEN)
    img = ImageEnhance.Contrast(img).enhance(1.3)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    if len(buf.getvalue()) < 100:
        raise ValueError("Encoded image suspiciously small")

    kb = buf.tell() / 1024
    print(f"      encoded {kb:.0f} KB JPEG ({img.width}x{img.height}px)")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def prepare_image_for_tesseract(img: Image.Image) -> Image.Image:
    """Upscale + sharpen for better Tesseract accuracy."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) < 1200:
        scale = 1200 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), _LANCZOS)
    img = img.filter(ImageFilter.SHARPEN)
    img = ImageEnhance.Contrast(img).enhance(1.4)
    return img


def tesseract_ocr(img: Image.Image, lang: str = "eng") -> str:
    import pytesseract
    img = prepare_image_for_tesseract(img)
    return pytesseract.image_to_string(img, lang=lang,
                                       config="--psm 3 --oem 3").strip()


def call_vision_api(label: str, image: Image.Image, prompt: str) -> str:
    try:
        img_b64 = prepare_image_for_api(image)
    except ValueError as e:
        print(f"    {label}: skipped — {e}")
        return f"[{label} — skipped: {e}]"

    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}",
               "Content-Type": "application/json"}
    payload = {
        "model": VISION_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
        ]}],
    }

    for attempt in range(MAX_RETRIES):
        _wait_for_slot()
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers, json=payload, timeout=60)

            if resp.status_code == 404:
                print(f"    {label}: 404 — update VISION_MODEL in script")
                return f"[{label} — model not found]"

            if resp.status_code in (429, 500, 502, 503, 504):
                ra = resp.headers.get("Retry-After")
                wait = int(ra) if ra and ra.isdigit() \
                       else BASE_BACKOFF * (2 ** attempt)
                print(f"    {label}: HTTP {resp.status_code} — "
                      f"waiting {wait}s (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            print(f"    {label}: OK")
            return text

        except requests.exceptions.Timeout:
            wait = BASE_BACKOFF * (2 ** attempt)
            print(f"    {label}: timeout — waiting {wait}s")
            time.sleep(wait)
        except Exception as e:
            print(f"    {label}: error — {e}")
            break

    return f"[{label} — failed after {MAX_RETRIES} attempts]"


def _is_meaningful_image(xref: int, page: fitz.Page, page_area: float) -> bool:
    rects = list(page.get_image_rects(xref))

    combined = sum(
        (r if isinstance(r, fitz.Rect) else fitz.Rect(r)).get_area()
        for r in rects
    )
    if page_area > 0 and combined / page_area >= BACKGROUND_COVERAGE:
        return False

    for rect in rects:
        r = rect if isinstance(rect, fitz.Rect) else fitz.Rect(rect)
        if page_area > 0 and r.get_area() / page_area >= BACKGROUND_COVERAGE:
            continue
        try:
            doc: fitz.Document = page.parent  # type: ignore[assignment]
            raw = doc.extract_image(xref)
            img = Image.open(io.BytesIO(raw["image"]))
            if img.width < MIN_IMAGE_PX or img.height < MIN_IMAGE_PX:
                continue
            rgb_img = img.convert("RGB")
            extrema: list[tuple[int, int]] = rgb_img.getextrema()  # type: ignore[assignment]
            if all(mx - mn < 10 for mn, mx in extrema):
                continue
        except Exception:
            continue
        return True

    return False


def classify_page(page: fitz.Page) -> tuple[str, str]:
    native: str = str(page.get_text("text")).strip()
    n_chars = len(native)

    if n_chars >= RICH_TEXT_THRESHOLD:
        return "TEXT", native

    page_area = float(page.rect.width * page.rect.height)
    has_meaningful_image = any(
        _is_meaningful_image(img_info[0], page, page_area)
        for img_info in page.get_images(full=True)
    )

    if n_chars == 0 and not has_meaningful_image:
        return "EMPTY", ""
    if n_chars >= SPARSE_TEXT_MIN and has_meaningful_image:
        return "MIXED", native
    if n_chars < SPARSE_TEXT_MIN and not has_meaningful_image:
        return "TEXT", native
    if n_chars < SPARSE_TEXT_MIN:
        return "IMAGE", native

    return "TEXT", native


def process_text_page(page_num: int, native_text: str) -> str:
    return f"[Page {page_num+1}]\n{native_text}"


def process_ocr_page(page_num: int, page: fitz.Page) -> str:
    pix = page.get_pixmap(dpi=OCR_DPI, colorspace=fitz.csRGB)
    pil = Image.open(io.BytesIO(pix.tobytes("png")))
    lang = detect_language(str(page.get_text("text")).strip())

    if lang == "english" and TESSERACT_AVAILABLE:
        print(f"    Page {page_num+1} OCR: English → Tesseract (local)")
        text = tesseract_ocr(pil, lang="eng")
        return f"[Page {page_num+1} — OCR/Tesseract]\n{text}"
    else:
        tag = "Arabic" if lang == "arabic" else "language unknown (scanned image)"
        print(f"    Page {page_num+1} OCR: {tag} → Vision API")
        prompt = (
            "Transcribe ALL visible text from this document page exactly. "
            "Preserve Arabic text accurately. "
            "For any diagram describe it briefly. Output content only."
        )
        result = call_vision_api(label=f"Page {page_num+1} OCR",
                                 image=pil, prompt=prompt)
        return f"[Page {page_num+1} — OCR/API]\n{result}"


def process_mixed_page(page_num: int, page: fitz.Page, native_text: str,
                       doc: fitz.Document) -> str:
    lang      = detect_language(native_text)
    page_area = float(page.rect.width * page.rect.height)
    alt_texts: list[str] = []
    img_index = 0

    for img_info in page.get_images(full=True):
        xref = img_info[0]

        is_background = False
        for rect in page.get_image_rects(xref):
            r = rect if isinstance(rect, fitz.Rect) else fitz.Rect(rect)
            if (r.width * r.height) / page_area >= BACKGROUND_COVERAGE:
                is_background = True
                break
        if is_background:
            continue

        try:
            raw = doc.extract_image(xref)
            pil_img = Image.open(io.BytesIO(raw["image"]))
            if pil_img.width < MIN_IMAGE_PX or pil_img.height < MIN_IMAGE_PX:
                continue
        except Exception:
            continue

        label = f"Page {page_num+1} Img {img_index+1}"

        if lang == "english" and TESSERACT_AVAILABLE:
            print(f"    {label}: English → Tesseract alt-text")
            text = tesseract_ocr(pil_img, lang="eng")
            alt_texts.append(f"[Image {img_index+1}]: {text or '[no readable text in image]'}")
        else:
            tag = "Arabic" if lang == "arabic" else "language unknown"
            print(f"    {label}: {tag} → Vision API alt-text")
            prompt = (
                "Describe this image in 1-2 sentences as alt text. "
                "State what it shows: diagram type, subject, key labels. "
                "If it contains Arabic text, transcribe it."
            )
            alt = call_vision_api(label=label, image=pil_img, prompt=prompt)
            alt_texts.append(f"[Image {img_index+1}]: {alt}")

        img_index += 1

    parts = [f"[Page {page_num+1} — MIXED ({lang})]", native_text]
    if alt_texts:
        parts.append("\n".join(alt_texts))
    return "\n\n".join(parts)


# Main pipeline
def process_pdf(pdf_path: str, max_pages: Optional[int] = None) -> str:
    print(f"\nProcessing: {pdf_path}")
    print(f"OCR mode: {'Tesseract (local) for English, API for Arabic' if TESSERACT_AVAILABLE else 'API only (install pytesseract for faster English OCR)'}")

    doc     = fitz.open(pdf_path)
    n_pages = len(doc) if max_pages is None else min(len(doc), max_pages)
    results = [""] * n_pages

    # Phase 1 — classify
    classifications: dict[int, tuple[str, str]] = {}
    counts: dict[str, int] = {"TEXT": 0, "IMAGE": 0, "MIXED": 0, "EMPTY": 0}
    for i in range(n_pages):
        cls, native = classify_page(doc.load_page(i))
        classifications[i] = (cls, native)
        counts[cls] += 1
        lang_hint = f" [{detect_language(native)}]" if cls != "TEXT" else ""
        print(f"  Page {i+1}: {cls}{lang_hint}  ({len(native)} chars)")

    print(f"\n  Summary → TEXT:{counts['TEXT']}  IMAGE:{counts['IMAGE']}  "
          f"MIXED:{counts['MIXED']}  EMPTY:{counts['EMPTY']}")

    # Phase 2a — TEXT (parallel, zero API)
    text_pages = [i for i, (c, _) in classifications.items() if c == "TEXT"]
    if text_pages:
        print(f"\n[TEXT] {len(text_pages)} page(s) — native extraction …")
        with ThreadPoolExecutor(max_workers=min(8, len(text_pages))) as ex:
            futures = {
                ex.submit(process_text_page, i, classifications[i][1]): i
                for i in text_pages
            }
            for f in as_completed(futures):
                results[futures[f]] = f.result()

    # Phase 2b — IMAGE
    image_pages = [i for i, (c, _) in classifications.items() if c == "IMAGE"]
    if image_pages:
        print(f"\n[IMAGE] {len(image_pages)} page(s) …")
        for i in image_pages:
            results[i] = process_ocr_page(i, doc.load_page(i))

    # Phase 2c — MIXED
    mixed_pages = [i for i, (c, _) in classifications.items() if c == "MIXED"]
    if mixed_pages:
        print(f"\n[MIXED] {len(mixed_pages)} page(s) …")
        for i in mixed_pages:
            _, native = classifications[i]
            results[i] = process_mixed_page(i, doc.load_page(i), native, doc)

    # Phase 2d — EMPTY
    for i in range(n_pages):
        if not results[i]:
            results[i] = f"[Page {i+1} — EMPTY]"

    doc.close()

    sep = "\n" + "=" * 60 + "\n"
    return sep.join(results)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)

    path = sys.argv[1]
    max_pages: Optional[int] = int(sys.argv[2]) if len(sys.argv) >= 3 else None

    if not os.path.exists(path):
        print(f"Error: file not found -> {path}")
        sys.exit(1)

    print(process_pdf(path, max_pages=max_pages))

"""
Routing logic:
  TEXT                    → PyMuPDF native extraction (instant, no API)
  IMAGE / MIXED (English) → Tesseract OCR (free, local, fast)
  IMAGE / MIXED (Arabic)  → Gemini Vision API (Google AI Studio)
"""
# import os, sys, io, json, base64, hashlib, time, unicodedata
# from concurrent.futures import ThreadPoolExecutor, as_completed
# try:
#     from dotenv import load_dotenv
#     load_dotenv()                        
# except ImportError:
#     pass                                

# import fitz
# from PIL import Image, ImageFilter, ImageEnhance
# import requests

# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")   
# GEMINI_MODEL   = os.getenv("GEMINI_MODEL", "")
# LANGUAGE       = "auto"  

# # Tunables 
# RICH_TEXT_THRESHOLD = 80
# SPARSE_TEXT_MIN     = 15
# MIN_IMAGE_PX        = 100
# BACKGROUND_COVERAGE = 0.80
# MAX_RETRIES         = 4
# GEMINI_BACKOFF      = 13    
# OCR_DPI             = 200
# MAX_IMG_SIDE        = 1280
# JPEG_QUALITY        = 82

# try:
#     import pytesseract
#     pytesseract.get_tesseract_version()
#     TESSERACT_AVAILABLE = True
# except Exception:
#     TESSERACT_AVAILABLE = False
#     print("[warn] pytesseract not found — English image pages will also use Gemini.")
#     print("       Install: pip install pytesseract")
#     print("       Tesseract: https://github.com/UB-Mannheim/tesseract/wiki\n")

# def detect_language(text: str) -> str:
#     """
#     Returns "arabic", "english", or "unknown".
#     "unknown" means no native text was available to detect from —
#     caller should use Gemini (handles both) rather than Tesseract.
#     """
#     if LANGUAGE != "auto":
#         return LANGUAGE
#     if not text.strip():
#         return "unknown"   
#     arabic_chars = sum(
#         1 for c in text
#         if unicodedata.category(c) == "Lo" and "\u0600" <= c <= "\u06FF"
#     )
#     ratio = arabic_chars / max(len(text.strip()), 1)
#     return "arabic" if ratio > 0.15 else "english"

# _last_call_time: float = 0.0

# def _wait_for_slot(gap: float = GEMINI_BACKOFF):
#     global _last_call_time
#     elapsed = time.time() - _last_call_time
#     wait = gap - elapsed
#     if wait > 0:
#         print(f"    [rate-limiter] cooling down {wait:.1f}s …")
#         time.sleep(wait)
#     _last_call_time = time.time()

# def prepare_image_for_api(img: Image.Image) -> str:
#     """Sanitize → RGB → resize → JPEG base64."""
#     if img.mode == "P":
#         img = img.convert("RGBA")
#     if img.mode in ("RGBA", "LA"):
#         bg = Image.new("RGB", img.size, (255, 255, 255))
#         if img.mode == "LA":
#             img = img.convert("RGBA")
#         bg.paste(img, mask=img.split()[3])
#         img = bg
#     elif img.mode != "RGB":
#         img = img.convert("RGB")

#     if img.width < MIN_IMAGE_PX or img.height < MIN_IMAGE_PX:
#         raise ValueError(f"Image too small: {img.width}x{img.height}")

#     w, h = img.size
#     ratio = MAX_IMG_SIDE / max(w, h)
#     if ratio < 1.0:
#         img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

#     img = img.filter(ImageFilter.SHARPEN)
#     img = ImageEnhance.Contrast(img).enhance(1.3)

#     buf = io.BytesIO()
#     img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
#     if len(buf.getvalue()) < 100:
#         raise ValueError("Encoded image suspiciously small — likely corrupt")

#     kb = buf.tell() / 1024
#     print(f"      encoded {kb:.0f} KB JPEG ({img.width}x{img.height}px)")
#     return base64.b64encode(buf.getvalue()).decode("utf-8")


# def prepare_image_for_tesseract(img: Image.Image) -> Image.Image:
#     if img.mode != "RGB":
#         img = img.convert("RGB")
#     w, h = img.size
#     if max(w, h) < 1200:
#         scale = 1200 / max(w, h)
#         img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
#     img = img.filter(ImageFilter.SHARPEN)
#     img = ImageEnhance.Contrast(img).enhance(1.4)
#     return img

# def tesseract_ocr(img: Image.Image, lang: str = "eng") -> str:
#     import pytesseract
#     img = prepare_image_for_tesseract(img)
#     return pytesseract.image_to_string(img, lang=lang,
#                                        config="--psm 3 --oem 3").strip()


# def call_gemini(label: str, image: Image.Image, prompt: str) -> str:
#     if not GEMINI_API_KEY:
#         msg = (f"[{label} — GEMINI_API_KEY not set. "
#                f"Get a free key at https://aistudio.google.com/app/apikey "
#                f"then run: set GEMINI_API_KEY=your_key]")
#         print(f"    {label}: ERROR — {msg}")
#         return msg

#     try:
#         img_b64 = prepare_image_for_api(image)
#     except ValueError as e:
#         print(f"    {label}: skipped — {e}")
#         return f"[{label} — skipped: {e}]"

#     url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
#            f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}")
#     payload = {"contents": [{"parts": [
#         {"text": prompt},
#         {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
#     ]}]}

#     for attempt in range(MAX_RETRIES):
#         _wait_for_slot(GEMINI_BACKOFF)
#         try:
#             resp = requests.post(url, json=payload, timeout=60)

#             if resp.status_code == 429:
#                 wait = GEMINI_BACKOFF * (2 ** attempt)
#                 print(f"    {label}: 429 — waiting {wait}s "
#                       f"(attempt {attempt+1}/{MAX_RETRIES})")
#                 time.sleep(wait)
#                 continue

#             if resp.status_code == 400:
#                 print(f"    {label}: 400 Bad Request — {resp.text[:200]}")
#                 return f"[{label} — bad request]"

#             resp.raise_for_status()
#             parts = resp.json()["candidates"][0]["content"]["parts"]
#             text = "".join(p.get("text", "") for p in parts).strip()
#             print(f"    {label}: OK")
#             return text

#         except requests.exceptions.Timeout:
#             wait = GEMINI_BACKOFF * (2 ** attempt)
#             print(f"    {label}: timeout — waiting {wait}s")
#             time.sleep(wait)
#         except Exception as e:
#             print(f"    {label}: error — {e}")
#             break

#     return f"[{label} — failed after {MAX_RETRIES} attempts]"


# def _is_meaningful_image(xref: int, page: fitz.Page, page_area: float) -> bool:
#     rects = list(page.get_image_rects(xref))

#     combined = sum(
#         (r if isinstance(r, fitz.Rect) else fitz.Rect(r)).get_area()
#         for r in rects
#     )
#     if page_area > 0 and combined / page_area >= BACKGROUND_COVERAGE:
#         return False

#     for rect in rects:
#         r = rect if isinstance(rect, fitz.Rect) else fitz.Rect(rect)
#         if page_area > 0 and r.get_area() / page_area >= BACKGROUND_COVERAGE:
#             continue
#         try:
#             raw = page.parent.extract_image(xref)
#             img = Image.open(io.BytesIO(raw["image"]))
#             if img.width < MIN_IMAGE_PX or img.height < MIN_IMAGE_PX:
#                 continue
#             # Solid-colour fill: background
#             extrema = img.convert("RGB").getextrema()
#             if all(mx - mn < 10 for mn, mx in extrema):
#                 continue
#         except Exception:
#             continue
#         return True

#     return False


# def classify_page(page: fitz.Page) -> tuple[str, str]:
#     native  = page.get_text("text").strip()
#     n_chars = len(native)

#     if n_chars >= RICH_TEXT_THRESHOLD:
#         return "TEXT", native

#     page_area = page.rect.width * page.rect.height
#     has_meaningful_image = any(
#         _is_meaningful_image(img_info[0], page, page_area)
#         for img_info in page.get_images(full=True)
#     )

#     if n_chars == 0 and not has_meaningful_image:
#         return "EMPTY", ""
#     if n_chars >= SPARSE_TEXT_MIN and has_meaningful_image:
#         return "MIXED", native
#     if n_chars < SPARSE_TEXT_MIN and not has_meaningful_image:
#         return "TEXT", native   # sparse text, only decorative images
#     if n_chars < SPARSE_TEXT_MIN:
#         return "IMAGE", native

#     return "TEXT", native


# def process_text_page(page_num: int, native_text: str) -> str:
#     return f"[Page {page_num+1}]\n{native_text}"


# def process_ocr_page(page_num: int, page: fitz.Page) -> str:
#     pix = page.get_pixmap(dpi=OCR_DPI)
#     pil = Image.open(io.BytesIO(pix.tobytes("png")))
#     lang = detect_language(page.get_text("text").strip())

#     if lang == "english" and TESSERACT_AVAILABLE:
#         print(f"    Page {page_num+1} OCR: English → Tesseract (local)")
#         text = tesseract_ocr(pil, lang="eng")
#         return f"[Page {page_num+1} — OCR/Tesseract]\n{text}"
#     else:
#         if lang == "arabic":
#             tag = "Arabic"
#         elif lang == "unknown":
#             tag = "language unknown (scanned image)"
#         else:
#             tag = "English (Tesseract not installed)"
#         print(f"    Page {page_num+1} OCR: {tag} → Gemini")
#         prompt = (
#             "Transcribe ALL visible text from this document page exactly as it appears. "
#             "The document may be in Arabic, English, or both — preserve the original language. "
#             "Preserve Arabic text accurately including any diacritics. "
#             "For any diagram or figure describe it briefly in one sentence. "
#             "Output only the transcribed content, no commentary."
#         )
#         result = call_gemini(label=f"Page {page_num+1} OCR", image=pil, prompt=prompt)
#         return f"[Page {page_num+1} — OCR/Gemini]\n{result}"


# def process_mixed_page(page_num: int, page: fitz.Page, native_text: str,
#                        doc: fitz.Document) -> str:
#     lang = detect_language(native_text)
#     page_area = page.rect.width * page.rect.height
#     alt_texts = []
#     img_index = 0

#     for img_info in page.get_images(full=True):
#         xref = img_info[0]

#         is_background = False
#         for rect in page.get_image_rects(xref):
#             r = rect if isinstance(rect, fitz.Rect) else fitz.Rect(rect)
#             if (r.width * r.height) / page_area >= BACKGROUND_COVERAGE:
#                 is_background = True
#                 break
#         if is_background:
#             continue

#         try:
#             raw = doc.extract_image(xref)
#             pil_img = Image.open(io.BytesIO(raw["image"]))
#             if pil_img.width < MIN_IMAGE_PX or pil_img.height < MIN_IMAGE_PX:
#                 continue
#         except Exception:
#             continue

#         label = f"Page {page_num+1} Img {img_index+1}"

#         if lang == "english" and TESSERACT_AVAILABLE:
#             print(f"    {label}: English → Tesseract")
#             text = tesseract_ocr(pil_img, lang="eng")
#             alt_texts.append(f"[Image {img_index+1}]: {text or '[no readable text]'}")
#         else:
#             if lang == "arabic":
#                 tag = "Arabic"
#             elif lang == "unknown":
#                 tag = "language unknown"
#             else:
#                 tag = "English (Tesseract not installed)"
#             print(f"    {label}: {tag} → Gemini alt-text")
#             prompt = (
#                 "Describe this image in 1-2 sentences as alt text for a document. "
#                 "State what it shows: diagram type, subject, key labels. "
#                 "If it contains Arabic text, transcribe it accurately."
#             )
#             alt = call_gemini(label=label, image=pil_img, prompt=prompt)
#             alt_texts.append(f"[Image {img_index+1}]: {alt}")

#         img_index += 1

#     parts = [f"[Page {page_num+1} — MIXED ({lang})]", native_text]
#     if alt_texts:
#         parts.append("\n".join(alt_texts))
#     return "\n\n".join(parts)


# def process_pdf(pdf_path: str, max_pages: int = None) -> str:
#     print(f"\nProcessing: {pdf_path}")
#     tess_status = "Tesseract for English + Gemini for Arabic"
#     if not TESSERACT_AVAILABLE:
#         tess_status = "Gemini for all OCR (install pytesseract for faster English)"
#     print(f"OCR mode : {tess_status}")
#     print(f"API      : Gemini ({GEMINI_MODEL})\n")

#     doc     = fitz.open(pdf_path)
#     n_pages = len(doc) if max_pages is None else min(len(doc), max_pages)
#     results = [""] * n_pages

#     # Phase 1 — classify
#     classifications = {}
#     counts = {"TEXT": 0, "IMAGE": 0, "MIXED": 0, "EMPTY": 0}
#     for i in range(n_pages):
#         cls, native = classify_page(doc.load_page(i))
#         classifications[i] = (cls, native)
#         counts[cls] += 1
#         lang_hint = f" [{detect_language(native)}]" if cls != "TEXT" else ""
#         print(f"  Page {i+1}: {cls}{lang_hint}  ({len(native)} chars)")

#     print(f"\n  Summary → TEXT:{counts['TEXT']}  IMAGE:{counts['IMAGE']}  "
#           f"MIXED:{counts['MIXED']}  EMPTY:{counts['EMPTY']}")

#     # Phase 2a — TEXT (parallel, zero API)
#     text_pages = [i for i, (c, _) in classifications.items() if c == "TEXT"]
#     if text_pages:
#         print(f"\n[TEXT] {len(text_pages)} page(s) — native extraction …")
#         with ThreadPoolExecutor(max_workers=min(8, len(text_pages))) as ex:
#             futures = {
#                 ex.submit(process_text_page, i, classifications[i][1]): i
#                 for i in text_pages
#             }
#             for f in as_completed(futures):
#                 results[futures[f]] = f.result()

#     # Phase 2b — IMAGE
#     image_pages = [i for i, (c, _) in classifications.items() if c == "IMAGE"]
#     if image_pages:
#         print(f"\n[IMAGE] {len(image_pages)} page(s) …")
#         for i in image_pages:
#             results[i] = process_ocr_page(i, doc.load_page(i))

#     # Phase 2c — MIXED
#     mixed_pages = [i for i, (c, _) in classifications.items() if c == "MIXED"]
#     if mixed_pages:
#         print(f"\n[MIXED] {len(mixed_pages)} page(s) …")
#         for i in mixed_pages:
#             _, native = classifications[i]
#             results[i] = process_mixed_page(i, doc.load_page(i), native, doc)

#     # Phase 2d — EMPTY
#     for i in range(n_pages):
#         if not results[i]:
#             results[i] = f"[Page {i+1} — EMPTY]"

#     doc.close()

#     sep = "\n" + "=" * 60 + "\n"
#     return sep.join(results)


# if __name__ == "__main__":
#     if len(sys.argv) < 2:
#         sys.exit(1)

#     path      = sys.argv[1]
#     max_pages = int(sys.argv[2]) if len(sys.argv) >= 3 else None

#     if not os.path.exists(path):
#         print(f"Error: file not found -> {path}")
#         sys.exit(1)

#     print(process_pdf(path, max_pages=max_pages))