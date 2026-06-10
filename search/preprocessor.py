"""
Text cleaning, keywords, and character-level chunking for embeddings.
"""

from __future__ import annotations

import logging
import re
import string
from functools import lru_cache

logger = logging.getLogger(__name__)


def _ensure_nltk() -> None:
    import nltk

    for pkg in ("punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"):
        try:
            nltk.data.find(
                f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}"
            )
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


_FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "he", "him", "his", "himself", "she", "her", "hers",
    "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these",
    "those", "am", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the",
    "and", "but", "if", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will",
    "just", "don", "should", "now", "d", "ll", "m", "o", "re", "ve", "y",
    "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven", "isn",
    "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
    "won", "wouldn",
}


@lru_cache(maxsize=1)
def _get_resources():
    _ensure_nltk()
    try:
        from nltk.corpus import stopwords

        stop = set(stopwords.words("english"))
    except Exception:
        logger.warning("NLTK stopwords unavailable – using built-in fallback list.")
        stop = _FALLBACK_STOPWORDS

    try:
        from nltk.stem import WordNetLemmatizer

        lem = WordNetLemmatizer()
    except Exception:
        logger.warning("NLTK WordNetLemmatizer unavailable – lemmatisation disabled.")
        lem = None

    return stop, lem


_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    text = text.translate(_PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    stop, _ = _get_resources()
    return [t for t in tokens if t not in stop and len(t) > 1]


def lemmatize(tokens: list[str]) -> list[str]:
    _, lem = _get_resources()
    if lem is None:
        return tokens
    result = []
    for t in tokens:
        try:
            result.append(lem.lemmatize(t))
        except Exception:
            result.append(t)
    return result


def extract_keywords(raw_text: str, top_n: int = 30) -> list[str]:
    if not raw_text.strip():
        return []

    cleaned = clean_text(raw_text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)

    freq: dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1

    sorted_kw = sorted(freq, key=freq.__getitem__, reverse=True)
    return sorted_kw[:top_n]


def preprocess_for_embedding(raw_text: str, max_chars: int = 8_000) -> str:
    text = re.sub(r"\s+", " ", raw_text).strip()
    return text[:max_chars]


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    if not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end])
        if end == length:
            break
        start += chunk_size - overlap

    return chunks
