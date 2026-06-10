"""
Lazy-loaded sentence-transformer wrapper.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from .settings import settings
from pathlib import Path
logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_model_instance = None

def _load_model():
    global _model_instance

    with _model_lock:
        if _model_instance is None:
            from sentence_transformers import SentenceTransformer

            model_dir = Path("/teamspace/studios/this_studio/nlu/models/embedding")

            if model_dir.exists():
                logger.info("Loading embedding model from local cache...")
                _model_instance = SentenceTransformer(str(model_dir))

            else:
                logger.info(
                    "Downloading embedding model '%s'...",
                    settings.embedding_model
                )

                _model_instance = SentenceTransformer(
                    settings.embedding_model
                )

                model_dir.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                _model_instance.save(str(model_dir))

                logger.info(
                    "Embedding model saved locally to %s",
                    model_dir
                )

            logger.info("Model loaded.")

        return _model_instance


class Embedder:
    """Encodes text → L2-normalised float32 vectors."""

    def __init__(self) -> None:
        self._model = None

    def _ensure(self) -> None:
        if self._model is None:
            self._model = _load_model()

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        self._ensure()
        if not texts:
            return np.empty((0, settings.embedding_dim), dtype=np.float32)

        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vecs.astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
