"""
Configuration for the embed service.

Environment variables use prefix ``EMBED_``, for example:
``EMBED_EMBEDDING_MODEL``, ``EMBED_CHUNK_SIZE``.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EMBED_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    embedding_model: str = Field(default="all-mpnet-base-v2")
    embedding_dim: int = Field(default=768)
    chunk_size: int = Field(default=400)
    chunk_overlap: int = Field(default=80)


settings = Settings()
