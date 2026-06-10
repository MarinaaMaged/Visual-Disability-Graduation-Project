from __future__ import annotations

import sys
import os
import json
import tempfile
import uvicorn
import torch
from typing import Optional, Any
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel,Field
from google import genai
from google.genai import types
import io
import struct
import time

import logging
from pathlib import Path
from typing import Annotated
import numpy as np
from search.embedder import Embedder
from search.settings import settings
from search.extractor import extract_text
from search.preprocessor import preprocess_for_embedding,chunk_text

# =========================
# CORE BRAINS
# =========================
#from llama_nlu import llama_nlu, load_resources
from fanar_nlu import fanar_nlu
from router import route_nlu_result
from viora_stt import VioraSTT
from gemini_tts import GeminiTTS
from vision import FlorenceViewer
_embedder: Embedder | None = None

# =========================
# ASSISTANT BRAINS
# =========================
from pdf_processor import process_pdf
from rag_manager import store_document, retrieve_context
from Agent import (
    document_qa,
    summarize_content,
    generate_study_aid,
    summarize_chat_history,
    translate_vision_to_egyptian
)

app = FastAPI()

# =========================
# GLOBAL STATE
# =========================
stt_engine: Optional[Any] = None
tts_engine: Optional[Any] = None


client = genai.Client(
    vertexai=True, 
    project='489852129770', 
    location='us-central1'
)

# def write_wav_header(raw_data: bytes, sample_rate: int = 24000):
#     """
#     Ensures the audio data is treated as 16-bit Mono PCM.
#     """
#     num_channels = 1
#     bits_per_sample = 16
#     byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
#     block_align = num_channels * (bits_per_sample // 8)
    
#     # RIFF header: 44 bytes
#     header = struct.pack('<4sI4s4sIHHIIHH4sI',
#         b'RIFF', 36 + len(raw_data), b'WAVE', b'fmt ', 16, 1, 
#         num_channels, sample_rate, byte_rate, block_align, 
#         bits_per_sample, b'data', len(raw_data))
    
#     return header + raw_data

# =========================
# STARTUP
# =========================
@app.on_event("startup")
def startup_event():
    global stt_engine, tts_engine,florence_bot

    print("🚀 STARTING VIORA BRAIN SERVER...")

    torch.cuda.empty_cache()

    # STT
    stt_engine = VioraSTT(verbose=True)
    stt_engine.load()
    torch.cuda.empty_cache()

    # TTS Lazy Load
    from viora_tts import VioraTTS
    # tts_engine = VioraTTS(verbose=True)
    # tts_engine.load()

    tts_engine = GeminiTTS(
    project="489852129770",
    workers=8
)
    florence_bot = FlorenceViewer()
    torch.cuda.empty_cache()


    print("✅ SYSTEM READY.")


# =========================
# HELPERS
# =========================
def clean_florence_output(vision_result: Any, task: str) -> Any:
    data = vision_result
    if isinstance(data, dict):
        for key in [
            "<OCR>",
            "<OD>",
            "<CAPTION>",
            "<DETAILED_CAPTION>",
            "<MORE_DETAILED_CAPTION>",
        ]:
            if key in data:
                data = data[key]
                break

    if task == "<OD>":
        return data

    return str(data)

def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder

# =========================
# MODELS
# =========================
class RequestData(BaseModel):
    text: str

class QueryRequest(BaseModel):
    text: str

class TTSRequest(BaseModel):
    text: str
    temperature: Optional[float] = 0.7
    exaggeration: Optional[float] = 0.7


class ChatRequest(BaseModel):
    message: str
    context: Optional[str] = ""

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatSummaryRequest(BaseModel):
    messages: list[ChatMessage]


class RAGRequest(BaseModel):
    query: str


class StudyRequest(BaseModel):
    content: str
    mode: Optional[str] = "quiz"

class AskForHelpRequest(BaseModel):
    user_id: Optional[str] = "anonymous"
    question: str
    topic: Optional[str] = None
    context_snippet: Optional[str] = None

class ChunkEmbedding(BaseModel):
    chunk_index: int
    vector: list[float] = Field(description="L2-normalized embedding for this chunk")


class FileEmbeddingResult(BaseModel):
    filename: str
    extension: str
    chunk_count: int
    chunks: list[ChunkEmbedding]
    pooled_embedding: list[float] | None = Field(
        default=None,
        description="Mean of chunk vectors, then L2-normalized (one vector per file)",
    )
    warning: str | None = Field(
        default=None,
        description="Set when no text could be extracted or no chunks produced",
    )


class EmbedFilesResponse(BaseModel):
    embedding_dim: int
    files: list[FileEmbeddingResult]


# =========================
# ROUTE 1 — STT
# =========================
@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    if stt_engine is None:
        return {"text": "", "status": "error"}

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        result = stt_engine.transcribe_file(tmp_path)
        os.remove(tmp_path)

        return {
            "text": result.text.replace("\n", " ").strip(),
            "status": "success" if result.success else "error",
        }

    except Exception as e:
        print(f"Server Error: {e}")
        return {"text": "", "status": "error"}


# =========================
# ROUTE 2 — NLU
# =========================
@app.post("/process")
async def parse_command(request: QueryRequest):
    try:
        nlu_result = fanar_nlu(request.text)
        decision, payload = route_nlu_result(nlu_result)

        #GET EMBEDDING FOR DOCUMENT-RELATED INTENTS
        embedder = _get_embedder()
        doc_name = payload.entities.document_name
        if doc_name:
            file_name_vec: list[float] = embedder.encode_one(doc_name).astype(np.float64).tolist()
            payload.entities.embedding = file_name_vec
        
        return {
            "status": "success",
            "decision": decision,
            "nlu": {
                "viora_reply": payload.viora_response,
                "intent": payload.intent,
                "confidence": payload.confidence,
                "entities": payload.entities.model_dump(), # Using full null mapping
                "needs_clarification": payload.needs_clarification
            }
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


# def process_text(data: RequestData):
#     print(f"📩 Input: {data.text}")

#     try:
#         nlu_result = llama_nlu(data.text)
#         command, _ = route_nlu_result(nlu_result)

#         print("\n" + "=" * 40)
#         print("🧠 FINAL PARSED JSON:")
#         print(json.dumps(nlu_result.model_dump(), indent=4, ensure_ascii=False))
#         print("=" * 40 + "\n")

#         return {
#             "status": "success",
#             "decision": command,
#             "nlu": nlu_result.model_dump(),
#         }

#     except Exception as e:
#         print(f"❌ Text Error: {e}")
#         return {"decision": "UNKNOWN", "error": str(e)}


# =========================
# ROUTE 3 — TTS
# =========================
# @app.post("/tts")
# async def text_to_speech(data: TTSRequest):
#     if tts_engine is None:
#         raise HTTPException(status_code=503, detail="TTS Engine not ready")

#     try:
#         audio_buffer = tts_engine.synthesize(
#             text=data.text,
#             temperature=data.temperature,
#             exaggeration=data.exaggeration,
#         )

#         return StreamingResponse(audio_buffer, media_type="audio/wav")

#     except Exception as e:
#         print(f"❌ TTS Error: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

@app.post("/gemini-tts")
async def gemini_text_to_speech(data: TTSRequest):
    try:
        audio = tts_engine.synthesize(data.text)

        return Response(
            content=audio,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "inline; filename=output.wav"
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
#=========================
#ROUTE 4 — VISION
#=========================
@app.post("/vision")
async def process_image(file: UploadFile = File(...),):
    #print(f"📷 Vision Request. Task: {task}")

    if florence_bot is None:
        return {"status": "error", "detail": "Vision not initialized"}

    try:
        image_bytes = await file.read()

        task = "<DETAILED_CAPTION>"

        # 1. Vision (English / structured)
        raw_result = florence_bot.analyze(image_bytes, task_prompt=task)

        # 2. Clean → get English text
        english_text = clean_florence_output(raw_result, task)

        # 3. Safety: ensure it's string
        if not isinstance(english_text, str):
            english_text = str(english_text)

        # 4. Translate → Egyptian Arabic
        arabic_text = translate_vision_to_egyptian(english_text)

        return {
            "status": "success",
            "result": arabic_text,
            "raw": raw_result  # keep for debugging (optional)
        }

    except Exception as e:
        print(f"❌ Vision Error: {e}")
        return {"status": "error", "detail": str(e)}


# =========================
# ROUTE 5 — PDF INGEST
# =========================
@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            pdf_path = tmp.name

        pages = process_pdf(pdf_path)
        num_chunks = store_document(pages)

        os.remove(pdf_path)

        return {
            "status": "success",
            "text_length": len(pages),
            "chunks": num_chunks,
            "text": pages,
        }

    except Exception as e:
        print(f"❌ PDF Error: {e}")
        return {"status": "error", "detail": str(e)}


# =========================
# ROUTE 6 — RAG QA
# =========================
@app.post("/ask")
def ask_rag(data: RAGRequest):
    try:
        context = retrieve_context(data.query)

        answer = document_qa(
            question=data.query,
            context=context,
        )

        return {
            "status": "success",
            "answer": answer,
        }

    except Exception as e:
        print(f"❌ RAG Error: {e}")
        return {"status": "error", "detail": str(e)}


# =========================
# ROUTE 7 — STATELESS CHAT
# =========================
@app.post("/chat")
def chat(data: ChatRequest):
    try:
        response = document_qa(
            question=data.message,
            context=data.context,
        )

        return {
            "status": "success",
            "response": response,
        }

    except Exception as e:
        print(f"❌ Chat Error: {e}")
        return {"status": "error", "detail": str(e)}

# =========================
# ROUTE 7.5 — CHAT SUMMARY
# =========================
@app.post("/summarize_chat")
def summarize_chat(data: ChatSummaryRequest):
    try:
        messages_buffer = [{"role": m.role, "content": m.content} for m in data.messages]
        
        summary = summarize_chat_history(messages_buffer)

        return {
            "status": "success",
            "summary": summary,
        }

    except Exception as e:
        print(f"❌ Chat Summary Error: {e}")
        return {"status": "error", "detail": str(e)}


# =========================
# ROUTE 8 — SUMMARIZE
# =========================
@app.post("/summarize")
def summarize(data: StudyRequest):
    try:
        summary = summarize_content(data.content)

        return {
            "status": "success",
            "summary": summary,
        }

    except Exception as e:
        print(f"❌ Summary Error: {e}")
        return {"status": "error", "detail": str(e)}


# =========================
# ROUTE 9 — STUDY / QUIZ
# =========================
@app.post("/study")
def study(data: StudyRequest):
    try:
        result = generate_study_aid(
            context=data.content,
            aid_type=data.mode,
        )

        return {
            "status": "success",
            "result": result,
        }

    except Exception as e:
        print(f"❌ Study Error: {e}")
        return {"status": "error", "detail": str(e)}

#Route 10 — ASK FOR HELP
@app.post("/ask-for-help")
def route_ask_for_help(data: AskForHelpRequest):
    """Explicitly save a user's question to a professor."""
    print(f" [HELP DESK] Ticket from {data.user_id}: {data.question} (Topic: {data.topic})")
    
    return {
        "status": "success",
        "message": "تم إرسال سؤالك للدكتور بنجاح. هيتم الرد عليك في أقرب وقت.",
        "ticket_info": {
            "user_id": data.user_id,
            "topic": data.topic,
            "question": data.question,
            "context_snippet": data.context_snippet
        }
    }

def _pool_vectors(vecs: np.ndarray) -> np.ndarray:
    """Mean-pool rows then L2-normalize."""
    mean = vecs.mean(axis=0)
    n = float(np.linalg.norm(mean))
    if n < 1e-12:
        return mean.astype(np.float32)
    return (mean / n).astype(np.float32)


@app.post("/embed", response_model=EmbedFilesResponse)
async def embed_files(
    files: Annotated[list[UploadFile], File(description="One or more files to embed")],
) -> EmbedFilesResponse:
    """
    Accept multiple uploads (same form field `files`), run the same pipeline as
    indexing (extract → preprocess → chunk → embed), return vectors without storing.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    embedder = _get_embedder()
    out: list[FileEmbeddingResult] = []

    for upload in files:
        name = upload.filename or "upload"
        path_obj = Path(name)
        ext = path_obj.suffix.lower() or ".bin"
        stem_name = path_obj.name

        tmp_path: Path | None = None
        try:
            data = await upload.read()
            fd, tmp_path_str = tempfile.mkstemp(suffix=ext, prefix="viora_embed_")

            with os.fdopen(fd, "wb") as tmp:
                tmp.write(data)
            tmp_path = Path(tmp_path_str)

            raw = extract_text(tmp_path)
            embed_text = preprocess_for_embedding(raw)
            chunks = chunk_text(
                embed_text,
                chunk_size=settings.chunk_size,
                overlap=settings.chunk_overlap,
            )

            warning: str | None = None
            if not raw.strip():
                warning = "No text extracted (unsupported or empty file)"
            elif not chunks:
                warning = "Text extracted but produced no chunks after preprocessing"

            chunk_models: list[ChunkEmbedding] = []
            pooled: list[float] | None = None

            if chunks:
                vecs = embedder.encode(chunks)
                for i, row in enumerate(vecs):
                    chunk_models.append(
                        ChunkEmbedding(chunk_index=i, vector=row.astype(np.float64).tolist())
                    )
                pooled = _pool_vectors(vecs).astype(np.float64).tolist()

            out.append(
                FileEmbeddingResult(
                    filename=stem_name,
                    extension=ext,
                    chunk_count=len(chunk_models),
                    chunks=chunk_models,
                    pooled_embedding=pooled,
                    warning=warning,
                )
            )
        except Exception as exc:
            logger.exception("Failed to embed %s", name)
            raise HTTPException(status_code=500, detail=f"Failed to process {name}: {exc}") from exc
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    return EmbedFilesResponse(embedding_dim=settings.embedding_dim, files=out)


# =========================
# HEALTH CHECK
# =========================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "vision": florence_bot is not None,
        "stt": stt_engine is not None,
        "tts": tts_engine is not None,
    }


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)