import sys
import os
import json
import tempfile
import uvicorn
import torch
from typing import Optional, Any
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
from google import genai
from google.genai import types
import io
import struct
import time

# =========================
# CORE BRAINS
# =========================
from llama_nlu import llama_nlu, load_resources
from router import route_nlu_result
from viora_stt import VioraSTT

# =========================
# ASSISTANT BRAINS
# =========================
from pdf_processor import process_pdf
from rag_manager import store_document, retrieve_context
from Agent import (
    document_qa,
    summarize_content,
    generate_study_aid,
    summarize_chat_history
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

def write_wav_header(raw_data: bytes, sample_rate: int = 24000):
    """
    Ensures the audio data is treated as 16-bit Mono PCM.
    """
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    
    # RIFF header: 44 bytes
    header = struct.pack('<4sI4s4sIHHIIHH4sI',
        b'RIFF', 36 + len(raw_data), b'WAVE', b'fmt ', 16, 1, 
        num_channels, sample_rate, byte_rate, block_align, 
        bits_per_sample, b'data', len(raw_data))
    
    return header + raw_data

# =========================
# STARTUP
# =========================
@app.on_event("startup")
def startup_event():
    global stt_engine, tts_engine

    print("🚀 STARTING VIORA BRAIN SERVER...")

    torch.cuda.empty_cache()

    # STT
    stt_engine = VioraSTT(verbose=True)
    stt_engine.load()
    torch.cuda.empty_cache()

    # TTS Lazy Load
    from viora_tts import VioraTTS
    tts_engine = VioraTTS(verbose=True)
    tts_engine.load()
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


# =========================
# MODELS
# =========================
class RequestData(BaseModel):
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
def process_text(data: RequestData):
    print(f"📩 Input: {data.text}")

    try:
        nlu_result = llama_nlu(data.text)
        command, _ = route_nlu_result(nlu_result)

        print("\n" + "=" * 40)
        print("🧠 FINAL PARSED JSON:")
        print(json.dumps(nlu_result.model_dump(), indent=4, ensure_ascii=False))
        print("=" * 40 + "\n")

        return {
            "status": "success",
            "decision": command,
            "nlu": nlu_result.model_dump(),
        }

    except Exception as e:
        print(f"❌ Text Error: {e}")
        return {"decision": "UNKNOWN", "error": str(e)}


# =========================
# ROUTE 3 — TTS
# =========================
@app.post("/tts")
async def text_to_speech(data: TTSRequest):
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS Engine not ready")

    try:
        audio_buffer = tts_engine.synthesize(
            text=data.text,
            temperature=data.temperature,
            exaggeration=data.exaggeration,
        )

        return StreamingResponse(audio_buffer, media_type="audio/wav")

    except Exception as e:
        print(f"❌ TTS Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/gemini-tts")
async def gemini_text_to_speech(data: TTSRequest):
    start_time = time.perf_counter()  # high precision timer

    try:
        client = genai.Client(
            vertexai=True, 
            project='489852129770', 
            location='us-central1'
        )

        response = client.models.generate_content(
            model="gemini-3.1-flash-tts-preview",
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    language_code="ar-EG",
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name='Achernar'
                        )
                    )
                )
            ),
            contents=data.text
        )

        if not response.candidates or not response.candidates[0].content.parts:
            raise ValueError("No audio data returned from Gemini")

        part = response.candidates[0].content.parts[0]

        raw_audio = part.inline_data.data
        if isinstance(raw_audio, str):
            import base64
            raw_audio = base64.b64decode(raw_audio)

        wav_audio = write_wav_header(raw_audio, sample_rate=24000)

        end_time = time.perf_counter()
        duration = end_time - start_time

        print(f"⏱️ TTS duration: {duration:.3f} seconds")

        return Response(
            content=wav_audio,
            media_type="audio/wav",
            headers={
                "Content-Length": str(len(wav_audio)),
                "Content-Disposition": "inline; filename=viora_output.wav",
                "Accept-Ranges": "bytes",
                "X-Processing-Time": str(duration)  # optional: expose to client
            }
        )

    except Exception as e:
        end_time = time.perf_counter()
        duration = end_time - start_time

        print(f"❌ Error: {e}")
        print(f"⏱️ Failed after: {duration:.3f} seconds")

        raise HTTPException(status_code=500, detail=str(e))
# =========================
# ROUTE 4 — VISION
# =========================
# @app.post("/vision")
# async def process_image(
#     file: UploadFile = File(...),
#     task: str = Form(...),
#     target_object: Optional[str] = Form(None),
# ):
#     print(f"📷 Vision Request. Task: {task}")

#     if florence_bot is None:
#         return {"status": "error", "detail": "Vision not initialized"}

#     try:
#         image_bytes = await file.read()
#         raw_result = florence_bot.analyze(image_bytes, task_prompt=task)
#         final_result = clean_florence_output(raw_result, task)

#         return {"status": "success", "result": final_result}

#     except Exception as e:
#         print(f"❌ Vision Error: {e}")
#         return {"status": "error", "detail": str(e)}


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


# =========================
# HEALTH CHECK
# =========================
@app.get("/health")
def health():
    return {
        "status": "ok",
        # "vision": florence_bot is not None,
        "stt": stt_engine is not None,
        "tts": tts_engine is not None,
    }


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)