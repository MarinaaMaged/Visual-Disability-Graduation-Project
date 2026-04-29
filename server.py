import sys
import os
import json
import tempfile
import uvicorn
import torch
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# IMPORT BRAINS (TTS is lazy-loaded, don't import here)
from llama_nlu import llama_nlu, load_resources 
from vision import FlorenceViewer
from router import route_nlu_result
from viora_stt import VioraSTT

app = FastAPI()

# --- GLOBAL STATE ---
florence_bot: Optional[Any] = None
stt_engine: Optional[Any] = None
tts_engine: Optional[Any] = None 

@app.on_event("startup")
def startup_event():
    global florence_bot, stt_engine, tts_engine

    print("🚀 STARTING VIORA BRAIN SERVER...")
    
    # 1. Llama loads into a clean CUDA state
    load_resources()
    torch.cuda.empty_cache()

    # 2. Florence
    florence_bot = FlorenceViewer()
    torch.cuda.empty_cache()

    # 3. STT
    stt_engine = VioraSTT(verbose=True)
    stt_engine.load()
    torch.cuda.empty_cache()

    # 4. TTS — lazy import so Chatterbox doesn't touch CUDA before Llama
    from viora_tts import VioraTTS
    tts_engine = VioraTTS(verbose=True)
    tts_engine.load()

    print("✅ SYSTEM READY.")

# --- HELPER: CLEAN VISION OUTPUT ---
def clean_florence_output(vision_result: Any, task: str) -> Any:
    data = vision_result
    if isinstance(data, dict):
        for key in ['<OCR>', '<OD>', '<CAPTION>', '<DETAILED_CAPTION>', '<MORE_DETAILED_CAPTION>']:
            if key in data:
                data = data[key]
                break
    
    if task == "<OD>":
        return data 

    return str(data)

# --- MODELS ---
class RequestData(BaseModel):
    text: str

class TTSRequest(BaseModel):
    text: str
    temperature: Optional[float] = 0.7
    exaggeration: Optional[float] = 0.7

# --- ROUTE 1: STT (Audio to Text) ---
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
            "text": result.text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").strip(),
            "status": "success" if result.success else "error"
        }
    except Exception as e:
        print(f"Server Error: {e}")
        return {"text": "", "status": "error"}

# --- ROUTE 2: NLU (Text to Intent) ---
@app.post("/process")
def process_text(data: RequestData):
    print(f"📩 Input: {data.text}")
    try:
        nlu_result = llama_nlu(data.text)
        command, _ = route_nlu_result(nlu_result)
        
        print("\n" + "="*40)
        print("🧠 FINAL PARSED JSON:")
        print(json.dumps(nlu_result.model_dump(), indent=4, ensure_ascii=False))
        print("="*40 + "\n")

        return {
            "status": "success", 
            "decision": command, 
            "nlu": nlu_result.model_dump()
        }
    except Exception as e:
        print(f"❌ Text Error: {e}")
        return {"decision": "UNKNOWN", "error": str(e)}

# --- ROUTE 3: TTS (Text to Egyptian Audio) ---
@app.post("/tts")
async def text_to_speech(data: TTSRequest):
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS Engine not ready")
    
    print(f"🗣️ TTS Request: {data.text}")
    try:
        audio_buffer = tts_engine.synthesize(
            text=data.text,
            temperature=data.temperature,
            exaggeration=data.exaggeration
        )
        return StreamingResponse(audio_buffer, media_type="audio/wav")
        
    except Exception as e:
        print(f"❌ TTS Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- ROUTE 4: VISION ---
@app.post("/vision")
async def process_image(
    file: UploadFile = File(...), 
    task: str = Form(...),
    target_object: Optional[str] = Form(None) 
):
    print(f"📷 Vision Request. Task: {task}")
    
    if task == "<OCR>":
        return {"status": "success", "result": "OCR_DISABLED_WAITING_FOR_NEW_MODEL"}

    if florence_bot is None:
        return {"status": "error", "detail": "Vision Model not initialized yet."}

    try:
        image_bytes = await file.read()
        raw_result = florence_bot.analyze(image_bytes, task_prompt=task)
        final_result = clean_florence_output(raw_result, task)
        
        print(f"✅ Final Output: {final_result}") 
        return {"status": "success", "result": final_result}

    except Exception as e:
        print(f"❌ Vision Error: {e}")
        return {"status": "error", "detail": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)