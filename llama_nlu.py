import torch
import json
import re
import os
from dotenv import load_dotenv
from typing import Tuple, Any, Optional
from huggingface_hub import login
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig, 
    pipeline, 
    Pipeline,
    PreTrainedTokenizer
)
from schemas import NLUResult, Entities
from llama_prompt import SYSTEM_PROMPT
import time
load_dotenv()
# --- AUTHENTICATION ---
HF_TOKEN = os.getenv("HF_TOKEN")
login(token=HF_TOKEN)

# --- CONFIGURATION ---
MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_global_pipeline: Optional[Pipeline] = None
_global_tokenizer: Optional[PreTrainedTokenizer] = None

def load_resources() -> Tuple[Pipeline, PreTrainedTokenizer]:
    global _global_pipeline, _global_tokenizer
    
    if _global_pipeline is not None and _global_tokenizer is not None:
        return _global_pipeline, _global_tokenizer

    print(f"Loading Llama 3.1 Model on {DEVICE}...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
        token=HF_TOKEN
    )

    text_generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=400, 
        do_sample=False,    
        return_full_text=False
    )
    
    _global_pipeline = text_generator
    _global_tokenizer = tokenizer
    
    print("Llama 3.1 Model Loaded Successfully!")
    return text_generator, tokenizer

def _clean_json_output(text: str) -> str:
    text = text.strip()
    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        return match.group(1)
    return text

def llama_nlu(text: str) -> NLUResult:
    """
    Analyzes User Input -> Returns Intent & Entities with precise timing logs
    """
    total_start = time.perf_counter()
    
    # 1. Resource Check (Should be instant if already loaded)
    resource_start = time.perf_counter()
    generator, tokenizer = load_resources()
    resource_time = time.perf_counter() - resource_start

    # 2. Template / Prompt Construction
    prompt_start = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    
    prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    prompt_time = time.perf_counter() - prompt_start

    try:
        # 3. THE HEAVY LIFTING: Model Inference
        inference_start = time.perf_counter()
        outputs: Any = generator(prompt)
        inference_time = time.perf_counter() - inference_start
        
        raw_output = str(outputs[0]["generated_text"])
        
        # 4. Cleaning and Parsing
        parse_start = time.perf_counter()
        json_str = _clean_json_output(raw_output)
        data = json.loads(json_str)
        
        entities_data = data.get("entities", {}) or {}
        entities_obj = Entities(**entities_data)
        
        result = NLUResult(
            translated_text=data.get("translated_text", "Translation not provided"),
            intent=data.get("intent", "unknown"),
            confidence=float(data.get("confidence", 0.0)),
            entities=entities_obj,
            needs_clarification=data.get("needs_clarification", False)
        )
        parse_time = time.perf_counter() - parse_start
        total_time = time.perf_counter() - total_start

        # --- DETAILED LOGGING ---
        print("\n" + "⏱️ " * 10)
        print(f"PERFORMANCE REPORT:")
        print(f"├─ Resources Load:  {resource_time:.4f}s")
        print(f"├─ Prompt Template: {prompt_time:.4f}s")
        print(f"├─ GPU INFERENCE:   {inference_time:.4f}s  <-- Check this!")
        print(f"├─ JSON/Pydantic:   {parse_time:.4f}s")
        print(f"└─ TOTAL NLU TIME:  {total_time:.4f}s")
        print("⏱️ " * 10 + "\n")
        
        return result

    except Exception as e:
        print(f"System Error: {e}")
        return NLUResult(
            translated_text="System Error",
            intent="unknown", 
            confidence=0.0, 
            entities=Entities()
        )