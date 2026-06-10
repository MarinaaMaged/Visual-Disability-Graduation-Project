import time
import os
import unittest.mock
from PIL import Image, ImageDraw
from gemini_tts import GeminiTTS

# --- Mocking LLM Modules for Local Testing (Without Llama/DeepSeek) ---
# We provide dummy implementations for anything that requires an API or heavy local LLM
def dummy_document_qa(context, query):
    return "Mocked QA: الشبكات العصبية مستوحاة من الدماغ البشري."

def dummy_summarize_content(context):
    return "Mocked Summary: النص يتحدث عن الذكاء الاصطناعي."

def dummy_generate_study_aid(context, format_type):
    return "Mocked Flashcard: Q: ما هي؟ A: شبكات."

def dummy_call_deepseek(messages: list) -> str:
    prompt_text = str(messages)
    if "Generate highly engaging questions" in prompt_text:
        return "['ما هو الذكاء الاصطناعي؟ (Test Question)']"
    elif "Evaluate the user's answer" in prompt_text:
        return "إجابة ممتازة! (Test Evaluation)"
    return "هذا رد تجريبي من الذكاء الاصطناعي."

# We inject these dummies so tests run locally without errors even if Llama is disabled
import sys
mock_ds = unittest.mock.MagicMock()
mock_ds.document_qa = dummy_document_qa
mock_ds.summarize_content = dummy_summarize_content
mock_ds.generate_study_aid = dummy_generate_study_aid
sys.modules['deepseek_client'] = mock_ds

# Mock VioraSTT so it doesn't download multi-gigabyte models on import!
mock_viora = unittest.mock.MagicMock()
sys.modules['viora_stt'] = mock_viora

from Agent import document_qa, summarize_content, generate_study_aid
from chat_memory import ChatSession
from pdf_processor import process_pdf
import pdf_processor
import rag_manager
import voice_quiz

GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RESET = "\033[0m"
BOLD = "\033[1m"

def run_tests():
    print(f"{BOLD}{GREEN}=== NLU Backend Components Test Suite (Local Mode) ==={RESET}")
    print(f"{YELLOW}Note: LLM calls are mocked to evaluate local pipeline execution!{RESET}")
    
    # ---------------------------------------------------------
    # PAST LOGIC: TEST 1: PDF Processor
    # ---------------------------------------------------------
    pdf_path = "AdvDB_lect1-Introduction.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"\n{YELLOW}[1] Creating dummy text PDF for testing...{RESET}")
        import fitz
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Neural Networks are computational models inspired by the human brain. They consist of layers of interconnected nodes or 'neurons'.")
        page = doc.new_page()
        page.insert_text((50, 50), "In a feedforward network, information moves in only one direction, forward, from the input nodes, through the hidden nodes and to the output nodes.")
        doc.save(pdf_path)
        doc.close()
        
    print(f"\n{CYAN}[Test 1] Testing PDF Processor (Text Extraction){RESET}")
    start = time.time()
    pdf_context = process_pdf(pdf_path, max_pages=8)
    duration = time.time() - start
    print(f"Extraction Time: {duration:.2f}s")
    print(f"Extracted Context Length: {len(pdf_context)} chars")
    print("-" * 20)
    safe_text = pdf_context[:500].encode("ascii", "ignore").decode("ascii")
    print(safe_text + "...\n[Content Snipped]")
    print("-" * 20)
    
    # ---------------------------------------------------------
    # PAST LOGIC: TEST 2: Gemini / API Functions (Mocked)
    # ---------------------------------------------------------
    print(f"\n{CYAN}[Test 2] Testing API/LLM Functions (Mocked){RESET}")
    
    print("Testing document_qa...")
    qa_ans = document_qa(pdf_context, "What is a neural network inspired by?")
    print(f"Q: What is a neural network inspired by?\nA: {GREEN}{qa_ans}{RESET}")
    
    print("\nTesting summarize_content...")
    summary = summarize_content(pdf_context)
    print(f"Summary:\n{GREEN}{summary}{RESET}")
    
    print("\nTesting generate_study_aid (Flashcards)...")
    cards = generate_study_aid(pdf_context, "flashcards")
    print(f"Cards:\n{GREEN}{cards}{RESET}")

    # ---------------------------------------------------------
    # PAST LOGIC: TEST 3: Chat Memory Session
    # ---------------------------------------------------------
    print(f"\n{CYAN}[Test 3] Testing Chat Memory & Buffer Summarization{RESET}")
    session = ChatSession("test_session_1")
    session.active_document_context = pdf_context
    
    print("Simulating 12 messages to trigger the buffer (10 active + 2 buffered, then up to 16 to trigger summary)...")
    for i in range(16):
        session.add_message("user", f"Message number {i+1} talking about something.")
        session.add_message("assistant", f"Response to message {i+1}.")
        
    print(f"Latest messages count: {len(session.latest_messages)} (Expected 10)")
    print(f"Buffer messages count: {len(session.buffer_messages)}")
    print(f"Summary Context Generated:\n{GREEN}{session.summary_context}{RESET}")

    # ---------------------------------------------------------
    # NEW LOGIC: TEST 4: OCR Engine
    # ---------------------------------------------------------
    print(f"\n{CYAN}[Test 4] Testing new OCR Engine (Local/Tesseract){RESET}")
    
    if not getattr(pdf_processor, 'TESSERACT_AVAILABLE', False):
        print(f"{YELLOW}Skipping OCR Test because Tesseract is not available.{RESET}")
    else:
        img = Image.new('RGB', (600, 200), color = (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.text((50, 50), "Test Local OCR Component", fill=(0,0,0))
        d.text((50, 100), "Hello from test_backend.py", fill=(0,0,0))
        
        start = time.time()
        try:
            text = pdf_processor.tesseract_ocr(img, lang="eng")
            dur = time.time() - start
            print(f"Extracted OCR Text [{dur:.2f}s]:\n{BOLD}{text}{RESET}")
        except Exception as e:
            print(f"{YELLOW}OCR execution failed: {e}{RESET}")

    # ---------------------------------------------------------
    # NEW LOGIC: TEST 5: RAG Pipeline
    # ---------------------------------------------------------
    print(f"\n{CYAN}[Test 5] Testing RAG Chunking & Retrieval{RESET}")
    
    dummy_text_ar = "الشبكات العصبية هي نماذج حاسوبية مستوحاة من الدماغ البشري. " * 30
    try:
        print("Clearing Vector DB...")
        rag_manager.clear_database()
        
        start = time.time()
        num_chunks = rag_manager.store_document(dummy_text_ar, "test_doc")
        store_dur = time.time() - start
        print(f"Stored {num_chunks} chunks in {store_dur:.2f}s.")
        
        start = time.time()
        retrieved = rag_manager.retrieve_context("ما هي الشبكات العصبية؟")
        ret_dur = time.time() - start
        print(f"Retrieved Context [{ret_dur:.2f}s]:\n{GREEN}{retrieved[:200]}...{RESET}")
    except Exception as e:
        print(f"{YELLOW}RAG execution failed: {e}{RESET}")


    # ---------------------------------------------------------
    # TEST 6: Voice Quiz Loop with Mocks
    # ---------------------------------------------------------
    print(f"\n{CYAN}[Test 6] Testing Voice Quiz Loop (STT MOCKED){RESET}")
    print(f"{YELLOW}Skipping microphone test to avoid STT model download.{RESET}")
    
    print(f"Running quiz on document: {pdf_path} ({len(pdf_context)} chars)")
    with unittest.mock.patch('voice_quiz.listen_for_answer', return_value="I don't know, please tell me the answer."):
        try:
            voice_quiz.run_voice_quiz(pdf_context, num_questions=1)
        except Exception as e:
            print(f"{YELLOW}Voice Quiz execution failed: {e}{RESET}")
 
    print(f"\n{BOLD}{GREEN}=== All Local Tests Completed ==={RESET}")
 
    # ---------------------------------------------------------
    # TEST 7: Gemini TTS (Real API)
    # ---------------------------------------------------------
    print(f"\n{CYAN}[Test 7] Testing Gemini TTS (Chunking + Parallel){RESET}")

    try:
        tts = GeminiTTS(
            project="489852129770",
            workers=2,  # keep low to avoid rate limits in tests
            verbose=True
        )

        test_text = (
            "الشبكات العصبية هي نماذج حاسوبية مستوحاة من الدماغ البشري. "
            "تستخدم في الذكاء الاصطناعي والتعلم العميق. "
            "تساعد في حل مشاكل معقدة مثل التعرف على الصور ومعالجة اللغة."
        )

        start = time.time()
        audio_bytes = tts.synthesize(test_text)
        duration = time.time() - start

        output_path = "test_gemini_tts.wav"
        with open(output_path, "wb") as f:
            f.write(audio_bytes)

        print(f"{GREEN}TTS Success!{RESET}")
        print(f"Saved file: {output_path}")
        print(f"Audio size: {len(audio_bytes)/1024:.2f} KB")
        print(f"Latency: {duration:.2f}s")

        # Basic validation
        if len(audio_bytes) < 1000:
            print(f"{YELLOW}Warning: Audio seems too small (possible failure){RESET}")

    except Exception as e:
        print(f"{YELLOW}Gemini TTS test failed: {e}{RESET}")

if __name__ == "__main__":
    run_tests()