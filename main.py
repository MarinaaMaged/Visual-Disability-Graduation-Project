import time
import arabic_reshaper
import os
import io
from typing import cast
from bidi.algorithm import get_display
from PIL import Image

# Import your Brains
from llama_nlu import llama_nlu, load_resources as load_llama
from router import route_nlu_result
# Import Vision safely
try:
    from vision import FlorenceViewer
except ImportError:
    from nlu.vision import FlorenceViewer

# ANSI colors for readable output
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
RESET = "\033[0m"

# --- HELPER FUNCTIONS ---
def fix_text(text: str) -> str:
    """Fixes Arabic text for terminal display (Right-to-Left support)."""
    if not text: return ""
    try:
        reshaped = arabic_reshaper.reshape(text)
        return cast(str, get_display(reshaped))
    except: return text

def create_dummy_image():
    """Creates a simple red image to test Florence without a camera."""
    img = Image.new('RGB', (640, 480), color = 'red')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    return img_byte_arr.getvalue()

# --- TEST SUITES ---
def test_llama_command(text: str):
    display_text = fix_text(text)
    print(f"\n{YELLOW}User says:{RESET} '{display_text}'")
    
    start = time.time()
    # 1. Run Llama
    nlu_result = llama_nlu(text)
    # 2. Run Router
    decision, _ = route_nlu_result(nlu_result)
    duration = time.time() - start
    
    # 3. Display Results
    color = GREEN if "EXECUTE" in decision else (CYAN if "CLARIFY" in decision else RED)
    print(f"   Time: {duration:.2f}s")
    print(f"   Decision: {color}{decision}{RESET}")
    print(f"   Translated: {nlu_result.translated_text}") 
    print(f"   Intent: {nlu_result.intent} (Conf: {nlu_result.confidence:.2f})")
    
    # Display Entities
    if nlu_result.entities:
        ents = nlu_result.entities.model_dump(exclude_none=True)
        clean_ents = {k: fix_text(str(v)) if isinstance(v, str) else v for k, v in ents.items()}
        print(f"   Entities: {clean_ents}")

def test_florence_vision():
    print(f"\n{CYAN}--- Testing Florence-2 Vision (The Eyes) ---{RESET}")
    try:
        print("👁️ Loading Vision Model...")
        # 1. Initialize
        bot = FlorenceViewer()
        
        # 2. Create Dummy Image
        image_bytes = create_dummy_image()
        
        # 3. Test Tasks
        tasks = [
            "<CAPTION>", 
            "<OD>", 
            "<DETAILED_CAPTION>"
        ]
        
        for task in tasks:
            start = time.time()
            print(f"\n📸 Testing Task: {task}")
            result = bot.analyze(image_bytes, task_prompt=task)
            duration = time.time() - start
            print(f"   Time: {duration:.2f}s")
            print(f"   Result: {result}")
            
    except Exception as e:
        print(f"{RED}❌ Vision Test Failed: {e}{RESET}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print(f"{GREEN}=== Viora Ultimate Stress Test ==={RESET}")

    # 1. TEST VISION FIRST (To ensure model loads)
    test_florence_vision()

    # 2. TEST LLAMA INTELLIGENCE
    print(f"\n{GREEN}--- Testing Llama 3.1 NLU (The Brain) ---{RESET}")
    
    test_suite = {
        "1. Camera & Vision Logic": [
            "افتحي الكاميرا",
            "شايفة ايه قدامك؟",  # Should trigger EXECUTE_VISION_DESCRIBE
            "فين المفاتيح؟",      # Should trigger EXECUTE_VISION_FIND_OBJECT + target="keys"
            "اقري الورقة دي",     # Should trigger EXECUTE_VISION_OCR
        ],
        "2. File & Search (Arabized English)": [
            "افتحلي فايل الانترو تو سي اس", 
            "دورلي على بوك عن النيوريل نيتورك",
        ],
        "3. Navigation & Reading": [
            "هات صفحة 15",
            "ستارت ريدينج",
        ],
        "4. Safety & System": [
            "بطل زن",
            "اعملي كويز",
        ]
    }

    # Run Text Tests
    for category, commands in test_suite.items():
        print(f"\n{CYAN}=== {category} ==={RESET}")
        for cmd in commands:
            test_llama_command(cmd)

    print(f"\n{GREEN}✅ Test Complete.{RESET}")