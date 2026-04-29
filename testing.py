import requests
import os
import io
import time

BASE_URL = "https://8000-01kp5wfqkr31z35ytgdv2waqcr.cloudspaces.litng.ai"

def print_result(endpoint, response):
    # response.elapsed automatically calculates the time taken for the request
    duration = response.elapsed.total_seconds()
    print(f"--- Testing {endpoint} ---")
    print(f"Status Code: {response.status_code}")
    print(f"Time Taken: {duration:.2f} seconds")
    
    try:
        content_type = response.headers.get("content-type", "").lower()
        if "audio" in content_type:
            # save audio file
            ext = "wav"
            if "mp3" in content_type: ext = "mp3"
            elif "flac" in content_type: ext = "flac"
            
            file_name = f"testing_audio.{ext}"
            with open(file_name, "wb") as f:
                f.write(response.content)
            print(f"Response is Audio (Length: {len(response.content)} bytes). Saved to {file_name}\n")
            
        elif "image" in content_type:
            # save image file
            ext = "jpg"
            if "png" in content_type: ext = "png"
            
            file_name = f"testing_image.{ext}"
            with open(file_name, "wb") as f:
                f.write(response.content)
            print(f"Response is Image (Length: {len(response.content)} bytes). Saved to {file_name}\n")
            
        elif "pdf" in content_type:
            # just in case an endpoint returns a PDF
            file_name = f"testing_pdf.pdf"
            with open(file_name, "wb") as f:
                f.write(response.content)
            print(f"Response is PDF (Length: {len(response.content)} bytes). Saved to {file_name}\n")
            
        else:
            # Text/JSON response
            if response.status_code == 200:
                print(f"Response: {response.json()}\n")
            else:
                print(f"Response text: {response.text[:200]}...\n")
    except Exception as e:
        print(f"Response content: {response.text[:200]}...\n")

def test_health():
    res = requests.get(f"{BASE_URL}/health")
    print_result("/health", res)

def test_process():
    res = requests.post(f"{BASE_URL}/process", json={"text": "Summarize the last lecture"})
    print_result("/process", res)

def test_chat():
    res = requests.post(f"{BASE_URL}/chat", json={"message": "Can you explain the main idea?"})
    print_result("/chat", res)

def test_summarize_chat():
    res = requests.post(f"{BASE_URL}/summarize_chat", json={
        "messages": [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a high-level programming language."},
            {"role": "user", "content": "Is it easy to learn?"},
            {"role": "assistant", "content": "Yes, it is very readable."}
        ]
    })
    print_result("/summarize_chat", res)
    
def test_tts():
    # Will stream back audio/wav
    res = requests.post(f"{BASE_URL}/tts", json={
        "text": "This is a test of the text to speech endpoint.", 
        "temperature": 0.1, 
        "exaggeration": 0.5
    })
    print_result("/tts", res)

def test_rag_ask():
    res = requests.post(f"{BASE_URL}/ask", json={"query": "Summarize what was discussed."})
    print_result("/ask", res)

def test_summarize():
    res = requests.post(f"{BASE_URL}/summarize", json={
        "content": "Deep learning is a subset of machine learning based on artificial neural networks.", 
        "mode": "summary"
    })
    print_result("/summarize", res)

def test_study():
    res = requests.post(f"{BASE_URL}/study", json={
        "content": "Linear algebra is the branch of mathematics concerning linear equations.", 
        "mode": "quiz" # quiz or flashcards
    })
    print_result("/study", res)

def test_upload_pdf():
    pdf_path = "ADV Database_Section1.pdf"
    if os.path.exists(pdf_path):
        with open(pdf_path, "rb") as f:
            res = requests.post(f"{BASE_URL}/upload_pdf", files={"file": (pdf_path, f, "application/pdf")})
        print_result("/upload_pdf", res)
    else:
        print(f"--- Testing /upload_pdf ---\nSkipped: '{pdf_path}' not found in current directory.\n")

def test_ask_for_help():
    payload = {
        "user_id": "test_user_123",
        "question": "انا مش فاهم الجزء الخاص باستخدام داتا بيز، ممكن توضيح؟",
        "topic": "Database Initialization",
        "context_snippet": "The user was on page 15 studying Advanced Databases."
    }
    
    # Optional fields in the payload: topic, context_snippet, and user_id 
    # Only "question" is strictly required by the updated schema.
    
    res = requests.post(f"{BASE_URL}/ask-for-help", json=payload)
    print_result("Testing /ask-for-help", res)


def test_vision():
    print("--- Testing /vision ---")
    file_path = "sunglasses.jpg"
    
    # Verify the file exists so we don't hit a FileNotFoundError
    if not os.path.exists(file_path):
        print(f"Skipped: '{file_path}' not found in the current directory.\n")
        return

    try:
        with open(file_path, "rb") as f:
            # We send 'task' as a form field to get the description
            # Florence-2 usually uses <CAPTION> or <DETAILED_CAPTION>
            payload = {
                "task": "<DETAILED_CAPTION>", 
                "target_object": "" # Optional for captioning
            }
            
            # The 'files' dictionary maps to your 'file: UploadFile' parameter
            files = {
                "file": (file_path, f, "image/jpeg")
            }
            
            res = requests.post(
                f"{BASE_URL}/vision", 
                files=files, 
                data=payload
            )
            
            print_result("/vision", res)
            
    except Exception as e:
        print(f"Failed: {e}\n")

if __name__ == "__main__":
    print(f"Starting test suite against {BASE_URL}...\n")
    try:
        test_health()
        test_process()
        test_chat()
        test_summarize_chat()
        test_tts()
        test_upload_pdf() 
        test_rag_ask() # Dependent on a document being loaded for accurate info
        test_summarize()
        test_study()
        test_vision()
        test_ask_for_help()

        print("✅ Finished Endpoint Tests.")
    except requests.exceptions.ConnectionError:
        print(f"❌ ERROR: Could not connect to {BASE_URL}. Ensure your server is running or URL is correct.")
