import os
import tempfile
import sounddevice as sd
import soundfile as sf
from Agent import call_deepseek
from viora_stt import VioraSTT

# Initialize VioraSTT
print("Loading VioraSTT Engine for Voice Quizzes...")
try:
    stt_engine = VioraSTT().load()
except Exception as e:
    print(f"Failed to load VioraSTT: {e}")
    stt_engine = None

def listen_for_answer(timeout_secs=10) -> str:
    """Uses sounddevice to record mic audio and VioraSTT for transcription."""
    print("🎤 [Listening for your answer (Recording for 6 seconds)... Speak now!]")
    
    if not stt_engine:
        print("❌ VioraSTT engine is not loaded. Cannot capture answer.")
        return ""
        
    try:
        fs = 16000  # VioraSTT expects 16kHz
        duration = 6  # Fixed recording seconds
        
        # Record microphone
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
        sd.wait()
        print("🎤 [Processing Audio...]")
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, recording, fs)
            tmp_path = tmp.name
            
        # Transcribe
        result = stt_engine.transcribe_file(tmp_path)
        
        # Cleanup temp file
        try:
            os.remove(tmp_path)
        except OSError:
            pass
            
        if result.success and result.text:
            print(f"👂 You said: {result.text}")
            return result.text
        else:
            print(f"❌ No speech recognized or transcription error.")
            return ""
            
    except Exception as e:
        print(f"Error during audio capture/processing: {e}")
        return ""

def speak_text(text: str, filename="temp_quiz_audio.wav"):
    """Since TTS is not ready yet, this just prints the text to the terminal."""
    print(f"🔊 Assistant: {text}")

def run_voice_quiz(context: str, num_questions=3):
    """
    Runs an interactive voice loop for an exam.
    """
    print(f"\n--- 📝 Starting Interactive Voice Quiz ({num_questions} questions) ---")
    score = 0
    
    # Let the LLM generate a list of questions based on context
    sys_prompt = "You are an Egyptian AI teacher. Generate highly engaging questions based on the provided text. Return ONLY a Python-parsable list of strings, e.g. ['Question 1', 'Question 2']. Write questions in Egyptian Arabic (العامية المصرية)."
    resp = call_deepseek([
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Context:\n{context}\n\nGenerate exactly {num_questions} questions."}
    ])
    
    try:
        # Very hacky way to parse the list safely, assuming the LLM follows instructions
        import ast
        # Strip markdown code blocks if the LLM adds them
        clean_resp = resp.replace("```python", "").replace("```", "").strip()
        questions = ast.literal_eval(clean_resp)
        if not isinstance(questions, list):
            raise ValueError
    except:
        # Fallback if parsing fails
        questions = [f"سؤال {i+1}: إيه أهم نقطة في النص اللي قريناه؟" for i in range(num_questions)]

    speak_text("هنبدأ الكويز دلوقتي. جاهز؟ لو سمحت جاوب بعد ما أخلص السؤال.")
    
    for i, question in enumerate(questions):
        print(f"\nQuestion {i+1}/{num_questions}:")
        speak_text(question)
        
        user_answer = listen_for_answer()
        
        if not user_answer:
            speak_text("معلش مسمعتش إجابتك، هنتنقل للسؤال اللي بعده.")
            continue
            
        # Grade the answer
        grade_prompt = (
            "You are an Egyptian AI teacher. Evaluate the user's answer to the question based ONLY on the provided context."
            "If correct or close, say so encouragingly and explain briefly why."
            "If wrong, correct them gently."
            "ALWAYS respond in spoken Egyptian Arabic (العامية المصرية)."
        )
        
        eval_resp = call_deepseek([
            {"role": "system", "content": grade_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nUser Answer: {user_answer}"}
        ])
        
        speak_text(eval_resp)
        
    speak_text("الكويز خلص، شكراً جداً لمشاركتك يا بطل!")
    print("--- Quiz Ended ---")