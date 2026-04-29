import os
from openai import OpenAI
import json
import re

# Fetching the DeepSeek API key from environment, or use the provided one as fallback for testing.
# Best practice is to set DEEPSEEK_API_KEY as an env variable.
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# Initialize the client pointing to OpenRouter's API
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://openrouter.ai/api/v1")

def clean_for_tts(text: str) -> str:
    """Strip markdown, symbols, and formatting so TTS reads naturally."""
    # Remove markdown bold/italic
    text = re.sub(r'\*{1,3}(.*?)\*{1,3}', r'\1', text)
    # Remove markdown headers
    text = re.sub(r'#{1,6}\s*', '', text)
    # Remove bullet points and dashes
    text = re.sub(r'^\s*[-•*]\s*', '', text, flags=re.MULTILINE)
    # Remove numbered lists
    text = re.sub(r'^\s*\d+\.\s*', '', text, flags=re.MULTILINE)
    # Remove backticks / code blocks
    text = re.sub(r'`{1,3}.*?`{1,3}', '', text, flags=re.DOTALL)
    # Remove colons used as markdown separators like "Term:"
    text = re.sub(r'::', ':', text)
    text = re.sub(r'\n{2,}', '. ', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()

def call_deepseek(messages: list) -> str:
    """Wrapper to call DeepSeek Chat API via OpenRouter."""
    try:
        response = client.chat.completions.create(
            model="google/gemini-2.5-flash-lite",
            messages=messages,
            # Adjust temperature based on needs
            temperature=0.3,
            max_tokens=2048
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"DeepSeek API Error: {e}")
        return "Sorry, I couldn't generate a response at the moment."

def document_qa(context: str, question: str) -> str:
    """Answers a question based solely on the provided document context."""
    system_prompt = (
        "You are an intelligent study assistant. "
        "Answer the user's question based ONLY on the provided document context. "
        "If the answer is not in the context, say 'I cannot find the answer in the current document.' "
        "Keep your answers concise and directly to the point. Answer ALWAYS in Egyptian Arabic (العامية المصرية), "
        "but keep technical terms in English where appropriate so it is coherent. "
        "CRITICAL: Do not add any conversational filler, introductory text, or follow-up questions. Output ONLY the answer."
    )
    
    user_prompt = f"Context:\n---\n{context}\n---\n\nQuestion: {question}"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    # return call_deepseek(messages)
    return clean_for_tts(call_deepseek(messages))

def summarize_content(context: str) -> str:
    """Provides a structured summary of the given context."""
    system_prompt = (
        "You are an expert summarizer. Provide a concise, highly structured summary "
        "of the following text. Highlight the most important concepts, definitions, "
        "and key takeaways. Use bullet points for readability. "
        "Respond ALWAYS in Egyptian Arabic (العامية المصرية), keeping technical terms in English so it remains coherent. "
        "CRITICAL: Do not add any conversational filler, introductory text, or follow-up questions. Output ONLY the summary."
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context}
    ]
    
    # return call_deepseek(messages)
    return clean_for_tts(call_deepseek(messages))

def generate_study_aid(context: str, aid_type: str = "quiz") -> str:
    """Generates study materials like quizzes or flashcards based on the context."""
    if aid_type.lower() == "flashcards":
        instruction = (
            "Extract the most important terms and concepts from the text and create a set of flashcards. "
            "Format them as Term: Definition."
        )
    else: # Default to quiz
        instruction = (
            "Create a short multiple-choice quiz (3-5 questions) based on the core concepts in the text. "
            "Provide the correct answers at the very end."
        )
        
    system_prompt = f"You are an expert educator. {instruction}\nRespond ALWAYS in Egyptian Arabic (العامية المصرية), keeping technical terms in English for coherence. CRITICAL: Do not add any conversational filler, introductory text, or follow-up questions. Output ONLY the requested study aid."
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context}
    ]
    
    # return call_deepseek(messages)
    return clean_for_tts(call_deepseek(messages))

def summarize_chat_history(messages_buffer: list) -> str:
    """Summarizes an older block of chat messages to save context space."""
    if not messages_buffer:
        return ""
        
    # Convert message dicts to readable string
    chat_log = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in messages_buffer])
    
    system_prompt = (
        "You are an assistant memory compiler. "
        "Please read the following sequence of old chat messages and summarize the core topics discussed, "
        "important decisions made, or key information shared. "
        "Keep the summary extremely brief (2-3 sentences max) so it can be used as background context. "
        "Focus on facts, not conversational filler."
        "CRITICAL: Output plain text only. No markdown, no bullet symbols it can be numbered, "
        "no asterisks, no headers. Write in flowing sentences suitable for speech."

    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Chat Log:\n{chat_log}"}
    ]
    
    return call_deepseek(messages)