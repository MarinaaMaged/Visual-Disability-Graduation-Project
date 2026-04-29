import os
import sys
import time
from llama_nlu import llama_nlu
from router import route_nlu_result
from chat_memory import ChatSession
from Agent import document_qa, summarize_content, generate_study_aid, call_deepseek
from pdf_processor import process_pdf
import rag_manager
from voice_quiz import run_voice_quiz

# ANSI colors for nice CLI
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
RESET = "\033[0m"

def main():
    print(f"{GREEN}=== NLU + DeepSeek Integrated Study Assistant ==={RESET}")
    print("Commands:")
    print("  'exit' to quit")
    print("  'load filename.pdf' to load a PDF context")
    print("---")
    
    session = ChatSession("user_1")
    
    while True:
        try:
            user_input = input(f"\n{YELLOW}You: {RESET}").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
                
            if user_input.lower().startswith("load "):
                pdf_path = user_input[5:].strip()
                if os.path.exists(pdf_path):
                    print(f"{CYAN}[System]{RESET} Processing PDF '{pdf_path}'... This might take a moment if it has images.")
                    start_time = time.time()
                    pdf_context = process_pdf(pdf_path)
                    duration = time.time() - start_time
                    
                    # Store in ChromaDB
                    print(f"{CYAN}[System]{RESET} Storing document in Vector DB...")
                    rag_manager.clear_database()
                    chunks_stored = rag_manager.store_document(pdf_context, os.path.basename(pdf_path))
                    
                    session.active_document_context = f"Active document: {os.path.basename(pdf_path)}"
                    print(f"{GREEN}[System]{RESET} PDF loaded and indexed ({chunks_stored} chunks) in {duration:.2f}s!")
                else:
                    print(f"{RED}[System]{RESET} File not found: {pdf_path}")
                continue

            # 1. Run NLU
            nlu_result = llama_nlu(user_input)
            decision, payload = route_nlu_result(nlu_result)
            
            print(f"{MAGENTA}[NLU Debug]{RESET} Intent: {payload.intent} | Configured Strategy: {decision}")
            
            # 2. Add message to memory
            session.add_message("user", user_input)
            
            # 3. Handle specific execution paths using DeepSeek
            response_text = ""
            
            if "RAG_QUERY" in decision:
                # Document Q&A
                print(f"{CYAN}[Thinking]{RESET} Querying document...")
                if session.active_document_context:
                    retrieved_context = rag_manager.retrieve_context(user_input, n_results=4)
                    full_context = f"{session.get_conversation_context()}\n\n---\n{retrieved_context}"
                    response_text = document_qa(full_context, user_input)
                else:
                    response_text = "There is no document loaded to query!"
                
            elif "SUMMARIZATION" in decision:
                # Summarize
                print(f"{CYAN}[Thinking]{RESET} Summarizing content...")
                if session.active_document_context:
                    # For a basic summary, retrieve the top concepts based on a generic summary query
                    generic_context = rag_manager.retrieve_context("Main key concepts and summary of the document", n_results=5)
                    response_text = summarize_content(generic_context)
                else:
                    response_text = "There is no document loaded to summarize!"
                    
            elif "GENERATE_QUIZ" in decision or "GENERATE_FLASHCARDS" in decision:
                # Study Aids
                aid_type = "quiz" if "GENERATE_QUIZ" in decision else "flashcards"
                print(f"{CYAN}[Thinking]{RESET} Generating {aid_type}...")
                if session.active_document_context:
                    context_for_quiz = rag_manager.retrieve_context("Generate a comprehensive quiz covering main topics", n_results=5)
                    
                    if aid_type == "quiz":
                        print(f"{CYAN}Starting interactive voice quiz loop...{RESET}")
                        run_voice_quiz(context_for_quiz, num_questions=3)
                        response_text = "[Notice] I have completed the interactive voice quiz with you."
                    else:
                        response_text = generate_study_aid(context_for_quiz, aid_type)
                else:
                    response_text = f"There is no document loaded to create {aid_type} from!"
            
            else:
                # General conversation / fallback using memory
                print(f"{CYAN}[Thinking]{RESET} Responding contextually...")
                system_prompt = (
                    "You are a helpful study assistant. Use the conversation memory to maintain context. "
                    "If a document is loaded, use it to assist the user."
                )
                
                messages = [
                    {"role": "system", "content": system_prompt + "\n\n" + session.get_conversation_context()}
                ] + session.get_chat_history()
                
                response_text = call_deepseek(messages)
            
            # 4. Save assistant response and print
            session.add_message("assistant", response_text)
            print(f"\n{GREEN}Assistant: {RESET}{response_text}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"{RED}An error occurred: {e}{RESET}")

if __name__ == "__main__":
    main()