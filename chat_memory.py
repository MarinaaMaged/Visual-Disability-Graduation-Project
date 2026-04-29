import json
from datetime import datetime
from Agent import summarize_chat_history

class ChatSession:
    """Manages the state and context of a conversation."""
    
    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.summary_context = ""
        self.latest_messages = []  # Capped at 10
        self.buffer_messages = []  # Temporary holding area (up to 6)
        
        # We can store the current active document context here
        self.active_document_context = "" 
        
    def add_message(self, role: str, content: str):
        """Adds a new message to the history and manages memory offloading."""
        msg = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        
        self.latest_messages.append(msg)
        
        # If we exceed 10 messages, pop the oldest and push to buffer
        if len(self.latest_messages) > 10:
            oldest = self.latest_messages.pop(0)
            self.buffer_messages.append(oldest)
            
            # If buffer is full (6 messages), we trigger a summarization
            if len(self.buffer_messages) >= 6:
                self._compact_memory()
                
    def _compact_memory(self):
        """Summarizes the buffer and clears it."""
        print("Compacting memory (Summarizing 6 old messages)...")
        # Generate summary of the old messages
        new_summary_part = summarize_chat_history(self.buffer_messages)
        
        # Append or replace the summary context
        if self.summary_context:
            # Optionally summarize the old summary + new summary if it gets too long
            # For now, we'll append and separate
            self.summary_context = f"{self.summary_context}\n[Earlier Context]: {new_summary_part}"
        else:
            self.summary_context = f"[Background Context]: {new_summary_part}"
            
        # Clear the buffer
        self.buffer_messages.clear()
        
    def get_conversation_context(self) -> str:
        """Constructs the full context string to be sent to the model."""
        context_parts = []
        
        if self.active_document_context:
            context_parts.append("--- CURRENT DOCUMENT CONTEXT ---")
            context_parts.append(self.active_document_context)
            context_parts.append("--------------------------------")
            
        if self.summary_context:
            context_parts.append("--- CHAT BACKGROUND SUMMARY ---")
            context_parts.append(self.summary_context)
            context_parts.append("-------------------------------")
            
        return "\n".join(context_parts)
    
    def get_chat_history(self) -> list:
        """Returns the raw latest messages."""
        return self.latest_messages
        
    def clear(self):
        """Resets the entire session."""
        self.summary_context = ""
        self.latest_messages.clear()
        self.buffer_messages.clear()
        self.active_document_context = ""