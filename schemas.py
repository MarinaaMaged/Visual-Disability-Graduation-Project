from pydantic import BaseModel, Field
from typing import Optional, List, Literal

class Entities(BaseModel):
    # --- Vision Entities (Florence) ---
    target_object: Optional[str] = Field(default=None, description="Object to find in the image (e.g., 'keys').")

    # --- Search & File Entities ---
    search_query: Optional[str] = Field(default=None, description="The topic to search for.")
    file_types: Optional[List[str]] = Field(default=None, description="List of allowed extensions e.g. ['pdf'].")
    document_name: Optional[str] = Field(default=None, description="Name of the file.")
    
    # --- Navigation ---
    page_number: Optional[int] = None
    navigation_direction: Optional[Literal["next", "previous", "to", "forward", "back"]] = None
    
    # --- Reading & Q&A ---
    reading_action: Optional[Literal["start", "stop", "pause", "resume"]] = None
    question: Optional[str] = None
    
    # --- Study Aids ---
    study_aid_type: Optional[Literal["quiz", "flashcards"]] = None
    summary_format: Optional[str] = None
    focus_status: Optional[Literal["enable", "disable"]] = None

    # --- Help / Support ---
    help_topic: Optional[str] = Field(default=None, description="Topic the user wants to ask the professor about.")

class NLUResult(BaseModel):
    # CRITICAL: This field forces Llama to output the English translation FIRST.
    translated_text: str = Field(..., description="The English translation of the user input.")
    
    intent: str
    confidence: float
    entities: Entities
    needs_clarification: bool = False