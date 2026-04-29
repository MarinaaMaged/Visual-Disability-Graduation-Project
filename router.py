from schemas import NLUResult

def route_nlu_result(result: NLUResult):
    """
    Decides the 'Next Action' based on the NLU result.
    Returns: (Command_String, NLUResult)
    """
    entities = result.entities
    intent = result.intent
    
    # --- 1. Handle Clarification / Low Confidence ---
    # If confidence is low or clarification is flagged, send a CLARIFY command
    if result.needs_clarification or result.confidence < 0.6:
        return f"CLARIFY_MISSING_INFO_{intent.upper()}", result

    # --- 2. CAMERA HARDWARE CONTROL ---
    if intent == "start_camera":
        return "EXECUTE_CAMERA_START", result

    if intent == "stop_camera":
        return "EXECUTE_CAMERA_STOP", result

    # --- 3. VISION INTELLIGENCE (Florence) ---
    if intent == "analyze_image":
        if entities.target_object:
            # User asked "Where is the X?" -> Find Object
            return "EXECUTE_VISION_FIND_OBJECT", result
        # User asked "What do you see?" -> Describe Scene
        return "EXECUTE_VISION_DESCRIBE", result

    if intent == "ocr_request":
        return "EXECUTE_VISION_OCR", result

    # --- 4. FILE OPERATIONS ---
    if intent == "open_document":
        if not entities.document_name:
             return "CLARIFY_MISSING_INFO_OPEN_DOCUMENT", result
        return "EXECUTE_OPEN_FILE", result
        
    if intent == "search_file":
        if not entities.search_query:
            return "CLARIFY_MISSING_QUERY", result
        return "EXECUTE_SEARCH", result

    # --- 5. GENERIC CONTROLS ---
    if intent == "navigate_document":
        return "EXECUTE_NAVIGATION", result

    if intent == "read_document":
        action = entities.reading_action.upper() if entities.reading_action else "START"
        return f"EXECUTE_AUDIO_{action}", result

    if intent == "document_qa":
        return "EXECUTE_RAG_QUERY", result

    # --- 6. STUDY AIDS ---
    if intent == "summarize_content":
        return "EXECUTE_SUMMARIZE", result
        
    if intent == "generate_study_aid":
        study_type = getattr(entities, "study_aid_type", None)
        aid_type = study_type.upper() if study_type else "QUIZ"
        # aid_type = entities.study_aid_type.upper() if getattr(entities, 'study_aid_type', None) else "QUIZ"
        return f"EXECUTE_GENERATE_{aid_type}", result
    
    # --- 7. ASK FOR HELP ---

    if intent == "ask_for_help":
        return "EXECUTE_ASK_FOR_HELP", result

        
    # --- 8. FALLBACK ---
    if intent == "unknown":
        return "HANDLE_UNKNOWN_REQUEST", result
    
    return "UNHANDLED_INTENT", result