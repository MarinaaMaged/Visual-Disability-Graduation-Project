from typing import List, Dict

class IntentDef:
    def __init__(self, name, description, entities, required_entities, rules, examples):
        self.name = name
        self.description = description
        self.entities = entities
        self.required_entities = required_entities
        self.rules = rules
        self.examples = examples

MASTER_INTENTS = [
    # --- 1. HARDWARE CONTROL (CAMERA) ---
    IntentDef(
        name="start_camera",
        description="Turn on the camera feed.",
        entities={}, required_entities=[],
        rules=["Triggers: 'افتحي الكاميرا', 'شغلي الفيديو', 'افتحي عينك'."],
        examples=[
            {"user": "افتحي الكاميرا", "json": '{"translated_text": "Open the camera", "intent": "start_camera", "confidence": 1.0, "entities": {}}'}
        ]
    ),
    IntentDef(
        name="stop_camera",
        description="Turn off the camera feed.",
        entities={}, required_entities=[],
        rules=["Triggers: 'اقفلي الكاميرا', 'اطفي الفيديو'."],
        examples=[
            {"user": "اقفلي الكاميرا بقى", "json": '{"translated_text": "Close the camera", "intent": "stop_camera", "confidence": 1.0, "entities": {}}'}
        ]
    ),

    # --- 2. VISION TASKS (FLORENCE) ---
    IntentDef(
        name="analyze_image",
        description="Describe scene or find objects.",
        entities={"target_object": "Object to find (e.g. 'keys'). Null if general."},
        required_entities=[],
        rules=["Triggers: 'شايفة ايه', 'وصف', 'فين المفاتيح'."],
        examples=[
            {"user": "شايفة ايه قدامك؟", "json": '{"translated_text": "What do you see?", "intent": "analyze_image", "confidence": 1.0, "entities": {"target_object": null}}'},
            {"user": "فين الموبايل؟", "json": '{"translated_text": "Where is the mobile?", "intent": "analyze_image", "confidence": 1.0, "entities": {"target_object": "mobile"}}'}
        ]
    ),
    IntentDef(
        name="ocr_request",
        description="Read visible text (OCR).",
        entities={}, required_entities=[],
        rules=["Triggers: 'اقري الورقة', 'اسكان', 'مكتوب ايه'."],
        examples=[
            {"user": "اقري الورقة دي", "json": '{"translated_text": "Read this paper", "intent": "ocr_request", "confidence": 1.0, "entities": {}}'}
        ]
    ),

    # --- 3. FILE OPERATIONS (PHONETIC REPAIR) ---
    IntentDef(
        name="open_document",
        description="Open a local file.",
        entities={"document_name": "Filename in English."},
        required_entities=["document_name"],
        rules=["Phonetic Repair: Convert 'فايل', 'انترو' -> 'File', 'Intro'."],
        examples=[
            {"user": "افتحلي فايل الانترو تو سي اس", "json": '{"translated_text": "Open the Intro to CS file", "intent": "open_document", "confidence": 1.0, "entities": {"document_name": "Intro to CS"}}'}
        ]
    ),
    IntentDef(
        name="search_file",
        description="Search for resources.",
        entities={"search_query": "Topic.", "file_types": "List of extensions."},
        required_entities=["search_query"],
        rules=["'بي دي اف' -> 'pdf', 'سلايدز' -> 'pptx'."],
        examples=[
            {"user": "دورلي على بوك عن النيوريل نيتورك", "json": '{"translated_text": "Find a book about Neural Networks", "intent": "search_file", "confidence": 0.9, "entities": {"search_query": "Neural Networks", "file_types": ["pdf"]}}'}
        ]
    ),

    # --- 4. NAVIGATION ---
    IntentDef(
        name="navigate_document",
        description="Move inside document.",
        entities={"page_number": "Integer.", "navigation_direction": "'next', 'previous', 'to'."},
        required_entities=[],
        rules=["'الصفحة اللي بعدها' -> next."],
        examples=[
            {"user": "هات بيج فيفتين", "json": '{"translated_text": "Get Page 15", "intent": "navigate_document", "confidence": 1.0, "entities": {"page_number": 15, "navigation_direction": "to"}}'}
        ]
    ),

    # --- 5. READING CONTROL ---
    IntentDef(
        name="read_document",
        description="Control TTS audio.",
        entities={"reading_action": "'start', 'stop', 'pause', 'resume'."},
        required_entities=["reading_action"],
        rules=["'Wait' -> pause, 'Continue' -> resume."],
        examples=[
            {"user": "ستارت ريدينج", "json": '{"translated_text": "Start reading", "intent": "read_document", "confidence": 1.0, "entities": {"reading_action": "start"}}'}
        ]
    ),

    # --- 6. Q&A ---
    IntentDef(
        name="document_qa",
        description="Ask questions about content.",
        entities={"question": "The question text."},
        required_entities=["question"],
        rules=["Capture full question."],
        examples=[
            {"user": "هو يعني ايه بولي مورفيزم", "json": '{"translated_text": "What does Polymorphism mean?", "intent": "document_qa", "confidence": 1.0, "entities": {"question": "What does Polymorphism mean?"}}'}
        ]
    ),

    # --- 7. STUDY AIDS ---
    IntentDef(
        name="summarize_content",
        description="Summarize content.",
        entities={"summary_format": "Format (bullets, etc)."},
        required_entities=[],
        rules=["Triggers: Summarize, recap, تلخيص."],
        examples=[
            {"user": "لخصلي الجزء ده", "json": '{"translated_text": "Summarize this part", "intent": "summarize_content", "confidence": 1.0, "entities": {"summary_format": "bullets"}}'}
        ]
    ),
    IntentDef(
        name="generate_study_aid",
        description="Create quizzes/flashcards.",
        entities={"study_aid_type": "'quiz' or 'flashcards'."},
        required_entities=["study_aid_type"],
        rules=["'كويز' -> quiz, 'فلاش كارد' -> flashcards."],
        examples=[
            {"user": "اعملي كويز", "json": '{"translated_text": "Make a quiz", "intent": "generate_study_aid", "confidence": 1.0, "entities": {"study_aid_type": "quiz"}}'}
        ]
    ),

    # --- 8. SYSTEM & FALLBACKS ---
    IntentDef(
        name="focus_alert_control",
        description="Manage focus mode.",
        entities={"focus_status": "'enable' or 'disable'."},
        required_entities=["focus_status"],
        rules=["'بطل زن' -> disable."],
        examples=[
            {"user": "بطل زن", "json": '{"translated_text": "Stop buzzing", "intent": "focus_alert_control", "confidence": 1.0, "entities": {"focus_status": "disable"}}'}
        ]
    ),
    IntentDef(
        name="clarification",
        description="Vague input.",
        entities={}, required_entities=[], rules=[],
        examples=[{"user": "طب وبعدين", "json": '{"translated_text": "So then?", "intent": "clarification", "confidence": 1.0, "entities": {}}'}]
    ),
    IntentDef(
        name="ask_for_help",
        description="User wants a human professor to explain.",
        entities={"help_topic": "The topic the user needs help with, if mentioned."},
        required_entities=[],
        rules=["Triggers: ' عايز دكتور', 'اسأل دكتور', 'محتاج مساعدة من دكتور المادة او حد مختض'"],
        examples=[
            {"user": "أنا مش فاهم الجزء ده، عايز اسأل الدكتور", "json": '{"translated_text": "I do not understand this part, I want to ask the doctor", "intent": "ask_for_help", "confidence": 1.0, "entities": {"help_topic": null}}'},
            {"user": "ممكن تسألي الدكتور عن الداتا بيز؟", "json": '{"translated_text": "Can you ask the doctor about the database?", "intent": "ask_for_help", "confidence": 1.0, "entities": {"help_topic": "database"}}'}
        ]
    ),
    IntentDef(
        name="unknown",
        description="Out of scope.",
        entities={}, required_entities=[], rules=[],
        examples=[{"user": "عايز اكل بيتزا", "json": '{"translated_text": "I want to eat pizza", "intent": "unknown", "confidence": 1.0, "entities": {}}'}]
    )
]