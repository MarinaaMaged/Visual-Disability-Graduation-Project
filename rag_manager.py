import os
import uuid
import chromadb
from chromadb.utils import embedding_functions
from chromadb.api.types import Metadata

# Initialize ChromaDB client (persistent storage)
CHROMA_DATA_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
chroma_client = chromadb.PersistentClient(path=CHROMA_DATA_PATH)

# Use a lightweight robust local model for embeddings
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# We use a single collection for document chunks
# In a real app, you might have one collection per user or per document type
collection_name = "document_chunks"
try:
    collection = chroma_client.get_or_create_collection(
        name=collection_name, 
        embedding_function=sentence_transformer_ef # type: ignore
    )
except Exception as e:
    print(f"Error initializing ChromaDB collection: {e}")
    collection = None

def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 300) -> list[str]:
    """
    Splits a large text into smaller chunks with overlap.
    """
    if not text:
        return []
        
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        
        # If we are not at the end of the text, try to find a natural break point (e.g., newline or period)
        if end < text_length:
            # Try to find the last newline within a reasonable range before the cutoff
            last_newline = text.rfind('\n', start + chunk_size - 200, end)
            if last_newline != -1:
                end = last_newline + 1
            else:
                # If no newline, try to find a period
                last_period = text.rfind('. ', start + chunk_size - 200, end)
                if last_period != -1:
                    end = last_period + 2
                    
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        # Move start forward, accounting for overlap
        start = end - overlap
        
    return chunks

def store_document(document_text: str, document_name: str = "uploaded_doc") -> int:
    """
    Chunks a document, creates embeddings, and stores them in Chroma.
    Returns the number of chunks stored.
    """
    if not collection:
        print("ChromaDB collection not initialized.")
        return 0
        
    print(f"[{document_name}] Chunking text (length: {len(document_text)} chars)...")
    chunks = chunk_text(document_text)
    
    if not chunks:
        return 0
        
    print(f"[{document_name}] Created {len(chunks)} chunks. Generating embeddings and storing in Vector DB...")
    
    # Generate unique IDs for each chunk
    ids = [f"{document_name}_{uuid.uuid4().hex[:8]}" for _ in chunks]
    
    # Metadata for filtering later if needed
    # metadatas = [{"source": document_name, "chunk_index": i} for i in range(len(chunks))]

    metadatas: list[Metadata] = [
    {"source": document_name, "chunk_index": int(i)}
    for i in range(len(chunks))
]
    # Add to Chroma (this automatically computes embeddings via the function we passed)
    collection.add(
        documents=chunks,
        metadatas=metadatas,
        ids=ids
    )
    
    # We clear the active document collection first to avoid mixing contexts in this simple implementation
    # A true setup would keep them and filter by metadata source, but we mimic the original app's "active document"
    # Actually, it's safer to just store them all and use the retrieval.
    
    print(f"[{document_name}] Successfully stored {len(chunks)} chunks in Vector DB.")
    return len(chunks)

def clear_database():
    """Wipes the current collection."""
    if collection:
        # Delete all documents by fetching their IDs
        res = collection.get()
        if res and 'ids' in res and len(res['ids']) > 0:
            collection.delete(ids=res['ids'])
            print(f"Cleared {len(res['ids'])} chunks from database.")

def retrieve_context(query: str, n_results: int = 3) -> str:
    """
    Retrieves the most semantically similar chunks to the query.
    Returns them as a single string to be injected into the LLM prompt.
    """
    if not collection:
        return "Vector Database not initialized."
        
    print(f"Searching Vector DB for: '{query}'...")
    
    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        if not results['documents'] or not results['documents'][0]:
            return "No relevant context found in the loaded documents."
            
        # Join the retrieved chunks
        retrieved_chunks = results['documents'][0]
        
        # We can format them nicely
        formatted_context = "\n\n--- [Retrieved Context Chunk] ---\n\n".join(retrieved_chunks)
        print(f"Retrieved {len(retrieved_chunks)} relevant chunks.")
        
        return formatted_context
        
    except Exception as e:
        print(f"Error during retrieval: {e}")
        return "Error retrieving context."