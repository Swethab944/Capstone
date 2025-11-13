# pro_fixed.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
import os, shutil, json, redis
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline

llm_pipe = pipeline("text2text-generation", model="google/flan-t5-small")
app = FastAPI(title="Healthcare Regulation Vault (fixed)", version="0.1.0")

# storage
UPLOADED_DIR = "uploaded_pdfs"
os.makedirs(UPLOADED_DIR, exist_ok=True)
VECTOR_STORE_DIR = "faiss_index"

# Redis (session memory) - you already used redis earlier
r = redis.Redis(host="localhost", port=6379, db=0)

# in-memory refs (will be populated after ingest)
VECTOR_STORE = None
BM25_RETRIEVER = None

# request model
class QueryRequest(BaseModel):
    session_id: str = "default"
    input: str

# ---------------------------
# Helper: manual hybrid search
# ---------------------------
def hybrid_search(query: str, faiss_store: FAISS, bm25_retriever: BM25Retriever, top_k=5):
    """Return combined unique documents (highest relevance first)."""
    faiss_docs = []
    if faiss_store is not None:
        try:
            faiss_docs = faiss_store.similarity_search(query, k=top_k)
        except Exception:
            # fallback to as_retriever if similarity_search signature differs
            try:
                faiss_docs = faiss_store.as_retriever().get_relevant_documents(query)
            except Exception:
                faiss_docs = []
    bm25_docs = []
    if bm25_retriever is not None:
        try:
            bm25_docs = bm25_retriever.get_relevant_documents(query)
        except Exception:
            bm25_docs = []

    # combine while preserving order and uniqueness by content
    seen = set()
    combined = []
    for d in (faiss_docs + bm25_docs):
        key = d.page_content.strip()[:400]  # short fingerprint
        if key not in seen:
            seen.add(key)
            combined.append(d)
        if len(combined) >= top_k:
            break
    return combined

# ---------------------------
# Ingest endpoint (builds index)
# ---------------------------
@app.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):
    global VECTOR_STORE, BM25_RETRIEVER
    try:
        file_path = os.path.join(UPLOADED_DIR, file.filename)
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Load document pages
        loader = PyPDFLoader(file_path)
        pages = loader.load()  # list of Document objects

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
        chunks = splitter.split_documents(pages)

        # Create embeddings and FAISS
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        VECTOR_STORE = FAISS.from_documents(chunks, embeddings)

        # BM25 on raw chunk texts
        BM25_RETRIEVER = BM25Retriever.from_documents(chunks)
        BM25_RETRIEVER.k = 5

        # Save vector index locally
        VECTOR_STORE.save_local(VECTOR_STORE_DIR)

        return {"message": f"PDF uploaded and indexed ({len(pages)} pages, {len(chunks)} chunks)"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---------------------------
# Query endpoint (manual pipeline)
# ---------------------------
@app.post("/query")
async def query(request: QueryRequest):
    global VECTOR_STORE, BM25_RETRIEVER, llm_pipe

    # --- Existing code for loading FAISS/BM25 ---
    if VECTOR_STORE is None:
        if os.path.exists(VECTOR_STORE_DIR):
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            try:
                VECTOR_STORE = FAISS.load_local(VECTOR_STORE_DIR, embeddings)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to load FAISS index: {e}")
        else:
            raise HTTPException(status_code=400, detail="No index found — upload a PDF via /ingest first.")

    if BM25_RETRIEVER is None:
        try:
            docs = VECTOR_STORE._dict_store.get_all_documents() if hasattr(VECTOR_STORE, "_dict_store") else None
            if docs:
                BM25_RETRIEVER = BM25Retriever.from_documents(docs)
                BM25_RETRIEVER.k = 5
        except Exception:
            BM25_RETRIEVER = None

    # Load session memory
    session_id = request.session_id
    mem_json = r.get(session_id)
    memory = json.loads(mem_json) if mem_json else {}

    # --- Hybrid retrieval ---
    docs = hybrid_search(request.input, VECTOR_STORE, BM25_RETRIEVER, top_k=5)

    # --- Build context text for LLM ---
    context_text = "\n\n".join([d.page_content.strip()[:1000] for d in docs])  # max 1000 chars per chunk

    # --- LLM prompt ---
    llm_prompt = f"""
    You are a helpful assistant for HIPAA regulations. 
    Based on the following context from documents, answer the question clearly and concisely.

    CONTEXT:
    {context_text}

    QUESTION:
    {request.input}
    """

    # --- Generate LLM answer ---
    try:
        llm_result = llm_pipe(llm_prompt, max_length=300, do_sample=False)
        llm_answer = llm_result[0]["generated_text"]
    except Exception as e:
        llm_answer = f"LLM generation failed: {e}"

    # --- Update memory heuristics ---
    if "privacy" in request.input.lower():
        memory["privacy_focus"] = True
    r.set(session_id, json.dumps(memory))

    # --- Return combined response ---
    return {
        "answer": llm_answer,
        "memory": memory,
        "retrieved": [
            {"rank": i+1, "snippet": d.page_content.strip()[:800], "metadata": getattr(d, "metadata", {})}
            for i, d in enumerate(docs)
        ]
    }
