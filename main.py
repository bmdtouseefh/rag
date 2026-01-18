import requests
import io
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

# --- CONFIGURATION ---
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "llama3"
EMBED_MODEL = "nomic-embed-text"

app = FastAPI()

# Initialize ChromaDB
chroma_client = chromadb.Client(Settings(allow_reset=True))
collection = chroma_client.get_or_create_collection(name="rag_collection")

# --- SCHEMAS ---
class QueryInput(BaseModel):
    question: str

# --- HELPER FUNCTIONS ---
def get_embedding(text: str):
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text}
    )
    if response.status_code == 200:
        return response.json()["embedding"]
    raise HTTPException(status_code=500, detail="Ollama embedding error")

def call_ollama(prompt: str):
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={"model": LLM_MODEL, "prompt": prompt, "stream": False}
    )
    return response.json()["response"]

def extract_text_from_pdf(file_bytes):
    pdf = PdfReader(io.BytesIO(file_bytes))
    return " ".join([page.extract_text() for page in pdf.pages if page.extract_text()])

# --- ENDPOINTS ---
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    content = await file.read()
    
    # 1. Extract Text
    if file.filename.endswith(".pdf"):
        text = extract_text_from_pdf(content)
    else:
        text = content.decode("utf-8")

    # 2. Basic Chunking (Simple split by paragraphs)
    chunks = [c.strip() for c in text.split("\n\n") if len(c.strip()) > 50]
    
    # 3. Embed and Store
    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        collection.add(
            ids=[f"{file.filename}_{i}"],
            embeddings=[embedding],
            documents=[chunk],
            metadatas=[{"source": file.filename}]
        )
    
    return {"status": "indexed", "filename": file.filename, "chunks": len(chunks)}

@app.post("/query")
async def query_rag(input: QueryInput):
    # 1. Retrieve
    query_embedding = get_embedding(input.question)
    results = collection.query(query_embeddings=[query_embedding], n_results=3)
    
    context = "\n".join(results["documents"][0]) if results["documents"] else "No context found."
    
    # 2. Prompt
    rag_prompt = f"Context:\n{context}\n\nQuestion: {input.question}\nAnswer:"
    
    # 3. Generate
    answer = call_ollama(rag_prompt)
    
    return {
        "answer": answer,
        "sources": results["metadatas"][0]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)