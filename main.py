import requests
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import chromadb
from chromadb.config import Settings

# --- CONFIGURATION ---
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "qwen3:1.7b"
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

# --- ENDPOINTS ---
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    # 1. Validate File Type
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files are supported.")

    content = await file.read()
    
    # 2. Decode bytes to string
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File encoding not supported. Please use UTF-8.")

    # 3. Basic Chunking (Simple split by double newlines)
    chunks = [c.strip() for c in text.split("\n\n") if len(c.strip()) > 50]
    
    if not chunks:
        raise HTTPException(status_code=400, detail="File is empty or chunks are too small.")

    # 4. Embed and Store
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