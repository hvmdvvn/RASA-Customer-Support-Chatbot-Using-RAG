from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
from groq import Groq

app = FastAPI()

try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    print("Error loading SentenceTransformer model:", e)

try:
    rag_path = os.path.join(os.path.dirname(__file__), "RAG")
    index = faiss.read_index(os.path.join(rag_path, "knowledge.index"))
    with open(os.path.join(rag_path, "docs.pkl"), "rb") as f:
        docs = pickle.load(f)
except Exception as e:
    print("Error loading FAISS index or docs:", e)

api_key = "***REMOVED***7uooWoGaG3VmQZXyfFreWGdyb3FYLAY2f2KJFu2IZeIV2E59uWMo"

client = Groq(api_key=api_key) if api_key else None

class QueryRequest(BaseModel):
    query: str

@app.post("/rag_query")
def rag_query(request: QueryRequest):
    if client is None:
        raise HTTPException(status_code=500, detail="Groq client not configured properly")

    user_query = request.query
    print("Received query:", user_query)

    try:
        query_emb = model.encode([user_query])
    except Exception as e:
        print("Error encoding query:", e)
        raise HTTPException(status_code=500, detail="Error encoding query")

    try:
        D, I = index.search(query_emb, k=2)
        retrieved_docs = [docs[i] for i in I[0]]
    except Exception as e:
        print("Error searching FAISS index:", e)
        raise HTTPException(status_code=500, detail="Error retrieving documents")

    prompt = f"""
    Use the following context to answer the question.
    Context:
    {retrieved_docs}

    Question: {user_query}
    """

    print("Prompt for Groq:\n", prompt)

    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
        )
        answer = chat_completion.choices[0].message.content.strip()
    except Exception as e:
        print("Groq API error:", e)
        raise HTTPException(status_code=500, detail=f"Groq API error: {str(e)}")

    print("Answer from Groq:", answer)
    return {"answer": answer}
