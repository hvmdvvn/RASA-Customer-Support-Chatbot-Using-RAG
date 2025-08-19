from sentence_transformers import SentenceTransformer
import faiss
import pickle

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load knowledge base file
with open("knowledge_base.txt", "r", encoding="utf-8") as f:
    # Split by double newlines to keep each chunk as one doc
    docs = [line.strip() for line in f.read().split("\n") if line.strip()]

# Create embeddings
embeddings = model.encode(docs)

# Store in FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Save FAISS index
faiss.write_index(index, "knowledge.index")

# Save docs for retrieval mapping
with open("docs.pkl", "wb") as f:
    pickle.dump(docs, f)

print(f"Indexed {len(docs)} knowledge base entries.")
