import gradio as gr
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load documents
with open("documents.txt", "r", encoding="utf-8") as file:
    documents = file.readlines()

documents = [doc.strip() for doc in documents]

# Generate embeddings
document_embeddings = model.encode(documents)

# Convert to numpy array
embedding_matrix = np.array(document_embeddings).astype("float32")

# Create FAISS index
dimension = embedding_matrix.shape[1]
index = faiss.IndexFlatL2(dimension)

# Add embeddings to vector DB
index.add(embedding_matrix)

# Search function
def semantic_search(query):

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    k = 3

    distances, indices = index.search(query_embedding, k)

    results = []

    for idx in indices[0]:
        results.append(documents[idx])

    return "\n\n".join(results)

# Gradio UI
interface = gr.Interface(
    fn=semantic_search,
    inputs=gr.Textbox(
        lines=2,
        placeholder="Enter your search query..."
    ),
    outputs="text",
    title="🔍 Semantic Similarity Search",
    description="Search semantically similar documents using Hugging Face embeddings and FAISS vector database."
)

interface.launch(share=True)