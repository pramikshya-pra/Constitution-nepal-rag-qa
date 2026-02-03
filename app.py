
import streamlit as st
import google.generativeai as genai
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
from pypdf import PdfReader


from dotenv import load_dotenv
load_dotenv()

import os




# Config =========================================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MODEL_NAME = "gemini-2.5-flash"
DATA_PATH = "Constitution of Nepal.pdf"

# Initialize Gemini ========================================

genai.configure(api_key=GOOGLE_API_KEY)
llm = genai.GenerativeModel(MODEL_NAME)


# Load Embedding Model =================================

embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Load & Chunk Constitution Document ======================================

def load_documents(file_path, chunk_size=700):
    path = Path(file_path)
    text = ""

    if path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")

    elif path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    else:
        raise ValueError("Unsupported file format")

    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

docs = load_documents(DATA_PATH)

# --- Create Embeddings  & FASSI index---

def create_faiss_index(docs):
    embeddings = embedder.encode(docs)  # --- Create Embeddings ---
    dimension = embeddings.shape[1]


    index = faiss.IndexFlatL2(dimension) ## --- Create FAISS Index ---
    index.add(np.array(embeddings))

    return index

# --- Retriever Function ---

def retrieve(query, k=4):
    q_emb = embedder.encode([query])
    _, indices = index.search(np.array(q_emb),k)
    return [docs[i] for i in indices[0]]


# --- RAG Prompt Builder ---

def rag_prompt(query, context):
                return f"""
            You are a legal assistant for the Constitution of Nepal.
            Answer the question STRICTLY using ONLY the context below.
            Do not use outside knowledge.

            If the answer is not found in the context, reply:
            "The Constitution of Nepal does not explicitly specify this."

            Context:
            {context}

            Question:
            {query}

Answer:
"""

# ================= STREAMLIT UI =================

st.set_page_config(page_title="Constitution of Nepal - Gemini RAG")
st.title(" Constitution of Nepal - RAG Q/A System")
st.write("Ask questions strictly based on the Constitution of Nepal.")

uploaded_file = st.file_uploader(
    "Upload Constitution of Nepal (PDF or TXT)",
    type=["pdf", "txt"]
)

if uploaded_file:
    # Save file temporarily
    file_path = Path(uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load resume
    
        docs = load_documents(file_path)
        index = create_faiss_index(docs)

    st.success("Constitution od Nepal PDF file loaded successfully!")

query = st.chat_input("Ask a constitutional question...")

if query:
    with st.spinner("Retrieving relevant constitutional provisions..."):
        retrieved_docs = retrieve(query)
        context = "\n\n".join(retrieved_docs)
        prompt = rag_prompt(query, context)
        response = llm.generate_content(prompt)

    st.chat_message("user").markdown(query)
    st.chat_message("assistant").markdown(response.text)








#GOOGLE_API_KEY = "AIzaSyD5aMjz8EgxCLOSjfP3OQW5oI0SANMSDwE"
















   





