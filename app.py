
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import hashlib

from llm import generate_answer

# Page configuration
st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Load embedding model
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# Title
st.title("📚 RAG PDF Chatbot")
st.write("Upload a PDF and ask questions using AI.")

# Sidebar
with st.sidebar:
    st.header("📄 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Process PDF
if uploaded_file:

    file_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    if st.session_state.get("file_hash") != file_hash:

        with st.spinner("Processing PDF..."):

            try:
                reader = PdfReader(uploaded_file)

                text = ""

                for page in reader.pages:
                    text += (page.extract_text() or "") + "\n"

                if not text.strip():
                    st.error("No readable text found!")
                    st.stop()

                # Text chunking
                chunk_size = 1000
                overlap = 200

                chunks = [
                    text[i:i + chunk_size]
                    for i in range(
                        0,
                        len(text),
                        chunk_size - overlap
                    )
                    if text[i:i + chunk_size].strip()
                ]

                # Generate embeddings
                embeddings = model.encode(chunks)

                embeddings = np.array(
                    embeddings
                ).astype("float32")

                # Create FAISS index
                index = faiss.IndexFlatL2(
                    embeddings.shape[1]
                )

                index.add(embeddings)

                # Save in session state
                st.session_state.index = index
                st.session_state.chunks = chunks
                st.session_state.extracted_text = text
                st.session_state.file_hash = file_hash
                st.session_state.messages = []

                st.success("PDF processed successfully!")

            except Exception as e:
                st.error(f"PDF processing failed: {e}")
                st.stop()

    st.success(f"Uploaded: {uploaded_file.name}")

    # PDF Preview
    with st.expander("View PDF extracted text"):
        st.text_area(
            "Extracted content",
            st.session_state.extracted_text,
            height=200
        )

    st.divider()

    # Chat Interface
    st.subheader("💬 Chat with your PDF")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User question
    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("AI is thinking..."):

                try:
                    # Question embedding
                    question_vector = model.encode(
                        [question]
                    )

                    question_vector = np.array(
                        question_vector
                    ).astype("float32")

                    # FAISS search
                    k = min(
                        3,
                        len(st.session_state.chunks)
                    )

                    distances, indices = (
                        st.session_state.index.search(
                            question_vector, k
                        )
                    )

                    # Retrieve context
                    context = ""

                    for i in indices[0]:
                        if i != -1:
                            context += (
                                st.session_state.chunks[i]
                                + "\n\n"
                            )

                    # Generate answer using Ollama
                    answer = generate_answer(
                        context,
                        question
                    )

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Answer generation failed: {e}")

else:
    st.info("👈 Upload a PDF to start chatting!")
