import streamlit as st
from pypdf import PdfReader

st.title("📚 RAG PDF Chatbot")

st.write("Upload a PDF and ask questions from it.")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    st.success("PDF uploaded successfully!")

    st.subheader("PDF Content Preview")

    st.text_area("Extracted Text", text, height=300)