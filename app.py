import streamlit as st
import os
from rag_pipeline import process_pdf, ask_question

st.set_page_config(page_title="RAG PDF Chatbot", layout="wide")

st.title(" RAG PDF Chatbot (Groq)")

os.makedirs("data", exist_ok=True)
os.makedirs("vector_store", exist_ok=True)

# Upload PDF
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    file_path = f"data/{uploaded_file.name}"

    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("Processing PDF..."):
        process_pdf(file_path)

    st.success("PDF processed successfully!")

# Ask question
query = st.text_input("Ask a question")

if query:
    with st.spinner("Thinking..."):
        answer = ask_question(query)

    st.write("### Answer:")
    st.write(answer)