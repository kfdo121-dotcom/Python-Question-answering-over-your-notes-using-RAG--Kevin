import requests
import streamlit as st

import rag

st.set_page_config(page_title="Ask your notes")
st.title("Ask your notes")

model = st.sidebar.text_input("Ollama model", "llama3.2")
files = st.sidebar.file_uploader("Add PDF notes", type="pdf", accept_multiple_files=True)


@st.cache_data(show_spinner="Reading your notes...")
def index(uploads):
    import io
    pages = []
    for name, data in uploads:
        pages += rag.read_pdf(io.BytesIO(data), name)
    chunks = rag.chunk_pages(pages)
    vectors = rag.embed([c["text"] for c in chunks]) if chunks else None
    return chunks, vectors


if not files:
    st.info("Add one or more PDFs in the sidebar to start.")
    st.stop()

try:
    chunks, vectors = index([(f.name, f.getvalue()) for f in files])
except Exception as error:
    st.error(f"Could not read the notes: {error}")
    st.stop()

if not chunks:
    st.warning("No text found. Scanned PDFs need OCR first.")
    st.stop()

question = st.chat_input("Ask a question about your notes")
if question:
    st.chat_message("user").write(question)
    hits = rag.search(question, chunks, vectors)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                st.write(rag.answer(question, hits, model))
        except requests.RequestException as error:
            st.error(f"Ollama did not answer. Check it is running and the model is pulled. ({error})")
    with st.expander("Passages used"):
        for hit in hits:
            st.markdown(f"**{hit['file']}, page {hit['page']}**")
            st.text(hit["text"])
