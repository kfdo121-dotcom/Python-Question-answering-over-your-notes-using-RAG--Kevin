"""PDF reading, chunking, search and answering."""
from functools import lru_cache

import numpy as np
import requests
from pypdf import PdfReader

OLLAMA_URL = "http://localhost:11434/api/generate"
NOT_FOUND = "Not found in the notes."


def read_pdf(file, name):
    """Return a list of (file name, page number, text). `file` is a path or file object."""
    pages = []
    for number, page in enumerate(PdfReader(file).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append((name, number, text))
    return pages


def chunk_pages(pages, size=180, overlap=30):
    """Split pages into overlapping chunks of about `size` words."""
    chunks = []
    for name, number, text in pages:
        words = text.split()
        for start in range(0, len(words), size - overlap):
            chunks.append({"file": name, "page": number,
                           "text": " ".join(words[start:start + size])})
            if start + size >= len(words):
                break
    return chunks


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts):
    return np.asarray(_model().encode(texts, normalize_embeddings=True))


def search(question, chunks, vectors, k=4, embed_fn=embed):
    """Return the k chunks closest in meaning to the question."""
    scores = vectors @ embed_fn([question])[0]
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]


def build_prompt(question, hits):
    context = "\n\n".join(f"[{h['file']}, page {h['page']}]\n{h['text']}" for h in hits)
    return (
        "Answer the question using only the notes below. "
        "Cite the file and page for each fact. "
        f"If the notes do not contain the answer, reply exactly: {NOT_FOUND}\n\n"
        f"NOTES:\n{context}\n\nQUESTION: {question}\nANSWER:"
    )


def answer(question, hits, model="llama3.2"):
    reply = requests.post(
        OLLAMA_URL,
        json={"model": model, "prompt": build_prompt(question, hits), "stream": False},
        timeout=300,
    )
    reply.raise_for_status()
    return reply.json()["response"].strip()
