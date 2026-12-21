# Ask your notes

Upload PDF notes, ask a question, get an answer with file and page citations.
It runs on your own computer. The first run downloads the models, so it needs internet.

## Setup
1. Install Python 3.10 or newer.
2. Install Ollama (https://ollama.com), then run: `ollama pull llama3.2`
3. In this folder:

       python -m venv .venv
       source .venv/bin/activate      # Windows: .venv\Scripts\activate
       pip install -r requirements.txt
       streamlit run app.py

## Tests
    pip install pytest
    pytest

## Limits
- Scanned (image only) PDFs are not supported; they need OCR first.
- The model can still be wrong, so check the passages shown under each answer.
- The search model works best with English notes.
- Chat history is not used: ask each question in full.

## Evaluate it
Write 20 questions with known answers and pages, then record how many it gets right.
