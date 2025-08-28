# Task 4: Context-Aware Chatbot (LangChain / RAG)

Minimal, production-ish RAG chatbot.

## Features
- Load `.pdf/.txt/.md` from `data/`
- Build FAISS index (HuggingFace MiniLM embeddings)
- Chat with context (OpenAI, Ollama, or tiny HF fallback)

## Quickstart
```bash
pip install -r requirements.txt  # or install packages listed below
export OPENAI_API_KEY=...        # optional
# or run Ollama locally and ensure OLLAMA_HOST is set

streamlit run app.py
