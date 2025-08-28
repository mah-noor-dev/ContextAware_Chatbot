# src/chatbot.py
import os
from typing import List, Optional

# LangChain Community packages
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings

# Core LangChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# LLM options
USE_OPENAI = os.getenv("OPENAI_API_KEY") is not None
USE_OLLAMA = os.getenv("OLLAMA_HOST") is not None  # if running local ollama

if USE_OPENAI:
    from langchain_openai import ChatOpenAI
elif USE_OLLAMA:
    from langchain_community.llms import Ollama
else:
    # Fallback: a tiny local model via transformers (basic) for demo
    from transformers import pipeline
    _hf_pipe = pipeline("text-generation", model="sshleifer/tiny-gpt2")

INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "faiss_index")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

def _read_docs() -> List[Document]:
    docs: List[Document] = []
    # Load .txt/.md
    if os.path.isdir(DATA_DIR):
        loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader, show_progress=True)
        docs.extend(loader.load())
        loader_md = DirectoryLoader(DATA_DIR, glob="**/*.md", loader_cls=TextLoader, show_progress=True)
        docs.extend(loader_md.load())
        # Load PDFs
        pdf_loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True)
        docs.extend(pdf_loader.load())
    return docs

def build_or_load_vectorstore(embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> FAISS:
    os.makedirs(os.path.dirname(INDEX_DIR), exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    if os.path.exists(INDEX_DIR):
        return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

    docs = _read_docs()
    if not docs:
        # Create a tiny placeholder doc so app still runs
        docs = [Document(page_content="This knowledge base is currently empty. Add PDFs or TXT in /data.")]
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(INDEX_DIR)
    return vs

def _get_llm():
    if USE_OPENAI:
        # cheap, fast model; change to gpt-4o-mini if you like
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    if USE_OLLAMA:
        return Ollama(model="llama3:instruct")
    # transformers fallback
    return None

def answer_query(vs: FAISS, query: str, chat_history: Optional[List[List[str]]] = None) -> str:
    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    docs = retriever.get_relevant_documents(query)

    context = "\n\n".join([f"Source {i+1}:\n{d.page_content[:1200]}" for i, d in enumerate(docs)])
    system_prompt = (
        "You are a helpful, concise assistant. Use the provided context to answer. "
        "If the answer isn't in the context, say you don't know briefly."
    )
    user_prompt = f"Context:\n{context}\n\nUser question: {query}\nAnswer:"

    llm = _get_llm()
    if llm is None:
        # basic local generation fallback
        text = _hf_pipe(system_prompt + "\n" + user_prompt, max_new_tokens=120)[0]["generated_text"]
        return text[-600:]

    if USE_OPENAI:
        resp = llm.invoke([{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}])
        return resp.content

    if USE_OLLAMA:
        prompt = system_prompt + "\n" + user_prompt
        return llm(prompt)

def refresh_index():
    """Force rebuild the FAISS index (e.g., after adding docs)."""
    if os.path.exists(INDEX_DIR):
        # remove old index
        for f in os.listdir(INDEX_DIR):
            try:
                os.remove(os.path.join(INDEX_DIR, f))
            except:
                pass
        try:
            os.rmdir(INDEX_DIR)
        except:
            pass
    return build_or_load_vectorstore()
