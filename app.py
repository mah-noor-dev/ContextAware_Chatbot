# app.py
import streamlit as st
from src.chatbot import build_or_load_vectorstore, answer_query, refresh_index

st.set_page_config(page_title="Context-Aware Chatbot (RAG)", page_icon="💬")
st.title("💬 Context-Aware Chatbot (RAG)")

if "vs" not in st.session_state:
    st.session_state.vs = build_or_load_vectorstore()
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Controls")
    if st.button("Rebuild Index"):
        st.session_state.vs = refresh_index()
        st.success("Index rebuilt from /data")

    st.markdown("**Add documents** (.pdf, .txt, .md) to the `data/` folder, then click **Rebuild Index**.")

user_msg = st.chat_input("Ask something from your knowledge base...")
if user_msg:
    st.session_state.history.append(("user", user_msg))
    with st.spinner("Thinking..."):
        ans = answer_query(st.session_state.vs, user_msg, st.session_state.history)
    st.session_state.history.append(("assistant", ans))

for role, msg in st.session_state.history:
    if role == "user":
        st.chat_message("user").markdown(msg)
    else:
        st.chat_message("assistant").markdown(msg)
