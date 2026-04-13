import streamlit as st
import os
import time
from rag_chain import setup_rag_chain

# --- Page Configuration ---
st.set_page_config(page_title="Local RAG Assistant", page_icon="🗄️", layout="centered")

# --- Initialize Session State ---
# This ensures the AI brain doesn't reboot every time you type a letter
if "chain" not in st.session_state:
    try:
        st.session_state.chain = setup_rag_chain()
        st.session_state.db_connected = True
    except Exception as e:
        st.session_state.db_connected = False
        st.session_state.error_msg = str(e)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your local, privacy-first AI. Ask me anything about your documents."}
    ]

# --- Custom CSS ---
st.markdown("""
<style>
    .stChatMessage {
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
    .status-badge {
        background-color: #e6fced;
        color: #0b7a39;
        padding: 5px 10px;
        border-radius: 15px;
        font-weight: bold;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.title("🗄️ RAG Settings")
    st.markdown("This AI runs **100% locally**. No data is sent to OpenAI or Google.")
    
    st.divider()
    
    if st.session_state.db_connected:
        st.markdown('<span class="status-badge">✅ Vector DB Connected</span>', unsafe_allow_html=True)
        st.markdown('<br><span class="status-badge">✅ LM Studio Linked</span>', unsafe_allow_html=True)
    else:
        st.error(f"Connection Error: {st.session_state.error_msg}")
        st.markdown("⚠️ Ensure `LM Studio` local server is running on port 1234.")

    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = [
            {"role": "assistant", "content": "History cleared. How can I help you?"}
        ]
        st.rerun()

# --- Main Chat Interface ---
st.title("Private Document Assistant")

# 1. Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 2. Chat Input Box
if prompt := st.chat_input("Ask a question about your PDFs..."):
    # Immediately show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 3. Generate and Show AI Response
    with st.chat_message("assistant"):
        if not st.session_state.db_connected:
            st.error("Cannot generate response. AI Backend is disconnected.")
        else:
            with st.spinner("Searching documents & thinking..."):
                try:
                    # Invoke the RAG chain
                    response = st.session_state.chain.invoke({"input": prompt})
                    answer = response["answer"]
                    
                    # Display the answer
                    st.markdown(answer)
                    
                    # Save to history
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error("Failed to connect to LM Studio. Please check the local server.")