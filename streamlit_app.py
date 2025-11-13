# streamlit_app.py
import streamlit as st
import requests

# URL of your FastAPI backend
API_URL = "http://127.0.0.1:8000/query"

st.set_page_config(page_title="Healthcare Regulation Vault", page_icon="💊")

st.title("Healthcare Regulation Vault 💊")
st.markdown(
    "Ask questions about HIPAA regulations. The system uses hybrid retrieval (FAISS + BM25) "
    "and an LLM to provide context-aware answers."
)

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = "default"
if "messages" not in st.session_state:
    st.session_state.messages = []

# Chat input
if prompt := st.chat_input("Ask a HIPAA question..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Call FastAPI /query
    try:
        response = requests.post(
            API_URL,
            json={"session_id": st.session_state.session_id, "input": prompt}
        )
        response.raise_for_status()
        data = response.json()
        answer = data.get("answer", "No answer returned.")
    except Exception as e:
        answer = f"Error contacting API: {e}"

    # Add assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})

# Display all chat messages
for message in st.session_state.messages:
    if message["role"] == "user":
        st.chat_message("user").write(message["content"])
    else:
        st.chat_message("assistant").write(message["content"])
