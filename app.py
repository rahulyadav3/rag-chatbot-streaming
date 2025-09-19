import streamlit as st
from datetime import datetime
from src.chatbot import get_chatbot
import time


# APP CONFIG
st.set_page_config(page_title="My Chatbot", page_icon="🤖", layout="wide")

# SESSION STATE INIT
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# INIT CHATBOT (ek hi baar banega)
if "chatbot" not in st.session_state:
    with st.spinner("🔄 Initializing chatbot..."):
        st.session_state["chatbot"] = get_chatbot()

# SIDEBAR INFO
with st.sidebar:
    st.title("⚙️ Settings")
    st.write("**Current Model:** Gemini 1.5 Flash")
    st.write(f"**Indexed Documents:** {len(st.session_state['messages'])}")
    if st.button("🔄 Reset Chat"):
        st.session_state["messages"] = []
        st.rerun()

# HEADER
st.markdown("<h1 style='text-align: center;'>🤖 My Chatbot</h1>", unsafe_allow_html=True)

# ✅ SHOW OLD CHAT HISTORY (pehle se hi save hai)
for role, content, chat_time in st.session_state["messages"]:
    if role == "user":
        st.chat_message("user").markdown(f"**You:** {content} _(at {chat_time})_")
    else:
        st.chat_message("assistant").markdown(f"**Bot:** {content} _(at {chat_time})_")

# USER INPUT
query = st.chat_input("Type your message...")

if query:
    # USER MESSAGE SHOW + SAVE
    st.chat_message("user").markdown(f"**You:** {query} _(at {datetime.now().strftime('%H:%M:%S')})_")
    st.session_state["messages"].append(("user", query, datetime.now().strftime("%H:%M:%S")))

    # BOT RESPONSE STREAMING
    qa = st.session_state["chatbot"]
    with st.spinner("🤖 Thinking..."):
        result = qa({"question": query})
        response_text = result["answer"]

    # STREAMING DISPLAY (word by word)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        streamed_text = ""
        for chunk in response_text.split():
            streamed_text += chunk + " "
            placeholder.markdown(f"**Bot:** {streamed_text.strip()}")
            time.sleep(0.05)

    # ✅ SAVE BOT RESPONSE AFTER STREAMING
    st.session_state["messages"].append(("bot", response_text, datetime.now().strftime("%H:%M:%S")))
