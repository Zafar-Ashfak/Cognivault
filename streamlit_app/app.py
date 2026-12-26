"""Cognivault chat UI. Talks to the FastAPI backend (app/main.py)."""
import os
import uuid

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BACKEND_URL = (os.getenv("BACKEND_URL") or "http://localhost:8000").rstrip("/")

SUGGESTIONS = [
    "How do I schedule a CronJob in Kubernetes?",
    "How does pod autoscaling work?",
    "How can I monitor a running Job?",
    "Explain processing a parallel work queue",
]

st.set_page_config(page_title="Cognivault", page_icon="🗄️", layout="centered")

st.markdown(
    """
    <style>
    .block-container { max-width: 48rem; padding-bottom: 8rem; }
    .greeting { font-family: Georgia, serif; font-size: 2.2rem; text-align: center;
                margin: 18vh 0 1.5rem; }
    [data-testid="stChatMessage"] { background: transparent; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: rgba(47, 93, 98, .09); border-radius: 1rem; }
    [data-testid="stSidebar"] button { justify-content: flex-start; }
    </style>
    """,
    unsafe_allow_html=True,
)


def new_chat():
    chat_id = str(uuid.uuid4())  # also the backend thread_id (its memory key)
    st.session_state.chats[chat_id] = {"title": "New chat", "messages": []}
    st.session_state.active = chat_id


def open_new_chat():
    # Reuse the current chat if nothing has been asked in it yet
    if st.session_state.chats[st.session_state.active]["messages"]:
        new_chat()


def open_chat(chat_id):
    st.session_state.active = chat_id


def ask_backend(question, thread_id):
    try:
        r = requests.post(
            f"{BACKEND_URL}/query",
            json={"q": question, "thread_id": thread_id},
            timeout=180,
        )
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        error = f"Can't reach the backend at {BACKEND_URL}. Start it with `uv run uvicorn app.main:app --port 8000`."
    except requests.Timeout:
        error = "The backend took too long to answer. Try the question again."
    except (requests.RequestException, ValueError) as e:
        error = f"The request failed: {e}"
    return {"answer": error, "status": "error"}


def show_answer(msg):
    if msg.get("status") == "error":
        st.error(msg["content"])
        return
    st.markdown(msg["content"])
    if msg.get("steps"):
        with st.expander("How this was answered"):
            for step in msg["steps"]:
                st.text(step)
    if msg.get("sources"):
        with st.expander(f"Sources ({len(msg['sources'])})"):
            for i, source in enumerate(msg["sources"], 1):
                st.caption(f"Passage {i}")
                st.text(source.removeprefix("CONTENT : "))


if "chats" not in st.session_state:
    st.session_state.chats = {}
    new_chat()

with st.sidebar:
    st.title("Cognivault")
    st.button("New chat", icon=":material/add:", type="primary",
              width="stretch", on_click=open_new_chat)
    st.caption("Recent")
    for chat_id, item in reversed(st.session_state.chats.items()):
        if item["messages"]:
            st.button(item["title"], key=chat_id, width="stretch", type="tertiary",
                      on_click=open_chat, args=(chat_id,))

chat_id = st.session_state.active
chat = st.session_state.chats[chat_id]
typed = st.chat_input("Ask about Kubernetes, Intel hardware or networking")
picked = None
welcome = st.empty()

if not chat["messages"] and not typed:
    with welcome.container():
        st.markdown('<div class="greeting">What would you like to know?</div>',
                    unsafe_allow_html=True)
        cols = st.columns(2)
        for i, text in enumerate(SUGGESTIONS):
            if cols[i % 2].button(text, width="stretch"):
                picked = text

question = typed or picked

for msg in chat["messages"]:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            show_answer(msg)

if question:
    welcome.empty()
    if not chat["messages"]:
        chat["title"] = question[:36] + ("…" if len(question) > 36 else "")
    chat["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents…"):
            data = ask_backend(question, chat_id)
    chat["messages"].append({
        "role": "assistant",
        "content": data.get("answer") or "The backend returned an empty answer.",
        "status": data.get("status"),
        "steps": data.get("thought_process"),
        "sources": data.get("sources"),
    })
    st.rerun()
