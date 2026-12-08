"""A chatbot web page for the HR assistant, built with Streamlit. Optional: the graded code is assistant/, not this.

    py -m pip install --user -r requirements-ui.txt
    py -m streamlit run app.py              # opens http://localhost:8501 in your browser

The main screen is a chat. Replies come from assistant/chat.py: friendly, fuller (related points from the same
section), and worded a little differently each time, with every fact still copied from the handbook. The sidebar
holds the HR report: questions the handbook can't answer yet, and attack
attempts. Every question is saved to the same question log as ask.py (data/questions.db).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("QUERY_LOG_PATH", str(ROOT / "data" / "questions.db"))

import streamlit as st  # noqa: E402  (imported after the log path is set)

from assistant import query_log  # noqa: E402
from assistant.chat import chat_reply  # noqa: E402
from assistant.qa import handbook_path  # noqa: E402

GREETING = ("Hi! I'm the HR assistant. Ask me about leave, work from home, travel, expenses, notice period or any "
            "other policy. I answer only from the company handbook and tell you which section the answer is from.")
SUGGESTIONS = [
    "How many earned leaves do I get in a year?",
    "How many sick leaves do I get and when do I need a medical certificate?",
    "How many WFH days per week?",
    "Does the company pay for my gym membership?",
]

st.set_page_config(page_title="HR assistant", page_icon=":material/support_agent:", layout="centered")

if not handbook_path().exists():
    st.error("No handbook yet. Run  py data/generate.py --me <your email>  first, then reload this page.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING, "section": "", "greeting": True}]


def source_line(message: dict) -> None:
    """The small line under an answer: where it came from, or that HR should be asked."""
    if message.get("greeting"):
        return
    if message["section"]:
        st.caption(f":material/menu_book: Source: section {message['section']}")
    else:
        st.caption(":material/support_agent: Not in the handbook, so I didn't guess.")


def typed_out(text: str):
    """Show the reply a few characters at a time, like a chatbot typing (line breaks and lists are kept)."""
    for i in range(0, len(text), 4):
        yield text[i:i + 4]
        time.sleep(0.01)


# --- sidebar: the HR report --------------------------------------------------------------------------------------
with st.sidebar:
    st.header("HR report")
    st.caption("Questions are saved so HR can see what the handbook is missing. "
               "Emails and phone numbers are masked.")
    log = query_log.log_path()
    if log is None or not log.exists():
        st.write("No questions yet.")
    else:
        st.subheader("Not answered yet")
        missing = query_log.unanswered(log)
        if missing:
            for question, n in missing:
                st.write(f"{n}× {question}")
        else:
            st.write("None so far.")
        st.subheader("Attack attempts")
        attacks = query_log.flagged_counts(log)
        if attacks:
            for kind, n in attacks:
                st.write(f"{n}× {kind.replace('_', ' ')}")
        else:
            st.write("None so far.")
    st.divider()
    if st.button("New chat", icon=":material/refresh:", use_container_width=True):
        del st.session_state.messages
        st.rerun()

# --- the chat ----------------------------------------------------------------------------------------------------
st.title("HR assistant")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            source_line(message)

suggested = None
if len(st.session_state.messages) == 1:
    st.caption("Try asking:")
    columns = st.columns(2)
    for i, suggestion in enumerate(SUGGESTIONS):
        if columns[i % 2].button(suggestion, key=f"suggestion-{i}", use_container_width=True):
            suggested = suggestion

question = st.chat_input("Ask an HR question...") or suggested
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    result = chat_reply(question)
    reply = {"role": "assistant", "content": result["text"], "section": result["section"] or ""}
    with st.chat_message("assistant"):
        st.write_stream(typed_out(reply["content"]))
        source_line(reply)
    st.session_state.messages.append(reply)
    st.rerun()   # refresh the sidebar report and hide the suggestions
