import os
import sys
import traceback

import streamlit as st

from src.config import ALLOWED_EXTENSIONS, MAX_FILE_MB, MAX_FILES, MAX_QUESTIONS_PER_SESSION
from src.embedding_generator import load_model
from src.ingest import build_knowledge_base
from src.llm import (
    EMPTY_ANSWER_MESSAGE,
    NOT_COVERED_MESSAGE,
    build_messages,
    cited_chunks,
    friendly_error,
    get_client,
    stream_answer,
)
from src.retrieval import retrieve
from src.session import (
    DailyCounter,
    UploadState,
    can_ask,
    history_pairs,
    log_query,
    previous_question,
    sync_uploads,
)

FILE_TYPES = [extension.lstrip(".") for extension in ALLOWED_EXTENSIONS]
TYPE_LIST = ", ".join(ALLOWED_EXTENSIONS)
LIMIT_REACHED_MESSAGE = "The question limit for this demo has been reached. Please try again later."

API_KEY_NAME = "OPENROUTER_API_KEY"

st.set_page_config(page_title="PolicyScout", page_icon="📚", layout="wide")


def export_api_key_from_secrets() -> None:
    # Streamlit Cloud stores the key in st.secrets; src.llm reads it from the environment.
    if os.getenv(API_KEY_NAME):
        return
    try:
        value = st.secrets.get(API_KEY_NAME)
    except FileNotFoundError:
        return
    if value:
        os.environ[API_KEY_NAME] = str(value)


export_api_key_from_secrets()


@st.cache_resource(show_spinner="Loading the embedding model...")
def embedding_model():
    return load_model()


@st.cache_resource
def daily_counter() -> DailyCounter:
    return DailyCounter()


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("questions_asked", 0)
    st.session_state.setdefault("kb", None)
    st.session_state.setdefault("upload", UploadState())


def build_with_spinner(files):
    with st.spinner("Reading and indexing your documents..."):
        return build_knowledge_base(files, embedding_model())


def sync_knowledge_base(uploads) -> None:
    files = [(upload.name, upload.getvalue()) for upload in uploads or []]
    previous = st.session_state.upload
    st.session_state.upload = sync_uploads(files, previous, build_with_spinner)
    if st.session_state.upload.knowledge_base is not previous.knowledge_base:
        st.session_state.messages = []
    st.session_state.kb = st.session_state.upload.knowledge_base
    if st.session_state.upload.error:
        st.error(st.session_state.upload.error)


def show_sources(sources) -> None:
    if not sources:
        return
    with st.expander("View sources"):
        for number, source in enumerate(sources, start=1):
            label = " > ".join(part for part in (source["document_name"], source["section"]) if part)
            st.markdown(f"**{number}. {label}**  \nrelevance {source['similarity_score']:.2f}")


def answer(question: str) -> dict:
    previous = previous_question(st.session_state.messages)
    history = history_pairs(st.session_state.messages)
    chunks = retrieve(question, previous, st.session_state.kb, embedding_model())
    if not chunks:
        st.markdown(NOT_COVERED_MESSAGE)
        return {"role": "assistant", "content": NOT_COVERED_MESSAGE, "sources": []}

    text = st.write_stream(stream_answer(get_client(), build_messages(question, chunks, history)))
    text = text if isinstance(text, str) and text.strip() else EMPTY_ANSWER_MESSAGE
    if text == EMPTY_ANSWER_MESSAGE:
        st.markdown(text)
    st.session_state.questions_asked += 1
    daily_counter().increment()
    sources = cited_chunks(text, chunks)
    show_sources(sources)
    log_query(question, chunks, text)
    return {"role": "assistant", "content": text, "sources": sources}


def handle_question(question: str) -> None:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            reply = answer(question)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            message = friendly_error(error)
            st.error(message)
            reply = {"role": "assistant", "content": message, "sources": []}
    st.session_state.messages += [{"role": "user", "content": question}, reply]


init_state()

with st.sidebar:
    st.title("PolicyScout")
    uploads = st.file_uploader(
        f"Upload up to {MAX_FILES} documents ({TYPE_LIST}, max {MAX_FILE_MB} MB each)",
        type=FILE_TYPES,
        accept_multiple_files=True,
    )
    sync_knowledge_base(uploads)
    if st.session_state.kb is not None:
        documents = {chunk["document_name"] for chunk in st.session_state.kb.chunks}
        st.success(f"{len(st.session_state.kb.chunks)} sections indexed from {len(documents)} document(s).")
    remaining = max(MAX_QUESTIONS_PER_SESSION - st.session_state.questions_asked, 0)
    st.caption(f"Questions left in this session: {remaining}")
    if st.button("Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.caption("Uploaded files are processed in memory and never stored.")

st.title("Ask your policy documents")
st.caption("Answers come only from the documents you upload, with the sources they cite.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

allowed = can_ask(st.session_state.questions_asked, daily_counter())
if st.session_state.kb is None:
    st.info(f"Upload one or more {TYPE_LIST} files to start.")
elif not allowed:
    st.warning(LIMIT_REACHED_MESSAGE)

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=st.session_state.kb is None or not allowed,
)
if question:
    handle_question(question)
