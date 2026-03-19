import os
import pathlib
import re
import sys
from datetime import datetime
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.cache import CacheManager
from src.document_loader import load_documents
from src.gemini_client import GeminiClient
from src.vector_store import VectorStore

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
VECTOR_INDEX_PATH = os.getenv("VECTOR_INDEX_PATH", "data/vector.index")
SESSION_TTL = int(os.getenv("SESSION_TTL_SECONDS", "86400"))
TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-pro")

st.set_page_config(page_title="Advanced Research Chatbot", layout="wide")

cache_manager = CacheManager(url=REDIS_URL, ttl_seconds=SESSION_TTL)
vector_store = VectorStore(index_path=VECTOR_INDEX_PATH)

if not cache_manager.is_available:
    st.warning(
        "Redis is unreachable - history and caching are disabled until the service is running. "
        f"Error: {cache_manager.error}"
    )

gemini = (
    GeminiClient(api_key=API_KEY, model=TEXT_MODEL, vision_model=VISION_MODEL)
    if API_KEY
    else None
)

if "session_label" not in st.session_state:
    st.session_state["session_label"] = ""

if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid4())

if "indexed_signature" not in st.session_state:
    st.session_state["indexed_signature"] = None

if "uploaded_image_inputs" not in st.session_state:
    st.session_state["uploaded_image_inputs"] = []


def _history_panel(session_id: str):
    if not cache_manager.is_available:
        st.info("Redis cache is unavailable, so history is not persisted.")
        return

    history = cache_manager.fetch_history(session_id)
    if history:
        with st.expander("Conversation history", expanded=True):
            for entry in history:
                role = entry.get("role", "user")
                message = entry.get("message", "")
                st.write(f"**{role.title()}**: {message}")


def _build_context(results: list[dict]) -> str:
    lines = []
    for idx, result in enumerate(results, start=1):
        text = result["text"].strip().replace("\n", " ")
        snippet = text[:700] + ("..." if len(text) > 700 else "")
        lines.append(f"Passage {idx}: {snippet}")
    return "\n".join(lines)


def _build_question_with_history(question: str) -> str:
    if not cache_manager.is_available:
        return question

    history = cache_manager.fetch_history(st.session_state["session_id"])
    if not history:
        return question

    recent = history[-6:]
    history_lines = []
    for item in recent:
        role = item.get("role", "user").upper()
        message = (item.get("message", "") or "").strip()
        if message:
            history_lines.append(f"{role}: {message}")

    if not history_lines:
        return question

    return (
        "Conversation history:\n"
        + "\n".join(history_lines)
        + "\nCurrent user question:\n"
        + question
    )


def _prioritize_figure(results: list[dict], question: str) -> list[dict]:
    if "figure" not in question.lower():
        return results

    priority = []
    fallback = []
    for chunk in results:
        text = chunk["text"].lower()
        if "figure 1" in text or "fig. 1" in text or "figure one" in text:
            priority.append(chunk)
        else:
            fallback.append(chunk)
    return priority + fallback


def _is_summary_query(question: str) -> bool:
    return bool(
        re.search(
            r"\b(summary|summarize|summarise|overview|detailed summary|explain the paper)\b",
            question.lower(),
        )
    )


def _is_image_query(question: str) -> bool:
    return bool(
        re.search(
            r"\b(image|figure|diagram|chart|plot|graph|photo|screenshot|visual)\b",
            question.lower(),
        )
    )


def _is_abstract_query(question: str) -> bool:
    return bool(re.search(r"\babstract\b", question.lower()))


def _extract_figure_reference(question: str) -> str | None:
    match = re.search(r"\bfigure\s*(\d+)\b", question.lower())
    if match:
        return f"figure {match.group(1)}"
    match = re.search(r"\bfig\.?\s*(\d+)\b", question.lower())
    if match:
        return f"figure {match.group(1)}"
    return None


def _extract_image_inputs(uploaded_files) -> list[dict]:
    images = []
    if not uploaded_files:
        return images

    for file in uploaded_files:
        mime = (file.type or "").lower()
        name = file.name.lower()
        if mime.startswith("image/") or name.endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp")):
            images.append({"mime_type": mime or "image/png", "data": file.getvalue()})
    return images


def _dedupe_chunks(chunks: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for chunk in chunks:
        key = (chunk.get("source"), chunk.get("chunk_id"), chunk.get("text"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(chunk)
    return unique


with st.sidebar:
    st.title("Document Inputs")
    uploaded_files = st.file_uploader(
        "Upload research papers or images",
        type=["pdf", "png", "jpg", "jpeg", "tiff"],
        accept_multiple_files=True,
    )
    st.caption("Images use OCR via pytesseract.")

    st.markdown("### Conversations")
    session_name = st.text_input(
        "Conversation name",
        value=st.session_state.get("session_label", ""),
    )
    st.session_state["session_label"] = session_name

    session_display = "Start fresh"
    session_map = {}
    session_options = ["Start fresh"]
    if cache_manager.is_available:
        sessions = cache_manager.list_sessions(limit=10)
        for session in sessions:
            label = session["label"] or f"Session {session['session_id'][:6]}"
            timestamp = datetime.fromtimestamp(session["last_touched"]).strftime(
                "%Y-%m-%d %H:%M"
            )
            display = f"{label} - last updated {timestamp}"
            session_map[display] = session
            session_options.append(display)

        session_display = st.selectbox(
            "Continue existing chat",
            session_options,
            key="session_selection",
        )
        if st.button("Switch to selected session", key="switch_session"):
            if session_display != "Start fresh":
                chosen = session_map[session_display]
                st.session_state["session_id"] = chosen["session_id"]
                st.session_state["session_label"] = chosen["label"]
    else:
        st.info("Start Redis to load or continue past conversations.")

    if st.button("Start new conversation", key="new_conversation"):
        st.session_state["session_id"] = str(uuid4())
        st.session_state["session_label"] = session_name

    if cache_manager.is_available:
        cache_manager.register_session(
            st.session_state["session_id"], label=st.session_state["session_label"]
        )

    if uploaded_files:
        st.session_state["uploaded_image_inputs"] = _extract_image_inputs(uploaded_files)
        current_signature = tuple(
            (file.name, len(file.getvalue()), file.type) for file in uploaded_files
        )
        if st.session_state["indexed_signature"] != current_signature:
            with st.spinner("Extracting text and building embeddings..."):
                chunks = load_documents(uploaded_files)
                if not chunks:
                    st.warning("No readable text detected.")
                else:
                    vector_store.build(chunks)
                    st.session_state["indexed_signature"] = current_signature
                    st.success("Documents indexed and ready to query.")
        else:
            st.caption("Documents already indexed.")
    else:
        st.session_state["indexed_signature"] = None
        st.session_state["uploaded_image_inputs"] = []

    _history_panel(st.session_state["session_id"])

st.title("Gemini-powered Research Assistant")
st.markdown("Upload papers, ask a question, and Gemini will answer using retrieved context.")

question = st.text_input("Ask anything about your documents:")

if question:
    if not gemini:
        st.error("Gemini API key is missing. Populate GOOGLE_API_KEY in your .env file.")
    else:
        image_query = _is_image_query(question)
        abstract_query = _is_abstract_query(question)
        figure_reference = _extract_figure_reference(question)
        image_inputs = st.session_state.get("uploaded_image_inputs", [])
        has_images = len(image_inputs) > 0
        if not vector_store.is_populated() and not has_images:
            st.info("Upload at least one document or image before asking questions.")
            st.stop()

        summary_mode = _is_summary_query(question)
        retrieval_k = 16 if summary_mode else 8
        context_k = 16 if summary_mode else 6
        if image_query or figure_reference:
            retrieval_k = 16
            context_k = 12
        if abstract_query:
            retrieval_k = 12
            context_k = 10

        if summary_mode:
            st.info("Summary mode: using broader document context and fresh generation.")
            top_results = vector_store.get_chunks_balanced(limit=48)
            ranked_results = top_results
        else:
            top_results = vector_store.search_diverse(
                question,
                top_k=retrieval_k,
                per_source_limit=3,
                candidate_pool=48,
            )
            ranked_results = _prioritize_figure(top_results, question)
            if figure_reference:
                figure_hits = vector_store.search_diverse(
                    figure_reference,
                    top_k=8,
                    per_source_limit=4,
                    candidate_pool=48,
                )
                ranked_results = _prioritize_figure(
                    _dedupe_chunks(ranked_results + figure_hits), question
                )
            if abstract_query:
                abstract_hits = vector_store.search_diverse(
                    "abstract",
                    top_k=10,
                    per_source_limit=5,
                    candidate_pool=40,
                )
                ranked_results = _dedupe_chunks(abstract_hits + ranked_results)

        context = _build_context(ranked_results[:context_k])
        if not context and has_images:
            context = "Use the uploaded images to answer the question."
        llm_question = _build_question_with_history(question)

        use_cache = (
            cache_manager.is_available
            and not summary_mode
            and not image_query
            and not abstract_query
            and not bool(figure_reference)
        )
        cached = cache_manager.get_cached_response(llm_question, context) if use_cache else None
        if cached:
            answer = cached
            st.info("Answer loaded from cache.")
        else:
            with st.spinner("Querying Gemini..."):
                try:
                    answer = gemini.answer(
                        llm_question,
                        context,
                        summary_mode=summary_mode,
                        image_inputs=image_inputs if (image_query and has_images) else None,
                        enforce_grounding=(
                            not image_query and not abstract_query and not bool(figure_reference)
                        ),
                    )
                    if use_cache:
                        cache_manager.cache_response(llm_question, context, answer)
                except Exception as exc:
                    st.error(f"Gemini request failed: {exc}")
                    answer = ""

        if answer:
            if cache_manager.is_available:
                cache_manager.append_history(st.session_state["session_id"], "user", question)
                cache_manager.append_history(st.session_state["session_id"], "assistant", answer)
            st.subheader("Answer")
            st.write(answer)

            if st.checkbox("Show raw context", key="show_context"):
                st.code(context)
