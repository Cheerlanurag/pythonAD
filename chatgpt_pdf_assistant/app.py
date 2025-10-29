import os
import tempfile
from pathlib import Path
import streamlit as st
import sys
import hashlib

# Prefer absolute import; if run from within the folder, ensure project root is on sys.path
try:
    from chatgpt_pdf_assistant.utils import (
        extract_pdf_pages,
        make_docs,
        build_retriever,
        answer_with_llm,
        keyword_search,
    )
except Exception:
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from chatgpt_pdf_assistant.utils import (
        extract_pdf_pages,
        make_docs,
        build_retriever,
        answer_with_llm,
        keyword_search,
    )

st.set_page_config(page_title="ChatGPT PDF Assistant", page_icon="📘", layout="wide")


def _hash_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


@st.cache_data(show_spinner=False)
def _extract_pages_cached(pdf_bytes: bytes):
    # Write to temp and reuse existing extract function
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = Path(tmp.name)
    try:
        pages = extract_pdf_pages(tmp_path)
        return pages
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


@st.cache_data(show_spinner=False)
def _make_docs_cached(pages, chunk_size: int, chunk_overlap: int):
    return make_docs(pages, chunk_size, chunk_overlap)

st.title("📘 ChatGPT PDF Assistant")
st.caption("Upload a PDF and ask questions about its content.")

with st.sidebar:
    st.header("Settings")
    st.write("Choose embeddings and LLM provider. Enter API keys if using cloud LLMs.")
    provider = st.selectbox(
        "Embeddings",
        ["Auto (OpenAI if key)", "Local (no key)", "OpenAI only"],
        index=0,
        help="Local uses sentence-transformers. Auto prefers OpenAI if a key is set, otherwise local.")
    local_model = st.selectbox(
        "Local embedding model",
        ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2"],
        index=0,
        help="mpnet is usually more accurate but heavier.",
    )
    # LLM provider selection
    llm_provider = st.selectbox(
        "LLM Provider",
        ["Auto (prefer Anthropic if key)", "OpenAI", "Anthropic"],
        index=0,
    )
    # Keys
    entered_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Only used if LLM provider is OpenAI or Auto with OpenAI fallback.",
    )
    if entered_key and os.getenv("OPENAI_API_KEY") != entered_key:
        os.environ["OPENAI_API_KEY"] = entered_key
    entered_anthropic = st.text_input(
        "Anthropic API Key",
        type="password",
        value=os.getenv("ANTHROPIC_API_KEY", ""),
        help="Only used if LLM provider is Anthropic or Auto (preferred if set).",
    )
    if entered_anthropic and os.getenv("ANTHROPIC_API_KEY") != entered_anthropic:
        os.environ["ANTHROPIC_API_KEY"] = entered_anthropic
    raw_key = os.getenv("OPENAI_API_KEY") or ""
    has_key = bool(raw_key)
    raw_ak = os.getenv("ANTHROPIC_API_KEY") or ""
    has_ak = bool(raw_ak)
    # Basic validation hints
    if has_key and "your" in raw_key.lower():
        st.warning("The OpenAI key looks like a placeholder; OpenAI will be disabled until a valid key is entered.")
        has_key = False
        st.session_state["disable_openai"] = True
    if has_ak and "your" in raw_ak.lower():
        st.warning("The Anthropic key looks like a placeholder; Anthropic will be disabled until a valid key is entered.")
        has_ak = False
        st.session_state["disable_anthropic"] = True
    # If plausible valid keys entered, clear any disable flags
    if entered_key and entered_key.startswith("sk-") and "your" not in entered_key.lower() and len(entered_key) > 20:
        st.session_state["disable_openai"] = False
    if entered_anthropic and len(entered_anthropic) > 20:
        st.session_state["disable_anthropic"] = False
    if provider == "Local (no key)":
        USE_OPENAI = False
    elif provider == "OpenAI only":
        USE_OPENAI = True
        if not has_key:
            st.info("OpenAI only selected but no key provided.")
    else:  # Auto for embeddings
        USE_OPENAI = has_key
    # Respect a session-level disable flag after any 401/invalid key errors
    if st.session_state.get("disable_openai"):
        if USE_OPENAI:
            st.info("OpenAI disabled due to earlier authentication failure. Enter a valid key or select Local.")
        USE_OPENAI = False
    top_k = st.slider("Results per query (k)", 1, 10, 4)
    use_mmr = st.checkbox("Use MMR (diversified retrieval)", value=True,
                          help="Often improves accuracy by reducing duplicate chunks.")
    chunk_size = st.slider("Chunk size", 400, 1600, 900, step=50)
    chunk_overlap = st.slider("Chunk overlap", 50, 300, 150, step=10)
    show_sources = st.checkbox("Show sources/citations", value=True)
    # Status + quick recovery if OpenAI was disabled previously
    if st.session_state.get("disable_openai"):
        if st.button("Reset OpenAI (clear auth error)"):
            st.session_state["disable_openai"] = False
            st.rerun()
    active_backend = st.session_state.get("last_embedding_provider")
    st.caption(f"Active embeddings: {active_backend or 'not built yet'}")

uploaded = st.file_uploader("Upload a PDF", type=["pdf"]) 
query = st.text_input("Ask a question about the PDF")

if uploaded:
    st.success("PDF uploaded. You can ask questions now.")

if query and uploaded:
    with st.spinner("Processing..."):
        # Hash the PDF to build stable cache/persistence keys
        pdf_bytes = uploaded.getvalue()
        doc_hash = _hash_bytes(pdf_bytes)
        # Extract and split via cached helpers
        pages = _extract_pages_cached(pdf_bytes)
        full_text = "\n".join(pages)
        if not full_text.strip():
            st.error("Couldn't extract text from the PDF. Try a text-based PDF.")
        else:
            docs = _make_docs_cached(pages, chunk_size, chunk_overlap)
            # Build or reuse retriever based on a signature across key settings
            retr_sig = {
                "doc": doc_hash,
                "use_openai": bool(USE_OPENAI),
                "local_model": local_model,
                "k": int(top_k),
                "mmr": bool(use_mmr),
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
            }
            prev_sig = st.session_state.get("retriever_sig")
            retriever = st.session_state.get("retriever") if prev_sig == retr_sig else None
            if retriever is None and docs:
                retriever = build_retriever(
                    docs,
                    top_k,
                    USE_OPENAI,
                    use_mmr,
                    local_model,
                    doc_hash=doc_hash,
                    persist_base=str(Path.cwd() / ".vectordb"),
                )
                st.session_state["retriever"] = retriever
                st.session_state["retriever_sig"] = retr_sig

            # Choose LLM provider
            chosen_provider = None
            if llm_provider.startswith("Auto"):
                # Prefer Anthropic if a valid key is set and not disabled
                if not st.session_state.get("disable_anthropic") and (os.getenv("ANTHROPIC_API_KEY") or entered_anthropic):
                    chosen_provider = "anthropic"
                elif not st.session_state.get("disable_openai") and (os.getenv("OPENAI_API_KEY") or entered_key):
                    chosen_provider = "openai"
            elif llm_provider == "Anthropic":
                chosen_provider = "anthropic"
            elif llm_provider == "OpenAI":
                chosen_provider = "openai"

            ans = None
            if retriever and chosen_provider:
                model_name = "claude-3.5-sonnet" if chosen_provider == "anthropic" else "gpt-3.5-turbo"
                ans = answer_with_llm(query, retriever, provider=chosen_provider, model_name=model_name)
                if ans and isinstance(ans, dict) and ans.get("text"):
                    st.write(ans["text"])
                    if show_sources:
                        srcs = ans.get("sources", []) or []
                        if srcs:
                            st.subheader("Citations")
                            for i, d in enumerate(srcs, 1):
                                page = d.metadata.get("page") if hasattr(d, "metadata") else None
                                caption = f"Source {i}" + (f" (page {page})" if page else "")
                                st.markdown(f"**{caption}:**\n\n{d.page_content}")
                else:
                    st.warning("Could not get an LLM answer. Showing relevant excerpts instead.")

            if not chosen_provider or not retriever or not ans:
                if retriever:
                    docs_top = retriever.get_relevant_documents(query)
                    st.subheader("Top relevant excerpts")
                    for i, d in enumerate(docs_top, 1):
                        page = d.metadata.get("page") if hasattr(d, "metadata") else None
                        caption = f"Match {i}" + (f" (page {page})" if page else "")
                        st.markdown(f"**{caption}:**\n\n{d.page_content}")
                else:
                    hits = keyword_search(query, full_text, top_k)
                    if hits:
                        st.subheader("Keyword matches")
                        for i, snip in enumerate(hits, 1):
                            st.markdown(f"**Match {i}:**\n\n{snip}")
                    else:
                        st.info("No matches found. Try a different query.")
        # temp files handled by cached helpers; nothing to clean here
