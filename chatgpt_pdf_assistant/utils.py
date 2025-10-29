import importlib
import re
import uuid
from typing import Any, cast
from pathlib import Path
import streamlit as st
import os


def _safe_import(module: str, name: str | None = None):
    try:
        mod = importlib.import_module(module)
        return getattr(mod, name) if name else mod
    except Exception:
        return None


def extract_pdf_pages(pdf_path: Path):
    PdfReaderCls = cast(Any, _safe_import("PyPDF2", "PdfReader"))
    if not PdfReaderCls:
        st.error("PyPDF2 not installed.")
        return []
    try:
        pages = []
        with open(pdf_path, "rb") as f:
            reader = PdfReaderCls(f)
            for page in reader.pages:
                pages.append((page.extract_text() or "").strip())
        return pages
    except Exception as e:
        st.error(f"Failed to read PDF: {e}")
        return []


def make_docs(pages, chunk_size: int, chunk_overlap: int):
    TextSplitterCls = cast(Any, _safe_import("langchain.text_splitter", "RecursiveCharacterTextSplitter"))
    if not TextSplitterCls:
        st.warning("LangChain not installed. Using keyword search fallback.")
        return None
    splitter = TextSplitterCls(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = []
    for i, txt in enumerate(pages):
        if not (txt and txt.strip()):
            continue
        parts = splitter.create_documents([txt], metadatas=[{"page": i + 1, "source": f"page-{i+1}"}])
        docs.extend(parts)
    return docs


def build_tfidf_retriever(docs, top_k: int):
    TfidfVectorizerCls = cast(Any, _safe_import("sklearn.feature_extraction.text", "TfidfVectorizer"))
    cosine_similarity_fn = cast(Any, _safe_import("sklearn.metrics.pairwise", "cosine_similarity"))
    if not TfidfVectorizerCls or not cosine_similarity_fn:
        st.warning("TF-IDF unavailable.")
        return None
    texts = [d.page_content for d in docs]
    metas = [getattr(d, "metadata", {}) for d in docs]
    vectorizer = TfidfVectorizerCls(stop_words="english")
    mat = vectorizer.fit_transform(texts)

    class SimpleDoc:
        def __init__(self, content: str, metadata: dict | None = None):
            self.page_content = content
            self.metadata = metadata or {}

    class SimpleTfidfRetriever:
        def __init__(self, mat, vectorizer, texts, metas, k):
            self.mat = mat
            self.vectorizer = vectorizer
            self.texts = texts
            self.metas = metas
            self.k = k

        def get_relevant_documents(self, query: str):
            try:
                qv = self.vectorizer.transform([query])
                sims = cosine_similarity_fn(qv, self.mat).ravel()
                idx = sims.argsort()[::-1][: self.k]
                return [SimpleDoc(self.texts[i], self.metas[i]) for i in idx]
            except Exception:
                return []

    return SimpleTfidfRetriever(mat, vectorizer, texts, metas, top_k)


@st.cache_resource(show_spinner=False)
def _get_hf_embeddings(local_model: str):
    HFEmbeddingsCls = cast(Any, _safe_import("langchain_community.embeddings", "HuggingFaceEmbeddings"))
    if not HFEmbeddingsCls:
        raise RuntimeError("HuggingFaceEmbeddings not available")
    # CPU by default; user can later extend to CUDA via environment
    return HFEmbeddingsCls(model_name=local_model, model_kwargs={"device": "cpu"})


@st.cache_resource(show_spinner=False)
def _get_openai_embeddings():
    OpenAIEmbeddingsCls = cast(Any, _safe_import("langchain_openai", "OpenAIEmbeddings"))
    if not OpenAIEmbeddingsCls:
        raise RuntimeError("OpenAIEmbeddings not available")
    return OpenAIEmbeddingsCls()


def _chroma_paths(base_dir: Path, doc_hash: str, tag: str) -> tuple[str, str]:
    # Build a stable persist directory and collection name
    persist_dir = base_dir / doc_hash / tag
    persist_dir.mkdir(parents=True, exist_ok=True)
    collection_name = tag
    return str(persist_dir), collection_name


def build_retriever(docs, top_k: int, use_openai: bool, use_mmr: bool, local_model: str, *,
                    doc_hash: str | None = None, persist_base: str | None = None):
    try:
        ChromaCls = cast(Any, _safe_import("langchain_community.vectorstores", "Chroma"))
        if not ChromaCls:
            raise RuntimeError("Chroma not available")
        persist_root = Path(persist_base) if persist_base else Path(".vectordb")
        if use_openai:
            try:
                embeddings = _get_openai_embeddings()
                # Derive embedding dimension safely
                try:
                    test_dim = len(embeddings.embed_query("dim test"))
                except Exception:
                    test_dim = 0
                tag = f"openai_{test_dim or 'emb'}"
                if doc_hash:
                    persist_dir, collection_name = _chroma_paths(persist_root, doc_hash, tag)
                    try:
                        # Try loading existing
                         
                        vs = ChromaCls(collection_name=collection_name, embedding_function=embeddings, persist_directory=persist_dir)
                        # quick probe; if empty, re-create
                        if hasattr(vs, "_collection") and getattr(vs._collection, "count", lambda: 0)() == 0:
                            raise RuntimeError("empty collection")
                    except Exception:
                        vs = ChromaCls.from_documents(docs, embeddings, collection_name=collection_name, persist_directory=persist_dir)
                        try:
                            vs.persist()
                        except Exception:
                            pass
                else:
                    collection_name = tag
                    vs = ChromaCls.from_documents(docs, embeddings, collection_name=collection_name)
                kwargs = {"k": top_k}
                search_type = "mmr" if use_mmr else "similarity"
                if use_mmr:
                    kwargs["fetch_k"] = max(top_k * 3, 10)
                st.session_state["last_embedding_provider"] = "OpenAI embeddings"
                return vs.as_retriever(search_type=search_type, search_kwargs=kwargs)
            except Exception as openai_err:
                msg = str(openai_err)
                if "invalid_api_key" in msg or "Incorrect API key" in msg or "401" in msg:
                    st.session_state["disable_openai"] = True
                st.warning(f"OpenAI embeddings failed ({openai_err}). Switching to local embeddings.")
        # Local embeddings path
        try:
            embeddings = _get_hf_embeddings(local_model)
            # Build a model/embedding-dimension specific collection name to avoid dimension mismatch
            try:
                dim = len(embeddings.embed_query("dim test"))
            except Exception:
                dim = 0
            safe_tag = re.sub(r"[^a-zA-Z0-9_]+", "_", local_model.split("/")[-1])[:40]
            tag = f"hf_{safe_tag}_{dim or 'emb'}"
            if doc_hash:
                persist_dir, collection_name = _chroma_paths(persist_root, doc_hash, tag)
                try:
                    vs = ChromaCls(collection_name=collection_name, embedding_function=embeddings, persist_directory=persist_dir)
                    if hasattr(vs, "_collection") and getattr(vs._collection, "count", lambda: 0)() == 0:
                        raise RuntimeError("empty collection")
                except Exception:
                    vs = ChromaCls.from_documents(docs, embeddings, collection_name=collection_name, persist_directory=persist_dir)
                    try:
                        vs.persist()
                    except Exception:
                        pass
            else:
                collection_name = tag
                vs = ChromaCls.from_documents(docs, embeddings, collection_name=collection_name)
            kwargs = {"k": top_k}
            search_type = "mmr" if use_mmr else "similarity"
            if use_mmr:
                kwargs["fetch_k"] = max(top_k * 3, 10)
            st.session_state["last_embedding_provider"] = f"Local: {local_model}"
            return vs.as_retriever(search_type=search_type, search_kwargs=kwargs)
        except Exception as hf_err:
            if any(s in str(hf_err) for s in ["meta tensor", "to_empty", "no data!"]):
                st.info("Local embedding load failed due to a Torch meta-tensor issue. Retrying with MiniLM on CPU.")
                try:
                    embeddings = _get_hf_embeddings("sentence-transformers/all-MiniLM-L6-v2")
                    try:
                        dim2 = len(embeddings.embed_query("dim test"))
                    except Exception:
                        dim2 = 0
                    tag2 = f"hf_minilm_{dim2 or 'emb'}"
                    if doc_hash:
                        persist_dir, collection_name = _chroma_paths(persist_root, doc_hash, tag2)
                        try:
                            vs = ChromaCls(collection_name=collection_name, embedding_function=embeddings, persist_directory=persist_dir)
                            if hasattr(vs, "_collection") and getattr(vs._collection, "count", lambda: 0)() == 0:
                                raise RuntimeError("empty collection")
                        except Exception:
                            vs = ChromaCls.from_documents(docs, embeddings, collection_name=collection_name, persist_directory=persist_dir)
                            try:
                                vs.persist()
                            except Exception:
                                pass
                    else:
                        vs = ChromaCls.from_documents(docs, embeddings, collection_name=tag2)
                    kwargs = {"k": top_k}
                    search_type = "mmr" if use_mmr else "similarity"
                    if use_mmr:
                        kwargs["fetch_k"] = max(top_k * 3, 10)
                    st.session_state["last_embedding_provider"] = "Local: sentence-transformers/all-MiniLM-L6-v2"
                    return vs.as_retriever(search_type=search_type, search_kwargs=kwargs)
                except Exception as mini_err:
                    st.warning(f"MiniLM fallback also failed ({mini_err}). Using TF-IDF retriever.")
            else:
                st.warning(f"Local embeddings failed ({hf_err}). Using TF-IDF retriever.")
        retr = build_tfidf_retriever(docs, top_k)
        if retr:
            st.session_state["last_embedding_provider"] = "TF-IDF"
        return retr
    except Exception as e:
        st.warning(f"Embeddings/vector store unavailable ({e}). Falling back to TF-IDF retriever.")
        try:
            retr = build_tfidf_retriever(docs, top_k)
            if retr:
                st.session_state["last_embedding_provider"] = "TF-IDF"
            return retr
        except Exception:
            return None


def answer_with_llm(query: str, retriever, provider: str = "openai", model_name: str | None = None):
    RetrievalQACls = cast(Any, _safe_import("langchain.chains", "RetrievalQA"))
    PromptTemplateCls = cast(Any, (_safe_import("langchain_core.prompts", "PromptTemplate") or _safe_import("langchain.prompts", "PromptTemplate")))
    if not RetrievalQACls or not PromptTemplateCls:
        st.error("LangChain not installed properly.")
        return None

    provider = (provider or "openai").lower()
    try:
        llm = None
        if provider == "anthropic":
            ChatAnthropicCls = cast(Any, _safe_import("langchain_anthropic", "ChatAnthropic"))
            if not ChatAnthropicCls:
                st.error("Anthropic support not installed. Install langchain-anthropic and anthropic.")
                return None
            llm = ChatAnthropicCls(model=model_name or "claude-3.5-sonnet")
        else:
            ChatOpenAICls = cast(Any, _safe_import("langchain_openai", "ChatOpenAI"))
            if not ChatOpenAICls:
                st.error("OpenAI support not installed. Install langchain-openai.")
                return None
            llm = ChatOpenAICls(model=model_name or "gpt-3.5-turbo")

        prompt = PromptTemplateCls(
            input_variables=["context", "question"],
            template=(
                "You are a helpful assistant. Use only the provided context to answer the question.\n"
                "If the answer is not in the context, say you don't know.\n\n"
                "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
            ),
        )
        chain = RetrievalQACls.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )
        result = chain.invoke({"query": query})
        answer_text = result.get("result", result)
        sources = result.get("source_documents", [])
        return {"text": answer_text, "sources": sources}
    except Exception as e:
        msg = str(e)
        # mark provider-specific auth problems
        if provider == "openai":
            if any(s in msg for s in ["invalid_api_key", "Incorrect API key", "401"]):
                st.session_state["disable_openai"] = True
        elif provider == "anthropic":
            if any(s in msg.lower() for s in ["api key", "401", "invalid"]):
                st.session_state["disable_anthropic"] = True
        st.warning(f"LLM answering failed: {e}")
        return None


def keyword_search(query: str, full_text: str, k: int):
    import re
    lines = [ln for ln in full_text.splitlines() if ln.strip()]
    hits = []
    pat = re.compile(re.escape(query), re.IGNORECASE)
    for i, ln in enumerate(lines):
        if pat.search(ln):
            start = max(0, i - 1)
            end = min(len(lines), i + 2)
            snippet = "\n".join(lines[start:end])
            hits.append(snippet)
        if len(hits) >= k:
            break
    return hits
