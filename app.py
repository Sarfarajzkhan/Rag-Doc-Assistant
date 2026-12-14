"""Streamlit chat UI: upload documents, index them, and chat with citations."""

import os
import tempfile
from pathlib import Path

import streamlit as st

from rag.llm import MissingAPIKeyError, resolve_provider
from rag.loaders import SUPPORTED
from rag.pipeline import RAGPipeline
from rag.prompt import source_label

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model…")
def get_pipeline() -> RAGPipeline:
    rag = RAGPipeline()
    if (Path(rag.cfg.index_dir) / "index.faiss").exists():
        rag.load()
    elif Path(rag.cfg.sample_dir).exists():
        # First start (e.g. a fresh cloud deploy): index the sample documents so the demo works immediately
        rag.ingest([rag.cfg.sample_dir])
        rag.save()
    return rag


# Streamlit Cloud keeps keys in st.secrets; expose them as env vars for the SDKs
for _key in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "RAG_LLM_PROVIDER"):
    try:
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
    except Exception:  # no secrets file configured
        pass

rag = get_pipeline()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("questions_asked", 0)

with st.sidebar:
    st.header("📚 Documents")
    files = st.file_uploader(
        "Upload PDF, Markdown or text", type=[s.strip(".") for s in SUPPORTED], accept_multiple_files=True
    )
    if st.button("Reset to sample documents", use_container_width=True):
        rag.ingest([rag.cfg.sample_dir])
        rag.save()
        st.session_state.messages = []
    if st.button("Build index", disabled=not files, use_container_width=True):
        with tempfile.TemporaryDirectory() as tmp, st.spinner("Chunking and embedding…"):
            for f in files:
                (Path(tmp) / f.name).write_bytes(f.getvalue())
            n = rag.ingest([tmp])
            rag.save()
        st.session_state.messages = []
        st.success(f"Indexed {n} chunks from {len(files)} file(s)")
    st.caption(f"Chunks in index: **{len(rag.store) if rag.store else 0}**")
    use_mmr = st.toggle("Diverse results (MMR)", value=True)
    _labels = {"groq": "Llama 3.3 70B (Groq)", "claude": "Claude", "extractive": "Retrieval only (no LLM)"}
    st.caption(f"Answer engine: **{_labels.get(resolve_provider(), resolve_provider())}**")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []

st.title("📄 RAG Document Assistant")
st.caption("Answers come only from your documents, with numbered citations.")
sample_files = {p.name for p in Path(rag.cfg.sample_dir).glob("*")}
if rag.store and {d.metadata.get("source") for d in rag.store.docs} <= sample_files:
    st.info(
        "Demo loaded with sample documents (HR handbook, IT security & travel policies, a product FAQ "
        "and release notes). Try: *How many paid leave days do employees get?* or upload your own files."
    )

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask a question about your documents"):
    if not rag.store:
        st.warning("Upload documents and click **Build index** first.")
        st.stop()
    limit = rag.cfg.max_questions
    if limit and st.session_state.questions_asked >= limit:
        st.warning(f"Demo limit reached ({limit} questions per session). Clone the repo to run it without limits.")
        st.stop()
    st.session_state.questions_asked += 1
    st.chat_message("user").markdown(question)
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-6:]]
    with st.chat_message("assistant"):
        try:
            hits = rag.retrieve(question, use_mmr=use_mmr)
            if not hits:
                answer = "I couldn't find anything relevant in the indexed documents."
                st.markdown(answer)
            else:
                from rag.llm import stream_answer  # noqa: I001

                answer = st.write_stream(stream_answer(question, hits, history))
                with st.expander("Sources"):
                    for n, hit in enumerate(hits, start=1):
                        st.markdown(f"**[{n}] {source_label(hit)}** · similarity {hit.score:.2f}")
                        st.caption(hit.document.page_content[:500])
        except MissingAPIKeyError as e:
            st.error(f"{e}. Add it to your environment, .env file or Streamlit secrets.")
            st.stop()
        except Exception as e:  # provider/network errors from the LLM SDKs
            st.error(f"The answer service failed: {type(e).__name__}: {e}")
            st.stop()
    st.session_state.messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
