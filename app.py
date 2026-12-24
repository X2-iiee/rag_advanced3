import hashlib
import os
import pickle
import re
from pathlib import Path
from typing import List, Tuple

import streamlit as st
from docx import Document as DocxDocument
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
INDEX_DIR = Path("faiss_index")
META_PATH = INDEX_DIR / "index_meta.pkl"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Minimal, Neutral Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Neutral surface & typography */
        .stApp {
            background-color: #F7F7F5;
            color: #1F2328;
        }
        [data-testid="stSidebar"] {
            background-color: #EFEFED;
            border-right: 1px solid #E2E2DE;
        }
        h1, h2, h3 {
            color: #1F2328;
            font-weight: 600;
            letter-spacing: -0.02em;
        }
        .subtitle {
            color: #5F6368;
            font-size: 0.95rem;
            margin-top: -0.5rem;
            margin-bottom: 1.5rem;
        }
        /* Source evidence card */
        .source-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E2DE;
            border-left: 3px solid #6E7781;
            border-radius: 6px;
            padding: 0.85rem 1rem;
            margin-top: 0.6rem;
            margin-bottom: 0.6rem;
            font-size: 0.9rem;
        }
        .meta-pill {
            display: inline-block;
            background-color: #F0F0EC;
            color: #3D444D;
            border: 1px solid #DCDCD6;
            border-radius: 999px;
            padding: 2px 9px;
            font-size: 0.75rem;
            font-weight: 500;
            margin-right: 6px;
            margin-bottom: 6px;
        }
        .exact-quote {
            color: #24292F;
            background-color: #FAFAF8;
            border-radius: 4px;
            padding: 0.6rem 0.75rem;
            margin-top: 0.35rem;
            white-space: pre-wrap;
            font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
            line-height: 1.5;
            font-size: 0.86rem;
        }
        /* Subtle button styling */
        .stButton > button {
            border-radius: 6px;
            border: 1px solid #D0D0CA;
            background-color: #FFFFFF;
            color: #1F2328;
            font-weight: 500;
        }
        .stButton > button:hover {
            border-color: #8C959F;
            background-color: #F3F3F0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers: Metadata Extraction & Document Parsing
# ---------------------------------------------------------------------------
def extract_year(text: str, filename: str) -> str:
    """Best-effort extraction of a 4-digit year from filename or text."""
    for target in (filename, text[:1500]):
        match = re.search(r"\b(19\d{2}|20[0-3]\d)\b", target)
        if match:
            return match.group(1)
    return "N/A"


def detect_heading(text: str) -> str:
    """Heuristic to capture a section/heading line from a page or paragraph."""
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        # Matches numbered headings ("1.2 Overview"), ALL CAPS, or short title lines
        if (
            re.match(r"^(\d+(\.\d+)*\.?\s+[A-Z]|Section\s+\d+|Chapter\s+\d+)", clean)
            or (clean.isupper() and 3 <= len(clean) <= 60)
        ):
            return clean[:80]
    first_line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    return first_line[:60] if len(first_line) <= 60 else "General"


def file_signature(uploaded_file) -> str:
    """Create a deterministic hash for a file's name and content."""
    data = uploaded_file.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:12]
    return f"{uploaded_file.name}:{digest}"


def parse_uploaded_file(uploaded_file) -> List[Document]:
    """Extract text with page/section/year metadata from PDF, DOCX, TXT, or MD."""
    name = uploaded_file.name
    ext = Path(name).suffix.lower()
    docs: List[Document] = []

    if ext == ".pdf":
        reader = PdfReader(uploaded_file)
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": name,
                        "page": idx,
                        "year": extract_year(text, name),
                        "section": detect_heading(text),
                    },
                )
            )
    elif ext == ".docx":
        docx = DocxDocument(uploaded_file)
        current_section = "Introduction"
        buffer: List[str] = []
        section_idx = 1

        for para in docx.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            if para.style and para.style.name.lower().startswith("heading"):
                if buffer:
                    joined = "\n".join(buffer)
                    docs.append(
                        Document(
                            page_content=joined,
                            metadata={
                                "source": name,
                                "page": section_idx,
                                "year": extract_year(joined, name),
                                "section": current_section,
                            },
                        )
                    )
                    buffer = []
                    section_idx += 1
                current_section = text[:80]
            else:
                buffer.append(text)

        if buffer:
            joined = "\n".join(buffer)
            docs.append(
                Document(
                    page_content=joined,
                    metadata={
                        "source": name,
                        "page": section_idx,
                        "year": extract_year(joined, name),
                        "section": current_section,
                    },
                )
            )
    else:  # .txt, .md
        raw = uploaded_file.getvalue().decode("utf-8", errors="ignore").strip()
        if raw:
            docs.append(
                Document(
                    page_content=raw,
                    metadata={
                        "source": name,
                        "page": 1,
                        "year": extract_year(raw, name),
                        "section": detect_heading(raw),
                    },
                )
            )
    return docs


# ---------------------------------------------------------------------------
# Embeddings & FAISS Persistence
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_persisted_store() -> Tuple[FAISS | None, dict]:
    if INDEX_DIR.exists() and (INDEX_DIR / "index.faiss").exists() and META_PATH.exists():
        try:
            store = FAISS.load_local(
                str(INDEX_DIR),
                get_embeddings(),
                allow_dangerous_deserialization=True,
            )
            with open(META_PATH, "rb") as f:
                meta = pickle.load(f)
            return store, meta
        except Exception:
            return None, {"signatures": [], "sources": [], "sections": []}
    return None, {"signatures": [], "sources": [], "sections": []}


def save_persisted_store(store: FAISS, meta: dict) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(INDEX_DIR))
    with open(META_PATH, "wb") as f:
        pickle.dump(meta, f)


def clear_persisted_store() -> None:
    if INDEX_DIR.exists():
        for item in INDEX_DIR.iterdir():
            item.unlink()
        INDEX_DIR.rmdir()


def index_documents(uploaded_files) -> Tuple[int, int]:
    """Chunk, embed, and persist only new uploaded documents into FAISS."""
    store, meta = st.session_state.vectorstore, st.session_state.index_meta
    existing_sigs = set(meta.get("signatures", []))

    new_docs: List[Document] = []
    new_sigs: List[str] = []

    for uf in uploaded_files:
        sig = file_signature(uf)
        if sig in existing_sigs:
            continue
        parsed = parse_uploaded_file(uf)
        if parsed:
            new_docs.extend(parsed)
            new_sigs.append(sig)

    if not new_docs:
        return 0, 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=180,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(new_docs)

    embeddings = get_embeddings()
    if store is None:
        store = FAISS.from_documents(chunks, embeddings)
    else:
        store.add_documents(chunks)

    sources = sorted(set(meta.get("sources", []) + [c.metadata["source"] for c in chunks]))
    sections = sorted(set(meta.get("sections", []) + [c.metadata["section"] for c in chunks]))
    updated_meta = {
        "signatures": list(existing_sigs) + new_sigs,
        "sources": sources,
        "sections": sections,
    }

    save_persisted_store(store, updated_meta)
    st.session_state.vectorstore = store
    st.session_state.index_meta = updated_meta
    return len(new_sigs), len(chunks)


# ---------------------------------------------------------------------------
# Retrieval & LLM Chain
# ---------------------------------------------------------------------------
def retrieve_filtered(
    store: FAISS,
    query: str,
    scope: str,
    selected_value: str,
    k: int = 4,
) -> List[Document]:
    """Search FAISS with optional filtering by document source or section."""
    if scope == "All Documents":
        return store.similarity_search(query, k=k)

    # Pull a broader candidate set so metadata filtering returns up to k hits
    candidates = store.similarity_search(query, k=max(k * 6, 20))
    key = "source" if scope == "Specific Document" else "section"
    filtered = [doc for doc in candidates if doc.metadata.get(key) == selected_value]
    return filtered[:k]


def generate_answer(
    api_key: str,
    model_name: str,
    question: str,
    docs: List[Document],
) -> str:
    context_blocks = []
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        context_blocks.append(
            f"[Source {i}] File: {m.get('source')} | Page: {m.get('page')} | "
            f"Year: {m.get('year')} | Section: {m.get('section')}\n"
            f"{d.page_content}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an Enterprise Knowledge Assistant. Answer the user's question "
                "strictly using the provided document excerpts. Cite inline using "
                "[Source #] where relevant. If the answer is not in the excerpts, say so "
                "clearly without inventing facts.",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )
    llm = ChatGroq(
        api_key=api_key,
        model=model_name,
        temperature=0.1,
    )
    chain = prompt | llm
    response = chain.invoke({"context": context_text, "question": question})
    return response.content


def render_sources(sources: List[dict]) -> None:
    if not sources:
        return
    with st.expander(f"View exact source excerpts & metadata ({len(sources)})", expanded=True):
        for i, src in enumerate(sources, start=1):
            st.markdown(
                f"""
                <div class="source-card">
                    <div>
                        <span class="meta-pill">Source {i}</span>
                        <span class="meta-pill">📄 {src.get('source', 'Unknown')}</span>
                        <span class="meta-pill">Page {src.get('page', 'N/A')}</span>
                        <span class="meta-pill">Year: {src.get('year', 'N/A')}</span>
                        <span class="meta-pill">Section: {src.get('section', 'General')}</span>
                    </div>
                    <div class="exact-quote">{src.get('text', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "vectorstore" not in st.session_state:
    store, meta = load_persisted_store()
    st.session_state.vectorstore = store
    st.session_state.index_meta = meta

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ◈ Knowledge Base")

    # Groq API Key (prefers Streamlit Secrets or env var, falls back to input)
    default_key = ""
    try:
        default_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        default_key = os.getenv("GROQ_API_KEY", "")

    groq_api_key = default_key
    if not groq_api_key:
        groq_api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Set GROQ_API_KEY in Streamlit Secrets to avoid entering it each time.",
        )

    # Model Selector
    selected_model = st.selectbox(
        "Groq Model",
        options=GROQ_MODELS,
        index=0,
        help="Switch between Groq-hosted LLMs without modifying code.",
    )

    st.divider()

    # Document Uploader
    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="Files are chunked, embedded, and cached in FAISS so they aren't re-processed.",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Analyze & Index", use_container_width=True, disabled=not uploaded_files):
            with st.spinner("Embedding new documents into FAISS..."):
                added_files, added_chunks = index_documents(uploaded_files)
            if added_files > 0:
                st.success(f"Indexed {added_files} new file(s) ({added_chunks} chunks).")
            else:
                st.info("All uploaded files are already indexed in FAISS.")
    with col_b:
        if st.button("Reset Index", use_container_width=True):
            clear_persisted_store()
            st.session_state.vectorstore = None
            st.session_state.index_meta = {"signatures": [], "sources": [], "sections": []}
            st.session_state.messages = []
            st.rerun()

    st.divider()

    # Scope / Filter Dropdowns
    meta = st.session_state.index_meta
    search_scope = st.selectbox(
        "Search Scope",
        options=["All Documents", "Specific Document", "Specific Section / Heading"],
    )

    selected_filter = "All"
    if search_scope == "Specific Document":
        doc_options = meta.get("sources", [])
        if doc_options:
            selected_filter = st.selectbox("Select Document", options=doc_options)
        else:
            st.caption("No documents indexed yet.")
    elif search_scope == "Specific Section / Heading":
        sec_options = meta.get("sections", [])
        if sec_options:
            selected_filter = st.selectbox("Select Section / Heading", options=sec_options)
        else:
            st.caption("No sections indexed yet.")

    top_k = st.slider("Passages to retrieve", min_value=2, max_value=8, value=4)

    # Compact status summary
    if meta.get("sources"):
        st.divider()
        st.caption(f"Indexed documents: **{len(meta['sources'])}**")
        for s in meta["sources"]:
            st.caption(f"• {s}")


# ---------------------------------------------------------------------------
# Main Chat Workspace
# ---------------------------------------------------------------------------
st.title("Enterprise Knowledge Assistant")
st.markdown(
    '<div class="subtitle">Ask questions across your indexed documents. Every answer includes source metadata and verbatim excerpts.</div>',
    unsafe_allow_html=True,
)

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

# Chat input
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    if st.session_state.vectorstore is None:
        st.warning("Please upload and index at least one document in the sidebar first.")
        st.stop()

    if not groq_api_key:
        st.warning("Please provide a Groq API key in the sidebar (or in Streamlit Secrets).")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve & Answer
    with st.chat_message("assistant"):
        with st.spinner(f"Searching knowledge base & querying `{selected_model}`..."):
            docs = retrieve_filtered(
                store=st.session_state.vectorstore,
                query=prompt,
                scope=search_scope,
                selected_value=selected_filter,
                k=top_k,
            )

            if not docs:
                answer = "No matching passages were found under the current filter. Try switching the scope to **All Documents**."
                sources_payload = []
            else:
                answer = generate_answer(
                    api_key=groq_api_key,
                    model_name=selected_model,
                    question=prompt,
                    docs=docs,
                )
                sources_payload = [
                    {
                        "source": d.metadata.get("source", "Unknown"),
                        "page": d.metadata.get("page", "N/A"),
                        "year": d.metadata.get("year", "N/A"),
                        "section": d.metadata.get("section", "General"),
                        "text": d.page_content,
                    }
                    for d in docs
                ]

        st.markdown(answer)
        if sources_payload:
            render_sources(sources_payload)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources_payload}
    )
