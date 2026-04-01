import streamlit as st
import os
import json
import uuid
import logging
from datetime import datetime
from pathlib import Path

from agno.agent import Agent
from agno.knowledge.embedder.ollama import OllamaEmbedder
from agno.knowledge.knowledge import Knowledge
from agno.models.ollama import Ollama
from agno.vectordb.lancedb import LanceDb, SearchType

# ---------------- CONFIG ---------------- #
st.set_page_config(page_title="Agentic RAG (Agno)", page_icon="🔥", layout="wide")

UPLOAD_DIR = Path("uploaded_pdfs")
UPLOAD_DIR.mkdir(exist_ok=True)

SESSIONS_DIR = Path("chat_sessions")
SESSIONS_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO)

# ---------------- SESSION PERSISTENCE ---------------- #
def session_path(session_id: str) -> Path:
    return SESSIONS_DIR / f"{session_id}.json"

def load_session(session_id: str) -> dict:
    path = session_path(session_id)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"id": session_id, "title": "New Chat", "created_at": datetime.now().isoformat(), "messages": []}

def save_session(session: dict):
    try:
        session_path(session["id"]).write_text(
            json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as e:
        logging.error(f"Failed to save session: {e}")

def list_sessions() -> list[dict]:
    """Return all sessions sorted by most recently created."""
    sessions = []
    for f in SESSIONS_DIR.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            sessions.append(data)
        except Exception:
            pass
    return sorted(sessions, key=lambda s: s.get("created_at", ""), reverse=True)

def delete_session(session_id: str):
    p = session_path(session_id)
    if p.exists():
        p.unlink()

def new_session() -> dict:
    return {
        "id": str(uuid.uuid4()),
        "title": "New Chat",
        "created_at": datetime.now().isoformat(),
        "messages": []
    }

# ---------------- KNOWLEDGE BASE ---------------- #
@st.cache_resource
def load_kb():
    embedder = OllamaEmbedder(
        id="nomic-embed-text:latest",
        dimensions=768,
    )
    vectordb = LanceDb(
        table_name="docs",
        uri=Path("..") / "vector_db",
        search_type=SearchType.vector,
        embedder=embedder,
    )
    return Knowledge(vector_db=vectordb)

kb = load_kb()

# ---------------- SESSION STATE ---------------- #
def init_state():
    if "current_session" not in st.session_state:
        sessions = list_sessions()
        st.session_state.current_session = sessions[0] if sessions else new_session()
    for k, v in {"files": [], "files_loaded": set()}.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ---------------- HELPERS ---------------- #
def safe_commit():
    try:
        kb.vector_db._db.commit()
    except Exception as e:
        logging.error(f"DB commit failed: {e}")
        st.error("⚠️ Failed to persist data")

def ingest_pdf(path: Path):
    if path in st.session_state.files_loaded:
        return
    try:
        kb.add_content(path=str(path))
        safe_commit()
        st.session_state.files_loaded.add(path)
    except Exception as e:
        logging.error(f"Ingestion failed: {e}")
        st.error(f"❌ Failed to process {path.name}")

def build_memory() -> str:
    history = st.session_state.current_session["messages"][-5:]
    return "\n".join(
        [f"User: {h['user']}\nAssistant: {h['assistant']}" for h in history]
    )

def auto_title(text: str) -> str:
    """Use first 45 chars of the first message as the session title."""
    return text[:45].strip() + ("..." if len(text) > 45 else "")

# ---------------- AGENT ---------------- #
agent = Agent(
    model=Ollama(id="llama3.2:latest"),
    knowledge=kb,
    instructions=[
        "ONLY answer using information retrieved from the knowledge base.",
        "If the knowledge base does not contain relevant information, say: 'I could not find relevant information in the provided documents.'",
        "Do NOT use your training knowledge to fill in gaps.",
        "Always search the knowledge base before answering.",
        "Quote or reference the source document when possible.",
        "Use previous conversation context only to clarify the current question.",
        "Respond clearly with structured formatting.",
    ],
    search_knowledge=True,
    markdown=True,
)

# ---------------- SIDEBAR ---------------- #
with st.sidebar:
    # New chat button
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.current_session = new_session()
        st.rerun()

    st.divider()

    # Past sessions list
    sessions = list_sessions()
    if sessions:
        st.subheader("💬 Past Conversations")
        for s in sessions:
            col1, col2 = st.columns([5, 1])
            is_active = s["id"] == st.session_state.current_session["id"]
            label = f"**{s['title']}**" if is_active else s["title"]
            with col1:
                if st.button(label, key=f"load_{s['id']}", use_container_width=True):
                    st.session_state.current_session = load_session(s["id"])
                    st.rerun()
            with col2:
                if st.button("🗑", key=f"del_{s['id']}"):
                    delete_session(s["id"])
                    # If deleted the active session, start fresh
                    if is_active:
                        remaining = [x for x in sessions if x["id"] != s["id"]]
                        st.session_state.current_session = load_session(remaining[0]["id"]) if remaining else new_session()
                    st.rerun()

    st.divider()

    # PDF Upload
    st.subheader("📄 Upload PDFs")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded_file:
        file_path = UPLOAD_DIR / uploaded_file.name
        if not file_path.exists():
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        if file_path not in st.session_state.files:
            st.session_state.files.append(file_path)
            with st.spinner("Processing PDF..."):
                ingest_pdf(file_path)
            st.success(f"✅ {uploaded_file.name} added")
            st.rerun()

    if st.session_state.files:
        st.subheader("📚 Uploaded PDFs")
        for f in st.session_state.files:
            st.markdown(f"- {f.name}")

    st.divider()
    debug_mode = st.toggle("🔍 Show retrieved chunks", value=False)

# ---------------- MAIN UI ---------------- #
session = st.session_state.current_session
st.title(f"🔥 {session['title']}")

# Display chat history
for chat in session["messages"]:
    with st.chat_message("user"):
        st.markdown(chat["user"])
    with st.chat_message("assistant"):
        st.markdown(chat["assistant"])

query = st.chat_input("Ask something about your PDFs...")

if query:
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                memory = build_memory()
                full_query = f"[Conversation context]\n{memory}\n\n[Current question]\n{query}" if memory else query

                if debug_mode:
                    retrieved = kb.search(query)
                    if retrieved:
                        with st.expander("🔍 Retrieved chunks"):
                            for i, doc in enumerate(retrieved):
                                st.markdown(f"**Chunk {i+1}:** {doc.content[:500]}...")
                    else:
                        st.warning("No chunks retrieved for this query.")

                response = ""
                container = st.empty()
                for chunk in agent.run(full_query, stream=True):
                    if chunk.content:
                        response += chunk.content
                        container.markdown(response)

                # Update session
                session["messages"].append({"user": query, "assistant": response})

                # Auto-title from first message
                if len(session["messages"]) == 1:
                    session["title"] = auto_title(query)
                    st.session_state.current_session = session

                save_session(session)

            except Exception as e:
                logging.error(f"Agent error: {e}")
                st.error("❌ Failed to generate response")
