
import os
import json
import hashlib
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI


# =========================================
# 1. BASIC CONFIGURATION
# =========================================

load_dotenv()

try:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
except (KeyError, FileNotFoundError):
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTOR_DIR = BASE_DIR / "vectorstore"
CHAT_DB = DATA_DIR / "chat_history.db"
MANIFEST_FILE = DATA_DIR / "pdf_manifest.json"

DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
VECTOR_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="Chat With Multiple PDFs",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Chat With Multiple PDFs")
st.write("Upload PDFs once and chat with them anytime!")

if not GOOGLE_API_KEY:
    st.error("Google API key not found. Please check your .env file.")
    st.stop()


# =========================================
# 2. PDF MANIFEST FUNCTIONS
# =========================================

def load_manifest():

    if MANIFEST_FILE.exists():

        try:
            with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)

                if isinstance(data, dict):
                    return data

        except (json.JSONDecodeError, OSError):
            return {}

    return {}


def save_manifest(manifest):

    with open(MANIFEST_FILE, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

# =========================================
# 2A. CHAT DATABASE FUNCTIONS
# =========================================

def get_db_connection():
    conn = sqlite3.connect(CHAT_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_chat_db():

    with get_db_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id)
                    REFERENCES chats(id)
                    ON DELETE CASCADE
            )
        """)


def create_chat():

    chat_id = str(uuid.uuid4())
    now = datetime.now().isoformat()

    with get_db_connection() as conn:

        conn.execute("""
            INSERT INTO chats (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
        """, (chat_id, "New Chat", now, now))

    return chat_id


def get_all_chats():

    with get_db_connection() as conn:

        rows = conn.execute("""
            SELECT * FROM chats
            ORDER BY updated_at DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_chat_messages(chat_id):

    with get_db_connection() as conn:

        rows = conn.execute("""
            SELECT role, content
            FROM messages
            WHERE chat_id = ?
            ORDER BY id ASC
        """, (chat_id,)).fetchall()

    return [dict(row) for row in rows]


def save_chat_message(chat_id, role, content):

    now = datetime.now().isoformat()

    with get_db_connection() as conn:

        conn.execute("""
            INSERT INTO messages (chat_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
        """, (chat_id, role, content, now))

        conn.execute("""
            UPDATE chats
            SET updated_at = ?
            WHERE id = ?
        """, (now, chat_id))

        # Automatically title the chat from its first question
        if role == "user":

            row = conn.execute("""
                SELECT title FROM chats WHERE id = ?
            """, (chat_id,)).fetchone()

            if row and row["title"] == "New Chat":

                title = content.strip().replace("\n", " ")

                if len(title) > 35:
                    title = title[:35] + "..."

                conn.execute("""
                    UPDATE chats
                    SET title = ?
                    WHERE id = ?
                """, (title, chat_id))


def rename_chat(chat_id, new_title):

    with get_db_connection() as conn:

        conn.execute("""
            UPDATE chats
            SET title = ?, updated_at = ?
            WHERE id = ?
        """, (new_title, datetime.now().isoformat(), chat_id))


def delete_chat(chat_id):

    with get_db_connection() as conn:

        conn.execute("""
            DELETE FROM chats
            WHERE id = ?
        """, (chat_id,))


# Create database tables when the app starts
init_chat_db()



def calculate_hash(file_bytes):

    return hashlib.sha256(file_bytes).hexdigest()


def safe_filename(filename):

    return Path(filename).name


# =========================================
# 3. LOAD EMBEDDING MODEL
# =========================================

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# =========================================
# 4. LOAD CHROMADB
# =========================================

@st.cache_resource
def load_vectorstore():

    return Chroma(
        collection_name="pdf_library",
        persist_directory=str(VECTOR_DIR),
        embedding_function=load_embeddings()
    )


vectorstore = load_vectorstore()


# =========================================
# 5. INITIALIZE GEMINI
# =========================================

@st.cache_resource
def load_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY
    )


llm = load_llm()


# =========================================
# 6. HELPER FUNCTIONS
# =========================================

def extract_text(response):

    content = response.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

            elif isinstance(block, str):
                text_parts.append(block)

        return "\n".join(text_parts).strip()

    return str(content).strip()


def get_chat_history(messages):

    # Exclude the current question
    previous_messages = messages[:-1]

    # Keep last 6 messages
    previous_messages = previous_messages[-6:]

    history = []

    for message in previous_messages:

        role = message["role"]
        content = message["content"]

        history.append(f"{role}: {content}")

    return "\n".join(history)


# =========================================
# 7. PROCESS AND SAVE PDF
# =========================================

def process_pdf(uploaded_file, manifest):

    file_bytes = uploaded_file.getvalue()

    file_hash = calculate_hash(file_bytes)

    # Check duplicate PDF
    if file_hash in manifest:
        return "duplicate"

    original_name = safe_filename(uploaded_file.name)

    saved_name = f"{file_hash[:12]}_{original_name}"

    saved_path = UPLOAD_DIR / saved_name

    # Save original PDF
    with open(saved_path, "wb") as file:
        file.write(file_bytes)

    try:

        # Read PDF
        loader = PyPDFLoader(str(saved_path))

        documents = loader.load()

        if not documents:
            raise ValueError("No readable pages found in this PDF.")

        # Add metadata
        for document in documents:

            document.metadata["source"] = original_name

            document.metadata["file_hash"] = file_hash

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No readable text found in this PDF.")

        # Store embeddings
        vectorstore.add_documents(chunks)

        # Save PDF information
        manifest[file_hash] = {
            "name": original_name,
            "saved_file": saved_name,
            "pages": len(documents),
            "chunks": len(chunks)
        }

        save_manifest(manifest)

        return "success"

    except Exception:

        if saved_path.exists():
            saved_path.unlink()

        raise


# =========================================
# 8. PDF UPLOAD SECTION
# =========================================

st.subheader("📂 Upload Your PDF Files")

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process PDFs", type="primary"):

    if not uploaded_files:

        st.warning("Please upload at least one PDF.")

    else:

        manifest = load_manifest()

        success_count = 0
        duplicate_count = 0

        with st.spinner("Processing PDFs..."):

            for uploaded_file in uploaded_files:

                try:

                    result = process_pdf(uploaded_file, manifest)

                    if result == "success":

                        success_count += 1

                        st.success(
                            f"Saved and processed: {uploaded_file.name}"
                        )

                    elif result == "duplicate":

                        duplicate_count += 1

                        st.info(
                            f"Already saved. Skipping: {uploaded_file.name}"
                        )

                except Exception as error:

                    st.error(
                        f"Could not process {uploaded_file.name}: {error}"
                    )

        st.success(
            f"New PDFs processed: {success_count} | "
            f"Duplicates skipped: {duplicate_count}"
        )


# =========================================
# 9. SHOW SAVED PDF LIBRARY
# =========================================

st.divider()

st.subheader("📚 Your Saved PDF Library")

manifest = load_manifest()

if manifest:

    st.write(f"Total saved PDFs: **{len(manifest)}**")

    for file_hash, details in manifest.items():

        st.write(
            f"📄 **{details['name']}** — "
            f"{details['pages']} pages, "
            f"{details['chunks']} chunks"
        )

else:

    st.info("No PDFs saved yet. Upload your first PDF!")



# =========================================
# 10. MULTIPLE CHAT SESSIONS
# =========================================

# Load all saved chats
chats = get_all_chats()

# Create first chat if database is empty
if not chats:
    new_id = create_chat()
    st.session_state.active_chat_id = new_id
    chats = get_all_chats()

# Check whether active chat still exists
chat_ids = [chat["id"] for chat in chats]

if (
    "active_chat_id" not in st.session_state
    or st.session_state.active_chat_id not in chat_ids
):
    st.session_state.active_chat_id = chats[0]["id"]


# =========================================
# SIDEBAR
# =========================================

with st.sidebar:

    st.title("💬 Chat History")

    # New Chat button
    if st.button("＋ New Chat", use_container_width=True):

        new_id = create_chat()

        st.session_state.active_chat_id = new_id

        st.rerun()

    st.divider()

    # Get latest chat list
    chats = get_all_chats()

    chat_ids = [chat["id"] for chat in chats]

    chat_titles = {
        chat["id"]: chat["title"]
        for chat in chats
    }

    # Find active chat index
    active_index = chat_ids.index(
        st.session_state.active_chat_id
    )

    # Select an existing conversation
    selected_chat = st.selectbox(
        "Your Conversations",
        options=chat_ids,
        index=active_index,
        format_func=lambda chat_id: chat_titles[chat_id]
    )

    st.session_state.active_chat_id = selected_chat

    st.divider()

    # Rename current chat
    with st.expander("✏️ Rename Chat"):

        new_title = st.text_input(
            "Enter new chat name",
            key=f"rename_{selected_chat}"
        )

        if st.button("Save Name", key="save_rename"):

            if new_title.strip():

                rename_chat(
                    selected_chat,
                    new_title.strip()
                )

                st.success("Chat renamed!")

                st.rerun()

            else:

                st.warning("Please enter a chat name.")

    # Delete current chat
    with st.expander("🗑️ Delete Chat"):

        st.warning(
            "Deleting a chat will permanently delete its messages."
        )

        if st.button(
            "Delete This Chat",
            key="delete_chat",
            type="primary"
        ):

            delete_chat(selected_chat)

            remaining_chats = get_all_chats()

            if remaining_chats:

                st.session_state.active_chat_id = (
                    remaining_chats[0]["id"]
                )

            else:

                st.session_state.active_chat_id = create_chat()

            st.rerun()


# =========================================
# 11. DISPLAY CURRENT CHAT
# =========================================

active_chat_id = st.session_state.active_chat_id

# Load messages from SQLite
st.session_state.messages = get_chat_messages(
    active_chat_id
)

# Find current chat title
current_chat = next(
    chat for chat in get_all_chats()
    if chat["id"] == active_chat_id
)

st.divider()

st.subheader(f"💬 {current_chat['title']}")

# Display saved messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =========================================
# 12. QUESTION INPUT
# =========================================

question = st.chat_input(
    "Ask a question about your saved PDFs..."
)


if question:

    # Save user question in session and database
    user_message = {
        "role": "user",
        "content": question
    }

    st.session_state.messages.append(user_message)

    save_chat_message(
        active_chat_id,
        "user",
        question
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Understanding your question..."):

            try:

                # STEP 1: GET PREVIOUS CHAT HISTORY

                chat_history = get_chat_history(
                    st.session_state.messages
                )


                # STEP 2: REWRITE FOLLOW-UP QUESTION

                if chat_history:

                    rewrite_prompt = f"""
You are a question rewriting assistant for a PDF chatbot.

Convert the latest question into a complete standalone
search question using conversation history.

Resolve references such as it, they, this, that,
first function and second function.

Rules:
1. Preserve the user's meaning.
2. Do not answer the question.
3. Do not invent information.
4. Return only the rewritten question.

Conversation History:
{chat_history}

Latest User Question:
{question}

Standalone Search Question:
"""

                    rewrite_response = llm.invoke(rewrite_prompt)

                    search_query = extract_text(rewrite_response)

                    if not search_query:
                        search_query = question

                else:

                    search_query = question


                # STEP 3: SEARCH CHROMADB

                results = vectorstore.similarity_search(
                    search_query,
                    k=4
                )


                if not results:

                    answer = (
                        "I could not find relevant information "
                        "in your saved PDFs."
                    )

                else:

                    # STEP 4: PREPARE PDF CONTEXT

                    context_parts = []

                    for document in results:

                        source = document.metadata.get(
                            "source", "Unknown"
                        )

                        page_number = (
                            document.metadata.get("page", 0) + 1
                        )

                        context_parts.append(
                            f"""
Source: {source}
Page Number: {page_number}

Content:
{document.page_content}
"""
                        )

                    context = "\n\n".join(context_parts)


                    # STEP 5: GENERATE ANSWER

                    prompt = f"""
You are a helpful AI assistant for a Multiple PDF
Question Answering System.

Answer using the provided PDF context.

PREVIOUS CONVERSATION:
{chat_history}

CURRENT USER QUESTION:
{question}

REWRITTEN SEARCH QUESTION:
{search_query}

PDF CONTEXT:
{context}

IMPORTANT RULES:

1. Use PDF context as the primary source.
2. Understand follow-up questions.
3. Answer in simple and clear language.
4. Explain technical topics step by step.
5. General examples are allowed when clearly labelled
   as not directly mentioned in the PDF.
6. Never invent PDF facts.
7. If information is unavailable, say:
   "I could not find this information in the PDFs."
8. Do not invent source names or page numbers.
9. Do not add a separate Sources section.
10. Keep the answer relevant.

Now answer the user's question.
"""

                    response = llm.invoke(prompt)

                    answer = extract_text(response)


                    # STEP 6: ADD SOURCE CITATIONS

                    citations = set()

                    for document in results:

                        source = document.metadata.get(
                            "source", "Unknown"
                        )

                        page_number = (
                            document.metadata.get("page", 0) + 1
                        )

                        citations.add(
                            f"{source} (Page {page_number})"
                        )

                    if citations:

                        answer += (
                            "\n\n**Sources:** "
                            + ", ".join(sorted(citations))
                        )


            except Exception as error:

                answer = f"Something went wrong: {error}"


            # Display assistant response
            st.markdown(answer)


    # Save assistant response in SQLite
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    save_chat_message(
        active_chat_id,
        "assistant",
        answer
    )
