import streamlit as st
import asyncio
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
from chunker import load_knowledge_base, chunk_text
from embeddings import embed_multiple_chunks
from vectorstore import add_documents
from agent import agent

current_dir = Path(__file__).parent
images_dir = current_dir / "images"

NED_AVATAR = str(images_dir / "ned.png")
FREN_AVATAR = str(images_dir / "fren.jpg")
PAGE_ICON = str(images_dir / "pagelogo.jpeg")
st.set_page_config(
    page_title="The Pilots Knowledge Base",
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .stApp,
    .stApp > header,
    .stApp > div,
    .main,
    .main .block-container,
    section[data-testid="stSidebar"],
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stBottomBlockContainer"],
    [data-testid="stBottom"] {
        background-color: #000000 !important;
        color: #e0e0e0 !important;
    }

    .main-header {
        text-align: center;
        color: #ed1c24;
        margin-bottom: 2rem;
        font-family: monospace;
        letter-spacing: 0.15em;
        text-transform: uppercase;
    }

    .stChatMessage,
    [data-testid="stChatMessage"] {
        background-color: #111111 !important;
        border: 1px solid #222222 !important;
        color: #e0e0e0 !important;
    }

    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] textarea,
    .stChatInput,
    .stChatInput textarea,
    .stChatInputContainer,
    [data-testid="stChatInputContainer"] {
        background-color: #000000 !important;
        color: #e0e0e0 !important;
        border-color: #333333 !important;
    }

    [data-testid="stChatInput"] textarea {
        background-color: #111111 !important;
        color: #e0e0e0 !important;
        border: 1px solid #333333 !important;
        caret-color: #ed1c24 !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #666666 !important;
    }

    [data-testid="stChatInput"] button {
        background-color: #ed1c24 !important;
        color: #000000 !important;
    }

    .streamlit-expanderHeader,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] {
        color: #999999 !important;
        background-color: #111111 !important;
    }

    [data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
        background-color: #0a0a0a !important;
        color: #999999 !important;
    }

    .stSpinner > div,
    .stSpinner p {
        color: #ed1c24 !important;
    }

    hr {
        border-color: #222222 !important;
    }

    [data-testid="stNotification"] {
        background-color: #111111 !important;
        color: #e0e0e0 !important;
    }

    .sticky-footer {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        text-align: center;
        padding: 0.8rem;
        color: #f7e600;
        font-size: 0.85rem;
        font-family: monospace;
        letter-spacing: 0.1em;
        border-top: 1px solid #222222;
        background-color: #000000;
        z-index: 999;
    }

    .main .block-container {
        padding-bottom: 5rem;
    }

    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #000000;
    }
    ::-webkit-scrollbar-thumb {
        background: #333333;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #ed1c24;
    }

    .stMarkdown, .stMarkdown p, .stText {
        color: #e0e0e0 !important;
    }

    [data-testid="stToolbar"] {
        background-color: #000000 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>The Pilots Knowledge Base</h1>", unsafe_allow_html=True)

if "kb_loaded" not in st.session_state:
    st.session_state.kb_loaded = False

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "ned", "content": "hi, fren! my name is ned, and i'm here to answer your questions about the pilots."}
    ]
if not st.session_state.kb_loaded:
    with st.spinner("Ned is entering the chat..."):
        file_path = current_dir.parent / "top_kb.txt"
        kb_text = load_knowledge_base(str(file_path))
        chunks = chunk_text(kb_text)
        chunk_texts = [c.chunk_text for c in chunks]
        chunk_ids = [c.chunk_id for c in chunks]
        embeddings = asyncio.run(embed_multiple_chunks(chunk_texts))
        add_documents(chunk_ids, chunk_texts, embeddings)
        st.session_state.kb_loaded = True

for msg in st.session_state.messages:
    avatar = NED_AVATAR if msg["role"] == "ned" else FREN_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        st.write(msg["content"])
        if msg.get("source_chunk_id"):
            with st.expander("Source Information"):
                st.write(f"**Chunk ID:** {msg['source_chunk_id']}")
                st.write(f"**Snippet:**\n{msg['source_snippet']}")

if user_input := st.chat_input(".e.g who's tyler and josh?"):
    with st.chat_message("fren", avatar=FREN_AVATAR):
        st.write(user_input)

    with st.chat_message("ned", avatar=NED_AVATAR):
        with st.spinner("ned is typing..."):
            result = asyncio.run(agent.run(user_input))
        st.write(result.output.answer)
        with st.expander("Source Information"):
            st.write(f"**Chunk ID:** {result.output.source_chunk_id}")
            st.write(f"**Snippet:**\n{result.output.source_snippet}")

    st.session_state.messages.append({"role": "fren", "content": user_input})
    st.session_state.messages.append({
        "role": "ned",
        "content": result.output.answer,
        "source_chunk_id": result.output.source_chunk_id,
        "source_snippet": result.output.source_snippet
    })

st.markdown("""
    <div class="sticky-footer">
        The Pilots Knowledge Base | Built with Pydantic & Streamlit
    </div>
""", unsafe_allow_html=True)