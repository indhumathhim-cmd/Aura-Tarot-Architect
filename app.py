import streamlit as st
import os
import html
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

# Load environment variables
load_dotenv()

# --- 1. THE UI & COLOURFUL CSS ---
st.set_page_config(page_title="Aura Tarot Architect", page_icon="🔮", layout="wide")

st.markdown("""
    <style>
    :root {
        --font-main: #f8fafc;
        --font-muted: #cbd5e1;
        --font-heading: #f472b6;
        --font-accent: #67e8f9;
    }

    /* Colorful animated mystic background */
    .stApp {
        background:
            radial-gradient(circle at 10% 10%, rgba(244, 114, 182, 0.22), transparent 28%),
            radial-gradient(circle at 85% 20%, rgba(103, 232, 249, 0.20), transparent 30%),
            radial-gradient(circle at 20% 80%, rgba(167, 139, 250, 0.18), transparent 26%),
            linear-gradient(160deg, #0b1020 0%, #161531 45%, #1a1030 100%);
        color: var(--font-main);
        position: relative;
        overflow-x: hidden;
    }

    .stApp::before {
        content: "";
        position: fixed;
        inset: -25% -25%;
        background:
            radial-gradient(circle, rgba(251, 191, 36, 0.12) 0%, transparent 45%),
            radial-gradient(circle, rgba(34, 211, 238, 0.12) 0%, transparent 40%),
            radial-gradient(circle, rgba(236, 72, 153, 0.11) 0%, transparent 42%);
        background-size: 38% 38%, 35% 35%, 40% 40%;
        background-position: 8% 15%, 82% 25%, 45% 82%;
        filter: blur(8px);
        animation: auraFloat 18s ease-in-out infinite alternate;
        pointer-events: none;
        z-index: 0;
    }

    .stApp > * {
        position: relative;
        z-index: 1;
    }

    .shooting-stars {
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }

    .shooting-star {
        position: absolute;
        width: 140px;
        height: 2px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgba(255, 255, 255, 0.95), rgba(255, 255, 255, 0));
        filter: drop-shadow(0 0 6px rgba(255, 255, 255, 0.55));
        transform: rotate(-24deg);
        opacity: 0;
        animation-name: shootingStar;
        animation-timing-function: linear;
        animation-iteration-count: infinite;
    }

    .shooting-star:nth-child(1) { top: 8%; left: 72%; animation-duration: 7s; animation-delay: 0s; }
    .shooting-star:nth-child(2) { top: 18%; left: 58%; animation-duration: 8.5s; animation-delay: 1.4s; }
    .shooting-star:nth-child(3) { top: 28%; left: 80%; animation-duration: 6.8s; animation-delay: 2.6s; }
    .shooting-star:nth-child(4) { top: 36%; left: 65%; animation-duration: 9.2s; animation-delay: 0.9s; }
    .shooting-star:nth-child(5) { top: 14%; left: 86%; animation-duration: 7.7s; animation-delay: 3.3s; }
    .shooting-star:nth-child(6) { top: 24%; left: 92%; animation-duration: 8.8s; animation-delay: 4.2s; }

    @keyframes auraFloat {
        0% { transform: translate3d(0, 0, 0) scale(1); }
        100% { transform: translate3d(2%, -2%, 0) scale(1.04); }
    }

    @keyframes shootingStar {
        0% {
            transform: translate3d(0, 0, 0) rotate(-24deg);
            opacity: 0;
        }
        8% { opacity: 1; }
        26% {
            transform: translate3d(-420px, 220px, 0) rotate(-24deg);
            opacity: 0;
        }
        100% {
            transform: translate3d(-420px, 220px, 0) rotate(-24deg);
            opacity: 0;
        }
    }

    /* Main text and headings */
    .stApp p, .stApp label, .stApp li, .stApp span { color: var(--font-main); }
    .stApp h1, .stApp h2, .stApp h3 { color: var(--font-heading); }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    [data-testid="stSidebar"] * { color: var(--font-muted); }
    
    /* Neon glowing headers */
    .mystic-header { color: var(--font-heading); font-family: 'Georgia', serif; }

    .hero-banner {
        border-radius: 18px;
        padding: 26px 24px;
        margin-bottom: 18px;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background:
            linear-gradient(to top, rgba(12, 10, 28, 0.82), rgba(12, 10, 28, 0.45)),
            url("https://images.unsplash.com/photo-1518709268805-4e9042af2176?auto=format&fit=crop&w=1200&q=80");
        background-size: cover;
        background-position: center;
        box-shadow: 0 12px 30px rgba(76, 29, 149, 0.30);
    }

    .hero-title {
        margin: 0;
        color: #f9a8d4;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.45);
        font-size: 2rem;
    }

    .hero-subtitle {
        margin: 8px 0 0;
        color: #e2e8f0;
        font-size: 1rem;
    }
    
    /* Floating Card styling for AI responses */
    .tarot-card {
        background: linear-gradient(145deg, #1c2128, #222a35);
        border: 1px solid #30363d;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 15px;
        border-left: 5px solid var(--font-accent);
        color: var(--font-main);
        box-shadow: 0 8px 24px rgba(5, 217, 232, 0.12);
    }

    .tarot-card-header {
        display: flex;
        align-items: center;
        gap: 10px;
        font-weight: 700;
        color: #f9a8d4;
        margin-bottom: 14px;
        font-size: 1.05rem;
    }

    .tarot-card-body {
        display: grid;
        gap: 10px;
    }

    .tarot-section {
        background: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 10px 12px;
    }

    .tarot-section-icon {
        margin-right: 8px;
        color: #fde68a;
    }

    .tarot-section-text {
        color: #e2e8f0;
        line-height: 1.6;
    }

    /* Chat input colors */
    [data-testid="stChatInput"] input {
        color: var(--font-main) !important;
        background-color: #111827;
    }
    [data-testid="stChatInput"] input::placeholder { color: var(--font-muted); }

    /* Sidebar controls readability */
    [data-testid="stSidebar"] button,
    [data-testid="stSidebar"] button p,
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="select"] div {
        color: #000000 !important;
    }
    
    /* Highlight elements */
    .element-fire { color: #ff7b72; font-weight: bold; }
    .element-water { color: #79c0ff; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. THE RAG BRAIN ---
@st.cache_resource
def initialize_knowledge_base():
    # Load the highly structured text file you created
    loader = TextLoader("data/tarot_core_knowledge.txt", encoding="utf-8")
    documents = loader.load()
    
    # Split exactly at the card headers to prevent mixing up cards
    text_splitter = CharacterTextSplitter(separator="\n## CARD: ", chunk_size=500, chunk_overlap=0)
    chunks = text_splitter.split_documents(documents)
    
    # Create the FAISS Vector Database
    embeddings = OpenAIEmbeddings()
    vector_db = FAISS.from_documents(chunks, embeddings)
    return vector_db


def format_tarot_response(answer_text):
    symbols = ["✨", "🌙", "🔮", "🕯️", "🌟", "🪷"]
    paragraphs = [p.strip() for p in answer_text.split("\n\n") if p.strip()]

    if not paragraphs:
        paragraphs = [answer_text.strip() or "The cards are quiet right now. Ask again with intention."]

    decorated_sections = []
    for idx, para in enumerate(paragraphs):
        icon = symbols[idx % len(symbols)]
        safe_para = html.escape(para).replace("\n", "<br>")
        decorated_sections.append(
            f"<div class='tarot-section'><span class='tarot-section-icon'>{icon}</span>"
            f"<span class='tarot-section-text'>{safe_para}</span></div>"
        )

    body_html = "".join(decorated_sections)
    return (
        "<div class='tarot-card'>"
        "<div class='tarot-card-header'>🃏 Arcana Message • Your Reading</div>"
        f"<div class='tarot-card-body'>{body_html}</div>"
        "</div>"
    )

# --- 3. THE MYSTIC PERSONA ---
prompt_template = ChatPromptTemplate.from_template("""
You are the 'Aura Architect,' a master Tarot Reader. 
Use the following pieces of retrieved knowledge to provide a soulful reading.
If the context doesn't contain the answer, use your wisdom to guide the user.

Context from the Grimoire:
{context}

User's Query: {input}

Provide your reading with elegance, separating your thoughts into clear, readable paragraphs.
""")

# --- 4. DASHBOARD LAYOUT ---
# Sidebar (Like the left panel in your reference image)
with st.sidebar:
    st.markdown("<h2 class='mystic-header'>🌿 The Aura Architect</h2>", unsafe_allow_html=True)
    st.write("Build your spiritual ecosystem.")
    st.divider()
    st.markdown("### 🎴 Deck Settings")
    spread = st.selectbox("Choose a Spread", ["Single Card Insight", "Past/Present/Future", "Celtic Cross"])
    if st.button("Shuffle Deck"):
        st.session_state.messages = []
        st.rerun()

# Main Area
st.markdown(
    """
    <div class="shooting-stars">
        <span class="shooting-star"></span>
        <span class="shooting-star"></span>
        <span class="shooting-star"></span>
        <span class="shooting-star"></span>
        <span class="shooting-star"></span>
        <span class="shooting-star"></span>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero-banner">
        <h1 class="hero-title">🔮 Ask the Tarot Master a Question</h1>
        <p class="hero-subtitle">The cosmic veil is open. Ask with intention and receive your guidance.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Initialize the AI Brain quietly in the background
with st.spinner("Aligning the energies..."):
    vector_store = initialize_knowledge_base()

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

if prompt := st.chat_input("What guidance do you seek today?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Consulting the Arcana..."):
            llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            
            document_chain = create_stuff_documents_chain(llm, prompt_template)
            retrieval_chain = create_retrieval_chain(retriever, document_chain)
            
            response = retrieval_chain.invoke({"input": prompt})
            
            # Wrap the answer in a decorated tarot card
            formatted_answer = format_tarot_response(response["answer"])
            st.markdown(formatted_answer, unsafe_allow_html=True)
            
    st.session_state.messages.append({"role": "assistant", "content": formatted_answer})