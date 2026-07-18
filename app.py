import streamlit as st
import pandas as pd
import requests
import base64
from sklearn.metrics.pairwise import cosine_similarity
from answer import generate_answer, generate_answer_stream

def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

LOGO_BASE64 = get_base64_image("assets/logo.png")

# =====================================================
# Configuration
# =====================================================

EMBEDDINGS_FILE = "embeddings_overlap.pkl"
EMBEDDING_MODEL = "bge-m3"
TOP_K = 5


# =====================================================
# Page Config
# =====================================================

st.set_page_config(
    page_title="Recall",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# Custom CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}

.stApp {
    background: #09090B;
}

#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }

/* Main container */
.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 5rem;
}

/* ===========================
   SIDEBAR
   =========================== */
section[data-testid="stSidebar"] {
    background: #111113;
    border-right: 1px solid #1f1f22;
}
section[data-testid="stSidebar"] h1 {
    color: #FAFAFA;
    font-size: 24px;
    font-weight: 600;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #FAFAFA;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li {
    color: #A1A1AA;
    font-size: 14px;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.4rem !important;
}
[data-testid="stSidebar"] .stRadio {
    margin-top: 0px !important;
}
.sidebar-header {
    color: #71717A;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 24px;
    margin-bottom: 12px;
}
.sidebar-stat {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #A1A1AA;
    font-size: 13px;
    margin-bottom: 10px;
}
.sidebar-stat b {
    color: #E4E4E7;
    font-weight: 500;
}
.sidebar-stat-label {
    display: flex;
    align-items: center;
    gap: 6px;
}
hr {
    border-color: #1f1f22 !important;
    margin: 1.5rem 0 !important;
}
[data-testid="stSidebarNav"] {
    display: none !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] > div > div {
    padding-top: 0 !important;
}

/* ===========================
   HEADER
   =========================== */
[data-testid="stHeader"]::before {
    content: "";
    position: absolute;
    left: 64px;
    top: 15px;
    width: 28px;
    height: 28px;
}
[data-testid="stHeader"]::after {
    content: "Recall";
    position: absolute;
    left: 104px;
    top: 18px;
    color: #FAFAFA;
    font-size: 18px;
    font-weight: 600;
    line-height: 1;
}
.app-title, .subtitle {
    display: none;
}

/* ===========================
   WELCOME
   =========================== */
.welcome {
    text-align: center;
    padding-top: 8vh;
    padding-bottom: 16px;
    animation: fadeIn 0.5s ease;
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0% { opacity: 0.5; transform: scale(0.95); }
    50% { opacity: 1; transform: scale(1.05); }
    100% { opacity: 0.5; transform: scale(0.95); }
}
.welcome h2 {
    color: #FFFFFF;
    font-size: 32px;
    font-weight: 600;
    margin-bottom: 8px;
    letter-spacing: -0.01em;
}
.welcome p {
    color: #A1A1AA;
    font-size: 15px;
    margin-bottom: 32px;
}
/* Custom Button Styles */
[data-testid="stSidebar"] button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    color: #E4E4E7;
    text-align: left;
    justify-content: flex-start;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 14px;
    box-shadow: none;
    border-radius: 8px;
    transition: all 0.2s;
}
[data-testid="stSidebar"] button[kind="secondary"] p {
    text-align: left;
    margin: 0;
}
[data-testid="stSidebar"] button[kind="secondary"] div {
    display: flex;
    justify-content: flex-start;
}
[data-testid="stSidebar"] button[kind="secondary"]:hover,
[data-testid="stSidebar"] button[kind="secondary"]:active,
[data-testid="stSidebar"] button[kind="secondary"]:focus {
    color: #FAFAFA;
    background: rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.2);
}
[data-testid="stSidebar"] button[kind="primary"] {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    color: #FAFAFA;
    border-radius: 12px;
}
[data-testid="stSidebar"] button[kind="primary"]:hover {
    background: rgba(255, 255, 255, 0.1);
    border-color: rgba(255, 255, 255, 0.2);
}

.block-container button[kind="secondary"] {
    background: #18181b;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    color: #E4E4E7;
    min-height: 46px;
    padding: 8px 16px;
    font-size: 14px;
    font-weight: 500;
    transition: all 0.2s ease;
}
.block-container button[kind="secondary"]:hover,
.block-container button[kind="secondary"]:active,
.block-container button[kind="secondary"]:focus {
    background: #27272a;
    border-color: rgba(255, 255, 255, 0.15);
    color: #FAFAFA;
    transform: translateY(-1px);
}

/* ===========================
   CHAT BUBBLES
   =========================== */
.user-row {
    display: flex;
    justify-content: flex-end;
    margin: 24px 0;
}
.user-bubble {
    background: #1f1f22;
    color: #FAFAFA;
    padding: 12px 16px;
    border-radius: 16px 16px 4px 16px;
    max-width: 80%;
    line-height: 1.6;
    font-size: 15px;
}
.assistant-row {
    display: flex;
    justify-content: flex-start;
    margin: 24px 0;
}
.assistant-content {
    display: flex;
    flex-direction: column;
    max-width: 100%;
    color: #E4E4E7;
    font-size: 15px;
    line-height: 1.7;
}
.assistant-label {
    display: flex;
    align-items: center;
    gap: 12px;
    color: #FAFAFA;
    font-weight: 600;
    margin-bottom: 8px;
    font-size: 14px;
}
.assistant-icon {
    width: 28px;
    height: 28px;
    background: transparent;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
}
.assistant-icon img {
    width: 28px;
    height: 28px;
}
.assistant-answer {
    color: #E4E4E7;
    font-size: 15px;
    line-height: 1.75;
}

/* ===========================
   SOURCE CARD
   =========================== */
.source-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-top: 16px;
    padding: 4px 12px 4px 6px;
    background: transparent;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    width: fit-content;
    transition: all 0.2s ease;
    cursor: default;
}
.source-tag:hover {
    background: rgba(255, 255, 255, 0.03);
    border-color: rgba(255, 255, 255, 0.2);
}
.source-icon-wrapper {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    background: rgba(139, 92, 246, 0.15);
    border-radius: 50%;
    color: #C4B5FD;
}
.source-icon-wrapper svg {
    width: 10px;
    height: 10px;
}
.source-title {
    font-weight: 500;
    color: #E4E4E7;
    font-size: 13px;
}
.source-time {
    color: #A1A1AA;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
}

/* ===========================
   INPUT
   =========================== */
.stChatInputContainer textarea {
    min-height: 48px !important;
}
.stChatInputContainer {
    border-top: none;
    padding-bottom: 2rem !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<style>
[data-testid="stHeader"]::before {{
    background-image: url("data:image/png;base64,{LOGO_BASE64}");
    background-size: contain;
    background-repeat: no-repeat;
}}
</style>
""", unsafe_allow_html=True)


# =====================================================
# Helper Functions
# =====================================================

def create_embedding(text):
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": text
        }
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def format_timestamp(seconds):
    seconds = int(seconds)
    minutes = seconds // 60
    remaining = seconds % 60
    return f"{minutes:02d}:{remaining:02d}"


def answer_is_refusal(answer):
    answer_lower = answer.lower()
    refusal_phrases = [
        "could not find",
        "couldn't find",
        "not enough information",
        "not covered",
        "not in the provided course material",
        "no relevant source",
        "does not provide"
    ]
    return any(phrase in answer_lower for phrase in refusal_phrases)


# =====================================================
# Load Embeddings
# =====================================================

@st.cache_resource
def load_embeddings():
    return pd.read_pickle(EMBEDDINGS_FILE)


# =====================================================
# Retrieval
# =====================================================

def retrieve_context(query, df):
    query_embedding = create_embedding(query)
    all_embeddings = df["embedding"].tolist()

    scores = cosine_similarity([query_embedding], all_embeddings)[0]

    top_indices = scores.argsort()[-TOP_K:][::-1]

    best_idx   = top_indices[0]
    best_score = scores[best_idx]
    best_row   = df.iloc[best_idx]

    video_number = best_row["number"]
    title        = best_row["title"]

    start_idx = max(0, best_idx - 2)
    end_idx   = min(len(df), best_idx + 3)

    context_parts = []
    valid_rows    = []

    for i in range(start_idx, end_idx):
        row = df.iloc[i]
        if row["number"] == video_number:
            context_parts.append(row["text"])
            valid_rows.append(row)

    # Safety fallback
    if len(valid_rows) == 0:
        context_parts = [best_row["text"]]
        valid_rows    = [best_row]

    context    = "\n\n".join(context_parts)
    start_time = min(row["start"] for row in valid_rows)
    end_time   = max(row["end"]   for row in valid_rows)

    return context, title, start_time, end_time, best_score


# =====================================================
# Load Data
# =====================================================

df = load_embeddings()

video_count = df["number"].nunique()
chunk_count = len(df)


# =====================================================
# Session State
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =====================================================
# Sidebar
# =====================================================

clicked_suggestion = None

with st.sidebar:
    st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 12px; margin-top: 16px; margin-bottom: 8px;">
            <img src="data:image/png;base64,{LOGO_BASE64}" width="32" height="32" style="object-fit: contain;">
        </div>
        <div style="color: #71717A; font-size: 13px; margin-bottom: 8px;">AI-Powered Course Assistant</div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='sidebar-header'>Courses</div>", unsafe_allow_html=True)
    courses = ["Web Development"]
    st.radio("Select Course", courses, label_visibility="collapsed", key="selected_course")
    if st.button("Add Course", use_container_width=True):
        st.toast("Course import coming soon.", icon="🚧")

    st.divider()
    
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("<div class='sidebar-header'>Example Questions</div>", unsafe_allow_html=True)
    if st.button("What are semantic tags?", use_container_width=True, key="sq1"): clicked_suggestion = "What are semantic tags?"
    if st.button("Explain margin and padding.", use_container_width=True, key="sq2"): clicked_suggestion = "Explain margin and padding."
    if st.button("What are inline elements?", use_container_width=True, key="sq3"): clicked_suggestion = "What are inline elements?"
    if st.button("Explain CSS Box Model.", use_container_width=True, key="sq4"): clicked_suggestion = "Explain CSS Box Model."
    if st.button("What are inline and block elements in HTML?", use_container_width=True, key="sq5"): clicked_suggestion = "What are inline and block elements in HTML?"

    recents_container = st.container()

    st.divider()

    st.markdown("<div class='sidebar-header'>Knowledge Base</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='sidebar-stat'><div class='sidebar-stat-label'><svg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><polygon points='23 7 16 12 23 17 23 7'></polygon><rect x='1' y='5' width='15' height='14' rx='2' ry='2'></rect></svg><span>Videos</span></div><b>{video_count}</b></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='sidebar-stat'><div class='sidebar-stat-label'><svg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><rect width='18' height='18' x='3' y='3' rx='2'></rect><path d='M3 9h18'></path><path d='M9 21V9'></path></svg><span>Chunks</span></div><b>{chunk_count}</b></div>", unsafe_allow_html=True)

    st.markdown("<div class='sidebar-header'>Models</div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-stat'><span>Embedding</span><b>BGE-M3</b></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-stat'><span>LLM</span><b>Llama 3.2 3B</b></div>", unsafe_allow_html=True)

    st.divider()
    st.caption("Runs locally using Ollama")


# =====================================================
# Welcome Screen
# =====================================================

welcome_placeholder = st.empty()
if len(st.session_state.messages) == 0:
    with welcome_placeholder.container():
        st.markdown(
            f"""
<div class="welcome">
    <div style="display: flex; justify-content: center; margin-bottom: 24px;">
        <img src="data:image/png;base64,{LOGO_BASE64}" width="72" height="72" style="object-fit: contain;">
    </div>
    <h2>Ask anything about your course.</h2>
    <p>Search your indexed lectures and get answers with source citations.</p>
</div>
""",
            unsafe_allow_html=True
        )

        st.markdown("<div style='max-width: 600px; margin: auto;'>", unsafe_allow_html=True)
        col1, col2 = st.columns(2, gap="small")
        with col1:
            if st.button("Semantic Tags", use_container_width=True, key="mq1"): clicked_suggestion = "What are semantic tags?"
            if st.button("Margin vs Padding", use_container_width=True, key="mq3"): clicked_suggestion = "Explain margin and padding."
        with col2:
            if st.button("CSS Box Model", use_container_width=True, key="mq2"): clicked_suggestion = "Explain CSS Box Model."
            if st.button("Image Tag", use_container_width=True, key="mq4"): clicked_suggestion = "What is the image tag?"
        st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# Render Helpers
# =====================================================

def render_source(title, timestamp):
    return f"""
<div class="source-tag">
<div class="source-icon-wrapper">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
</div>
<div>
<span class="source-title">{title}</span>
<span style="margin: 0 6px; color: #71717A;">•</span>
<span class="source-time">{timestamp}</span>
</div>
</div>
"""

def render_user(message):
    st.markdown(
        f"""
<div class="user-row">
<div class="user-bubble">{message}</div>
</div>
""",
        unsafe_allow_html=True
    )

def render_assistant(message, show_source=False, title="", timestamp="", container=None):
    if container is None:
        import streamlit as st
        container = st
        
    source_html = render_source(title, timestamp) if show_source else ""

    container.markdown(
        f"""
<div class="assistant-row">
<div class="assistant-content">
<div class="assistant-label">
<div class="assistant-icon">
<img src="data:image/png;base64,{LOGO_BASE64}" width="28" height="28" style="object-fit: contain;">
</div>
Recall
</div>
<div class="assistant-answer">{message}</div>
{source_html}
</div>
</div>
""",
        unsafe_allow_html=True
    )


# =====================================================
# Display Previous Messages
# =====================================================

for msg in st.session_state.messages:
    if msg["role"] == "user":
        render_user(msg["content"])
    else:
        render_assistant(
            message=msg["content"],
            show_source=msg.get("show_source", False),
            title=msg.get("title", ""),
            timestamp=msg.get("timestamp", "")
        )


# =====================================================
# Chat Input
# =====================================================

query = st.chat_input("Ask anything about the course...")


# =====================================================
# Handle User Query
# =====================================================

if "clicked_recent" in st.session_state:
    query = st.session_state.clicked_recent
    del st.session_state.clicked_recent
elif clicked_suggestion:
    query = clicked_suggestion

if query:
    welcome_placeholder.empty()
    # Save and display user message
    st.session_state.messages.append({"role": "user", "content": query})
    render_user(query)

    # Reserve a placeholder so the assistant response appears immediately
    # below the user bubble without a page jump
    assistant_placeholder = st.empty()

    loading_placeholder = st.empty()
    loading_placeholder.markdown(f"""
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 24px; padding-left: 16px;">
            <img src="data:image/png;base64,{LOGO_BASE64}" width="20" height="20" style="object-fit: contain; animation: pulse 1.5s infinite;">
            <span style="color: #E4E4E7; font-size: 15px; font-weight: 500;">Recall is searching your lectures...</span>
        </div>
    """, unsafe_allow_html=True)
    
    context, title, start_time, end_time, score = retrieve_context(query, df)
    loading_placeholder.empty()
        
    answer = ""
    try:
        # Show the empty bubble with a cursor immediately while Ollama thinks!
        render_assistant(message="▌", show_source=False, container=assistant_placeholder)
        
        for chunk in generate_answer_stream(query, context, title, start_time, end_time):
            answer += chunk
            render_assistant(
                message=answer + "▌",
                show_source=False,
                container=assistant_placeholder
            )
    except Exception as e:
        answer = generate_answer(query, context, title, start_time, end_time)

    is_refusal  = answer_is_refusal(answer)
    show_source = not is_refusal

    if show_source:
        timestamp = f"{format_timestamp(start_time)} - {format_timestamp(end_time)}"
    else:
        timestamp = ""
        title     = ""

    render_assistant(
        message=answer.strip(),
        show_source=show_source,
        title=title,
        timestamp=timestamp,
        container=assistant_placeholder
    )

    # Persist to session state
    st.session_state.messages.append({
        "role":        "assistant",
        "content":     answer.strip(),
        "show_source": show_source,
        "title":       title,
        "timestamp":   timestamp,
        "score":       round(score, 2)
    })


# =====================================================
# Footer Padding
# =====================================================

st.markdown("<br><br>", unsafe_allow_html=True)





# =====================================================
# Render Recents (Deferred)
# =====================================================

with recents_container:
    user_queries = []
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "user" and msg["content"] not in user_queries:
            user_queries.append(msg["content"])

    if user_queries:
        st.markdown("<div class='sidebar-header'>Recents</div>", unsafe_allow_html=True)
        for i, q in enumerate(user_queries):
            short_q = q if len(q) < 32 else q[:29] + "..."
            if st.button(short_q, use_container_width=True, key=f"hq_{i}"):
                st.session_state.clicked_recent = q
                st.rerun()


# =====================================================
# Utility Helpers (future use)
# =====================================================

def similarity_color(score):
    if score >= 0.80:
        return "🟢"
    elif score >= 0.65:
        return "🟡"
    return "🔴"
