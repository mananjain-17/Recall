# import streamlit as st
# import pandas as pd
# import requests
# from sklearn.metrics.pairwise import cosine_similarity

# from answer import generate_answer


# # =====================================================
# # Configuration
# # =====================================================

# EMBEDDINGS_FILE = "embeddings_overlap.pkl"
# EMBEDDING_MODEL = "bge-m3"
# TOP_K = 5


# # =====================================================
# # Page Config
# # =====================================================

# st.set_page_config(
#     page_title="Recall",
#     page_icon="📚",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )


# # =====================================================
# # Custom CSS
# # =====================================================

# st.markdown("""
# <style>

# @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

# html, body, [class*="css"]{
#     font-family:'Inter',sans-serif;
# }

# .stApp{
#     background:#0F1117;
# }

# /* Hide Streamlit menu */

# #MainMenu{
#     visibility:hidden;
# }

# footer{
#     visibility:hidden;
# }

# header{
#     visibility:hidden;
# }

# /* Main container */

# .block-container{
#     max-width:1200px;
#     padding-top:2rem;
#     padding-bottom:2rem;
# }


# /* ===========================
# SIDEBAR
# =========================== */

# section[data-testid="stSidebar"]{
#     background:#171923;
#     border-right:1px solid #262A35;
# }

# section[data-testid="stSidebar"] h1{
#     color:white;
#     font-size:32px;
# }

# section[data-testid="stSidebar"] h2,
# section[data-testid="stSidebar"] h3{
#     color:white;
# }

# section[data-testid="stSidebar"] p,
# section[data-testid="stSidebar"] li{
#     color:#B7BDC9;
#     font-size:15px;
# }

# .sidebar-card{

#     padding:16px;

#     border:1px solid #2D3342;

#     border-radius:14px;

#     background:#1B1F2A;

#     margin-bottom:18px;

# }


# /* ===========================
# HEADER
# =========================== */

# .app-title{

#     font-size:64px;

#     font-weight:700;

#     color:white;

#     margin-bottom:6px;

# }

# .subtitle{

#     color:#9CA3AF;

#     font-size:20px;

#     margin-bottom:45px;

# }


# /* ===========================
# WELCOME
# =========================== */

# .welcome{

#     text-align:center;

#     padding-top:80px;

#     padding-bottom:70px;

# }

# .welcome h2{

#     color:white;

#     font-size:46px;

#     margin-bottom:10px;

# }

# .welcome p{

#     color:#9CA3AF;

#     font-size:18px;

#     margin-bottom:35px;

# }

# .suggestion-grid{

#     display:grid;

#     grid-template-columns:1fr 1fr;

#     gap:15px;

#     max-width:700px;

#     margin:auto;

# }

# .suggestion{

#     background:#1A1D27;

#     border:1px solid #2D3342;

#     padding:18px;

#     border-radius:14px;

#     color:white;

#     font-size:15px;

# }


# /* ===========================
# CHAT
# =========================== */

# .user-row{

#     display:flex;

#     justify-content:flex-end;

#     margin:24px 0;

# }

# .user-bubble{

#     background:#2A2F3A;

#     color:white;

#     padding:15px 18px;

#     border-radius:18px 18px 5px 18px;

#     max-width:70%;

#     line-height:1.8;

#     font-size:15px;

# }

# .assistant-row{

#     margin:28px 0;

# }

# .assistant-label{

#     color:#A78BFA;

#     font-size:13px;

#     font-weight:600;

#     margin-bottom:10px;

# }

# .assistant-answer{

#     color:#ECECEC;

#     font-size:16px;

#     line-height:1.9;

# }


# /* ===========================
# SOURCE CARD
# =========================== */

# .source-card{

#     display:inline-block;

#     margin-top:18px;

#     border:1px solid #2F3545;

#     background:#171923;

#     border-radius:12px;

#     padding:14px 18px;

# }

# .source-title{

#     color:white;

#     font-size:14px;

#     font-weight:600;

# }

# .source-time{

#     color:#9CA3AF;

#     font-size:12px;

#     margin-top:6px;

# }


# /* ===========================
# INPUT
# =========================== */

# .stChatInputContainer{

#     border-top:none;

# }

# </style>
# """, unsafe_allow_html=True)


# # =====================================================
# # Helper Functions
# # =====================================================

# def create_embedding(text):

#     response = requests.post(
#         "http://localhost:11434/api/embed",
#         json={
#             "model": EMBEDDING_MODEL,
#             "input": text
#         }
#     )

#     response.raise_for_status()

#     return response.json()["embeddings"][0]


# def format_timestamp(seconds):

#     seconds = int(seconds)

#     minutes = seconds // 60

#     remaining = seconds % 60

#     return f"{minutes:02d}:{remaining:02d}"


# def answer_is_refusal(answer):

#     answer = answer.lower()

#     refusal_phrases = [

#         "could not find",

#         "couldn't find",

#         "not enough information",

#         "not covered",

#         "not in the provided course material",

#         "no relevant source",

#         "does not provide"

#     ]

#     return any(
#         phrase in answer
#         for phrase in refusal_phrases
#     )
# # =====================================================
# # Load Embeddings
# # =====================================================

# @st.cache_resource
# def load_embeddings():

#     return pd.read_pickle(
#         EMBEDDINGS_FILE
#     )


# # =====================================================
# # Retrieval
# # =====================================================

# def retrieve_context(query, df):

#     query_embedding = create_embedding(query)

#     all_embeddings = df["embedding"].tolist()

#     scores = cosine_similarity(
#         [query_embedding],
#         all_embeddings
#     )[0]

#     top_indices = scores.argsort()[-TOP_K:][::-1]

#     best_idx = top_indices[0]

#     best_score = scores[best_idx]

#     best_row = df.iloc[best_idx]

#     video_number = best_row["number"]

#     title = best_row["title"]

#     start_idx = max(0, best_idx - 2)

#     end_idx = min(len(df), best_idx + 3)

#     context_parts = []

#     valid_rows = []

#     for i in range(start_idx, end_idx):

#         row = df.iloc[i]

#         if row["number"] == video_number:

#             context_parts.append(
#                 row["text"]
#             )

#             valid_rows.append(row)

#     # Safety fallback

#     if len(valid_rows) == 0:

#         context_parts = [

#             best_row["text"]

#         ]

#         valid_rows = [

#             best_row

#         ]

#     context = "\n\n".join(
#         context_parts
#     )

#     start_time = min(

#         row["start"]

#         for row in valid_rows

#     )

#     end_time = max(

#         row["end"]

#         for row in valid_rows

#     )

#     return (

#         context,

#         title,

#         start_time,

#         end_time,

#         best_score

#     )


# # =====================================================
# # Load Data
# # =====================================================

# df = load_embeddings()

# video_count = df["number"].nunique()

# chunk_count = len(df)


# # =====================================================
# # Session State
# # =====================================================

# if "messages" not in st.session_state:

#     st.session_state.messages = []


# # =====================================================
# # Sidebar
# # =====================================================

# with st.sidebar:

#     st.title("📚 Recall")

#     st.caption(
#         "Grounded AI Assistant"
#     )

#     st.divider()

#     st.markdown(
#         """
# <div class="sidebar-card">

# <b>Knowledge Base</b><br><br>

# 📹 Videos : <b>{}</b><br>

# 🧩 Chunks : <b>{}</b>

# </div>
# """.format(
#             video_count,
#             chunk_count
#         ),
#         unsafe_allow_html=True
#     )

#     st.markdown(
#         """
# <div class="sidebar-card">

# <b>Models</b><br><br>

# Embedding : BGE-M3<br>

# LLM : Llama 3.2 3B

# </div>
# """,
#         unsafe_allow_html=True
#     )

#     st.markdown(
#         """
# <div class="sidebar-card">

# <b>Example Questions</b>

# <ul>

# <li>What are semantic tags?</li>

# <li>Explain margin and padding.</li>

# <li>What are inline elements?</li>

# <li>Explain CSS Box Model.</li>

# <li>What is Flexbox?</li>

# </ul>

# </div>
# """,
#         unsafe_allow_html=True
#     )

#     st.divider()

#     st.caption(
#         "Runs locally using Ollama"
#     )


# # =====================================================
# # Header
# # =====================================================

# st.markdown(
# """
# <div class="app-title">

# 📚 Recall

# </div>

# <div class="subtitle">

# Search and chat with your course lectures.

# </div>
# """,
# unsafe_allow_html=True
# )


# # =====================================================
# # Welcome Screen
# # =====================================================

# if len(st.session_state.messages) == 0:

#     st.markdown(
# """
# <div class="welcome">

# <h2>

# What would you like to learn today?

# </h2>

# <p>

# Ask questions about your indexed course lectures.

# </p>

# <div class="suggestion-grid">

# <div class="suggestion">

# Semantic Tags

# </div>

# <div class="suggestion">

# CSS Box Model

# </div>

# <div class="suggestion">

# Margin vs Padding

# </div>

# <div class="suggestion">

# Image Tag

# </div>

# </div>

# </div>
# """,
# unsafe_allow_html=True
# )
    
# # =====================================================
# # Render Chat History
# # =====================================================

# # def render_source(title, timestamp):

# #     return f"""
# #     <div class="source-card">

# #         <div class="source-title">

# #             📹 {title}

# #         </div>

# #         <div class="source-time">

# #             ⏱ {timestamp}

# #         </div>

# #     </div>
# #     """

# def render_source(title, timestamp):

# #     return f"""
# # <b>📹 {title}</b><br>
# # ⏱ {timestamp}
# # """
#     st.markdown(f"**📹 {title}**")

#     st.caption(f"⏱ {timestamp}")



# def render_user(message):

#     st.markdown(
#         f"""
# <div class="user-row">

# <div class="user-bubble">

# {message}

# </div>

# </div>
# """,
#         unsafe_allow_html=True
#     )


# def render_assistant(message,
#                      show_source=False,
#                      title="",
#                      timestamp=""):

#     st.markdown(
#         f"""
# <div class="assistant-row">

# <div class="assistant-label">

# 📚 Recall

# </div>

# <div class="assistant-answer">

# {message}

# </div>

# </div>
# """,
#         unsafe_allow_html=True
#     )

#     if show_source:

#         st.markdown(

#             render_source(
#                 title,
#                 timestamp
#             ),

#             unsafe_allow_html=True

#         )


# # =====================================================
# # Display Previous Messages
# # =====================================================

# for msg in st.session_state.messages:

#     if msg["role"] == "user":

#         render_user(

#             msg["content"]

#         )

#     else:

#         render_assistant(

#             message=msg["content"],

#             show_source=msg.get(
#                 "show_source",
#                 False
#             ),

#             title=msg.get(
#                 "title",
#                 ""
#             ),

#             timestamp=msg.get(
#                 "timestamp",
#                 ""
#             )

#         )


# # =====================================================
# # Chat Input
# # =====================================================

# query = st.chat_input(

#     "Ask anything about the course..."

# )

# # =====================================================
# # Handle User Query
# # =====================================================

# if query:

#     # Save user message
#     st.session_state.messages.append(
#         {
#             "role": "user",
#             "content": query
#         }
#     )

#     # Display user bubble immediately
#     render_user(query)

#     # Placeholder for assistant response
#     assistant_placeholder = st.empty()

#     with st.spinner("📚 Recall is searching your lectures..."):

#         (
#             context,
#             title,
#             start_time,
#             end_time,
#             score
#         ) = retrieve_context(
#             query,
#             df
#         )

#         answer = generate_answer(
#             query,
#             context,
#             title,
#             start_time,
#             end_time
#         )

#     # Check if answer is a refusal
#     is_refusal = answer_is_refusal(answer)

#     show_source = not is_refusal

#     if show_source:

#         timestamp = (
#             f"{format_timestamp(start_time)}"
#             f" - "
#             f"{format_timestamp(end_time)}"
#         )

#     else:

#         timestamp = ""

#         title = ""

#     # Render assistant response
#     with assistant_placeholder.container():

#         render_assistant(
#             message=answer.strip(),
#             show_source=show_source,
#             title=title,
#             timestamp=timestamp
#         )

#     # Save assistant response
#     st.session_state.messages.append(
#         {
#             "role": "assistant",
#             "content": answer.strip(),
#             "show_source": show_source,
#             "title": title,
#             "timestamp": timestamp,
#             "score": round(score, 2)
#         }
#     )

# # =====================================================
# # Footer
# # =====================================================

# st.markdown("<br><br>", unsafe_allow_html=True)

# st.markdown(
#     """
# <hr style="border:0.5px solid #2F3545;margin-top:40px;margin-bottom:15px;">
# """,
#     unsafe_allow_html=True
# )

# col1, col2 = st.columns([3, 1])

# with col1:

#     st.caption(
#         "📚 Recall • Local RAG Assistant for Course Videos"
#     )

# with col2:

#     st.caption(
#         "v1.0"
#     )


# # =====================================================
# # Sidebar Footer
# # =====================================================

# with st.sidebar:

#     st.divider()

#     st.caption(
#         f"{video_count} Videos Indexed"
#     )

#     st.caption(
#         f"{chunk_count} Chunks"
#     )

#     st.caption(
#         "Built with ❤️ using Streamlit + Ollama"
#     )


# # =====================================================
# # Optional Similarity Badge
# # =====================================================

# def similarity_color(score):

#     if score >= 0.80:
#         return "🟢"

#     elif score >= 0.65:
#         return "🟡"

#     return "🔴"


# # =====================================================
# # Future Ready Helpers
# # =====================================================

# def clear_chat():

#     st.session_state.messages = []


# # =====================================================
# # Optional New Chat Button
# # =====================================================

# with st.sidebar:

#     if st.button(
#         "➕ New Chat",
#         use_container_width=True
#     ):

#         clear_chat()

#         st.rerun()


# # =====================================================
# # Developer Information
# # =====================================================

# # Current stack:
# #
# # • Llama 3.2 3B
# # • BGE-M3 Embeddings
# # • Local Ollama
# # • Cosine Similarity Retrieval
# # • Grounded RAG
# # • Streamlit UI
# #
# # Future Improvements:
# #
# # [ ] Streaming responses
# # [ ] Retrieval confidence badge
# # [ ] Persistent chat history
# # [ ] Copy answer button
# # [ ] Clickable suggestion cards
# # [ ] Search history
# # [ ] Markdown rendering
# # [ ] Code syntax highlighting
# # [ ] Multiple courses support
# #
# # =====================================================


import streamlit as st
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity

from answer import generate_answer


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
    page_icon="📚",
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
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0F1117;
}

#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

/* Main container */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* ===========================
   SIDEBAR
   =========================== */

section[data-testid="stSidebar"] {
    background: #171923;
    border-right: 1px solid #262A35;
}

section[data-testid="stSidebar"] h1 {
    color: white;
    font-size: 32px;
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: white;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li {
    color: #B7BDC9;
    font-size: 15px;
}

.sidebar-card {
    padding: 16px;
    border: 1px solid #2D3342;
    border-radius: 14px;
    background: #1B1F2A;
    margin-bottom: 18px;
}

/* ===========================
   HEADER
   =========================== */

.app-title {
    font-size: 64px;
    font-weight: 700;
    color: white;
    margin-bottom: 6px;
}

.subtitle {
    color: #9CA3AF;
    font-size: 20px;
    margin-bottom: 45px;
}

/* ===========================
   WELCOME
   =========================== */

.welcome {
    text-align: center;
    padding-top: 80px;
    padding-bottom: 70px;
}

.welcome h2 {
    color: white;
    font-size: 46px;
    margin-bottom: 10px;
}

.welcome p {
    color: #9CA3AF;
    font-size: 18px;
    margin-bottom: 35px;
}

.suggestion-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 15px;
    max-width: 700px;
    margin: auto;
}

.suggestion {
    background: #1A1D27;
    border: 1px solid #2D3342;
    padding: 18px;
    border-radius: 14px;
    color: white;
    font-size: 15px;
    cursor: pointer;
    transition: border-color 0.2s ease;
}

.suggestion:hover {
    border-color: #A78BFA;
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
    background: #2A2F3A;
    color: white;
    padding: 15px 18px;
    border-radius: 18px 18px 5px 18px;
    max-width: 70%;
    line-height: 1.8;
    font-size: 15px;
}

.assistant-row {
    margin: 28px 0;
}

.assistant-label {
    color: #A78BFA;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 10px;
}

.assistant-answer {
    color: #ECECEC;
    font-size: 16px;
    line-height: 1.9;
}

/* ===========================
   SOURCE CARD
   =========================== */

.source-card {
    display: inline-block;
    margin-top: 18px;
    border: 1px solid #2F3545;
    background: #171923;
    border-radius: 12px;
    padding: 14px 18px;
}

.source-title {
    color: white;
    font-size: 14px;
    font-weight: 600;
}

.source-time {
    color: #9CA3AF;
    font-size: 12px;
    margin-top: 6px;
}

/* ===========================
   INPUT
   =========================== */

.stChatInputContainer {
    border-top: none;
}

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

with st.sidebar:
    st.title("📚 Recall")
    st.caption("Grounded AI Assistant")
    st.divider()

    st.markdown(
        f"""
        <div class="sidebar-card">
            <b>Knowledge Base</b><br><br>
            📹 Videos : <b>{video_count}</b><br>
            🧩 Chunks : <b>{chunk_count}</b>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="sidebar-card">
            <b>Models</b><br><br>
            Embedding : BGE-M3<br>
            LLM : Llama 3.2 3B
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="sidebar-card">
            <b>Example Questions</b>
            <ul>
                <li>What are semantic tags?</li>
                <li>Explain margin and padding.</li>
                <li>What are inline elements?</li>
                <li>Explain CSS Box Model.</li>
                <li>What is Flexbox?</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()
    st.caption("Runs locally using Ollama")


# =====================================================
# Header
# =====================================================

st.markdown(
    """
    <div class="app-title">📚 Recall</div>
    <div class="subtitle">Search and chat with your course lectures.</div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# Welcome Screen
# =====================================================

if len(st.session_state.messages) == 0:
    st.markdown(
        """
        <div class="welcome">
            <h2>What would you like to learn today?</h2>
            <p>Ask questions about your indexed course lectures.</p>
            <div class="suggestion-grid">
                <div class="suggestion">Semantic Tags</div>
                <div class="suggestion">CSS Box Model</div>
                <div class="suggestion">Margin vs Padding</div>
                <div class="suggestion">Image Tag</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# Render Helpers
# =====================================================

def render_source(title, timestamp):
    """
    BUG FIX: Previously this function called st.markdown() internally
    AND was also wrapped in st.markdown(...unsafe_allow_html=True) at the
    call site inside render_assistant(). That caused the function's return
    value (None) to be passed to st.markdown(), silently dropping the source
    card from the UI entirely.

    Fix: render_source now returns a pure HTML string so render_assistant
    can embed it cleanly in one st.markdown() call.
    """
    return f"""
    <div class="source-card">
        <div class="source-title">📹 {title}</div>
        <div class="source-time">⏱ {timestamp}</div>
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


def render_assistant(message, show_source=False, title="", timestamp=""):
    """
    BUG FIX: Previously render_source() used st.markdown() internally and
    returned None. render_assistant() then passed that None into
    st.markdown(unsafe_allow_html=True), which rendered nothing. The source
    card was completely invisible.

    Fix: render_source() now returns an HTML string. We conditionally append
    it here so the entire assistant turn — answer + source card — is one
    coherent st.markdown() block rendered correctly inside any st.empty()
    placeholder container.
    """
    source_html = render_source(title, timestamp) if show_source else ""

    st.markdown(
        f"""
        <div class="assistant-row">
            <div class="assistant-label">📚 Recall</div>
            <div class="assistant-answer">{message}</div>
            {source_html}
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

if query:
    # Save and display user message
    st.session_state.messages.append({"role": "user", "content": query})
    render_user(query)

    # Reserve a placeholder so the assistant response appears immediately
    # below the user bubble without a page jump
    assistant_placeholder = st.empty()

    with st.spinner("📚 Recall is searching your lectures..."):
        context, title, start_time, end_time, score = retrieve_context(query, df)
        answer = generate_answer(query, context, title, start_time, end_time)

    is_refusal  = answer_is_refusal(answer)
    show_source = not is_refusal

    if show_source:
        timestamp = f"{format_timestamp(start_time)} - {format_timestamp(end_time)}"
    else:
        timestamp = ""
        title     = ""

    # BUG FIX: Previously render_assistant() was called inside
    # assistant_placeholder.container(), but render_source() internally
    # called st.markdown() outside that container scope (because it
    # returned None and the outer call silently failed). The source card
    # never appeared.  Now render_assistant() is a single self-contained
    # call that works correctly inside any container.
    with assistant_placeholder.container():
        render_assistant(
            message=answer.strip(),
            show_source=show_source,
            title=title,
            timestamp=timestamp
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
# Footer
# =====================================================

st.markdown("<br><br>", unsafe_allow_html=True)

st.markdown(
    "<hr style='border:0.5px solid #2F3545;margin-top:40px;margin-bottom:15px;'>",
    unsafe_allow_html=True
)

col1, col2 = st.columns([3, 1])

with col1:
    st.caption("📚 Recall • Local RAG Assistant for Course Videos")

with col2:
    st.caption("v1.0")


# =====================================================
# Sidebar Footer
# =====================================================

with st.sidebar:
    st.divider()
    st.caption(f"{video_count} Videos Indexed")
    st.caption(f"{chunk_count} Chunks")
    st.caption("Built with ❤️ using Streamlit + Ollama")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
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


# =====================================================
# Developer Notes
# =====================================================

# Current stack:
#   • Llama 3.2 3B
#   • BGE-M3 Embeddings
#   • Local Ollama
#   • Cosine Similarity Retrieval
#   • Grounded RAG
#   • Streamlit UI
#
# Future Improvements:
#   [ ] Streaming responses
#   [ ] Retrieval confidence badge
#   [ ] Persistent chat history
#   [ ] Copy answer button
#   [ ] Clickable suggestion cards
#   [ ] Search history
#   [ ] Markdown rendering
#   [ ] Code syntax highlighting
#   [ ] Multiple courses support
