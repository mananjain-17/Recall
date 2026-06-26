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
    layout="wide"
)

# =====================================================
# Custom CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"]{
    font-family:'Inter',sans-serif;
}

.stApp{
    background:#0F1117;
}

/* Main page */
.block-container{
    max-width:1150px;
    padding-top:2rem;
    padding-bottom:2rem;
}

/* Hide Streamlit footer */
footer{
    visibility:hidden;
}

header{
    visibility:hidden;
}

/* ---------------- Sidebar ---------------- */

section[data-testid="stSidebar"]{
    background:#171923;
    border-right:1px solid #252733;
}

section[data-testid="stSidebar"] h1{
    font-size:28px;
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3{
    color:white;
    margin-top:10px;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li{
    color:#B8BCC8;
}

/* ---------------- Title ---------------- */

.app-title{

    font-size:58px;

    font-weight:700;

    color:white;

    margin-bottom:8px;

}

.subtitle{

    color:#9CA3AF;

    font-size:21px;

    margin-bottom:40px;

}

/* ---------------- Welcome ---------------- */

.welcome{

    text-align:center;

    padding-top:90px;

    padding-bottom:60px;

}

.welcome h2{

    color:white;

    font-size:42px;

    margin-bottom:8px;

}

.welcome p{

    color:#9CA3AF;

    font-size:18px;

}

/* ---------------- User Bubble ---------------- */

.user-row{

    display:flex;

    justify-content:flex-end;

    margin:22px 0;

}

.user-bubble{

    background:#2A2F3A;

    color:white;

    padding:14px 18px;

    border-radius:18px 18px 4px 18px;

    max-width:70%;

    line-height:1.8;

    font-size:15px;

}

/* ---------------- Assistant ---------------- */

.assistant-row{

    margin:28px 0;

}

.assistant-name{

    color:#A78BFA;

    font-size:13px;

    font-weight:600;

    margin-bottom:10px;

}

.assistant-answer{

    color:#ECECEC;

    font-size:16px;

    line-height:1.9;

}

/* ---------------- Source Card ---------------- */

.source-card{

    margin-top:18px;

    border:1px solid #30333D;

    border-radius:12px;

    background:#171923;

    padding:14px 16px;

    display:inline-block;

}

.source-title{

    color:white;

    font-size:14px;

    font-weight:600;

}

.source-time{

    color:#9CA3AF;

    margin-top:6px;

    font-size:12px;

}

/* ---------------- Suggestions ---------------- */

.suggestion{

    background:#1B1F2A;

    border:1px solid #2C3140;

    border-radius:14px;

    padding:14px;

    text-align:center;

    color:white;

    transition:0.2s;

}

.suggestion:hover{

    border-color:#8B5CF6;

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

    remaining_seconds = seconds % 60

    return f"{minutes:02d}:{remaining_seconds:02d}"


def answer_is_refusal(answer):

    answer = answer.lower()

    refusal_phrases = [

        "could not find",

        "couldn't find",

        "not enough information",

        "not covered",

        "not in the provided course material",

        "no relevant source",

        "does not provide"

    ]

    return any(
        phrase in answer
        for phrase in refusal_phrases
    )


@st.cache_resource
def load_embeddings():

    return pd.read_pickle(
        EMBEDDINGS_FILE
    )

# =====================================================
# Retrieval
# =====================================================

def retrieve_context(query, df):

    query_embedding = create_embedding(query)

    all_embeddings = df["embedding"].tolist()

    scores = cosine_similarity(
        [query_embedding],
        all_embeddings
    )[0]

    top_indices = scores.argsort()[-TOP_K:][::-1]

    best_idx = top_indices[0]
    best_score = scores[best_idx]

    best_row = df.iloc[best_idx]

    video_number = best_row["number"]
    title = best_row["title"]

    start_idx = max(0, best_idx - 2)
    end_idx = min(len(df), best_idx + 3)

    context_parts = []
    valid_rows = []

    for i in range(start_idx, end_idx):

        row = df.iloc[i]

        if row["number"] == video_number:

            context_parts.append(
                row["text"]
            )

            valid_rows.append(row)

    # Safety fallback
    if len(valid_rows) == 0:

        context_parts = [
            best_row["text"]
        ]

        valid_rows = [
            best_row
        ]

    context = "\n\n".join(
        context_parts
    )

    start_time = min(
        row["start"]
        for row in valid_rows
    )

    end_time = max(
        row["end"]
        for row in valid_rows
    )

    return (
        context,
        title,
        start_time,
        end_time,
        best_score
    )


# =====================================================
# Session State
# =====================================================

df = load_embeddings()

video_count = df["number"].nunique()

chunk_count = len(df)

if "messages" not in st.session_state:

    st.session_state.messages = []


# =====================================================
# Sidebar
# =====================================================

with st.sidebar:

    st.title("📚 Recall")

    st.caption(
        "Grounded AI Assistant"
    )

    st.divider()

    st.subheader("Course")

    st.write(
        "Sigma Web Development"
    )

    st.divider()

    st.subheader("Knowledge Base")

    st.write(
        f"**Videos:** {video_count}"
    )

    st.write(
        f"**Chunks:** {chunk_count}"
    )

    st.divider()

    st.subheader("Models")

    st.write(
        "**Embedding:** BGE-M3"
    )

    st.write(
        "**LLM:** Llama 3.2 3B"
    )

    st.divider()

    st.subheader(
        "Example Questions"
    )

    st.markdown("""
- What are semantic tags?

- Explain margin and padding.

- What is an image tag?

- What are inline and block elements?

- Explain the CSS box model.
""")

    st.divider()

    st.caption(
        "Runs completely locally using Ollama."
    )

# =====================================================
# Main Header
# =====================================================

st.markdown("""
<div class="app-title">

📚 Recall

</div>

<div class="subtitle">

Search and chat with your course lectures.

</div>
""", unsafe_allow_html=True)

# Welcome screen
if len(st.session_state.messages) == 0 and query is None:

    st.markdown("""
    <div class="welcome">

    <h2>What would you like to learn today?</h2>

    <p>Ask questions about your indexed course lectures.</p>

    </div>
    """, unsafe_allow_html=True)


# =====================================================
# Display Chat History
# =====================================================

for message in st.session_state.messages:

    if message["role"] == "user":

        st.markdown(
            f"""
<div style="display:flex;justify-content:flex-end;margin:20px 0;">

<div style="
background:#2A2F3A;
padding:14px 18px;
border-radius:18px 18px 6px 18px;
max-width:70%;
color:white;
line-height:1.7;
">

{message["content"]}

</div>

</div>
""",
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
<div style="margin:24px 0;">

<div style="
font-size:13px;
font-weight:600;
color:#8B5CF6;
margin-bottom:10px;
">

📚 Recall

</div>

<div style="
line-height:1.8;
font-size:16px;
">

{message["content"]}

</div>

</div>
""",
            unsafe_allow_html=True
        )

        if message.get("show_source"):

            st.markdown(
                f"""
<div style="
margin-top:12px;
padding:12px 14px;
border:1px solid #333;
border-radius:12px;
background:#171717;
width:fit-content;
">

<div style="
font-weight:600;
font-size:14px;
">

📹 {message["title"]}

</div>

<div style="
font-size:12px;
color:#999;
margin-top:4px;
">

⏱ {message["timestamp"]}

</div>

</div>
""",
                unsafe_allow_html=True
            )


# =====================================================
# Chat Input
# =====================================================

query = st.chat_input(
    "Ask anything about the course..."
)


# =====================================================
# User Message
# =====================================================

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):

        st.markdown(query)


    # ==========================================
    # Assistant
    # ==========================================

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching course material..."
        ):

            (
                context,
                title,
                start_time,
                end_time,
                score
            ) = retrieve_context(
                query,
                df
            )

            answer = generate_answer(
                query,
                context,
                title,
                start_time,
                end_time
            )

            is_refusal = answer_is_refusal(
                answer
            )

            show_source = not is_refusal

        st.markdown(
            answer.strip()
        )

        # ==========================================
        # Source Card
        # ==========================================

        if show_source:

            timestamp = (
                f"{format_timestamp(start_time)} - "
                f"{format_timestamp(end_time)}"
            )

            with st.container(border=True):

                st.markdown(f"### 📹 {title}")

                st.caption(f"⏱ {timestamp}")

        else:

            timestamp = None


        # ==========================================
        # Save Assistant Message
        # ==========================================

        st.session_state.messages.append(

            {

                "role": "assistant",

                "content": answer.strip(),

                "show_source": show_source,

                "title": title if show_source else "",

                "timestamp": timestamp if show_source else ""

            }

        )


# =====================================================
# Footer
# =====================================================

st.markdown("<br><br>", unsafe_allow_html=True)

st.caption(
    "Recall • Grounded AI Assistant for Course Videos"
)


