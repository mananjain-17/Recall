<p align="center">
  <img src="assets/logo.png" alt="Recall Logo" width="120">
</p>

<h1 align="center">Recall</h1>

<p align="center">
  AI-powered local course assistant that lets you search lecture videos using natural language and receive grounded answers with timestamp citations.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python">
  <img src="https://img.shields.io/badge/Streamlit-App-red?style=flat-square&logo=streamlit">
  <img src="https://img.shields.io/badge/Ollama-Local%20LLM-black?style=flat-square">
  <img src="https://img.shields.io/badge/BGE--M3-Embeddings-purple?style=flat-square">
  <img src="https://img.shields.io/badge/OpenAI-Whisper-green?style=flat-square">
  <img src="https://img.shields.io/badge/RAG-Local-orange?style=flat-square">
</p>

<p align="center">
  <img src="assets/home.png" alt="Recall Screenshot" width="100%">
</p>

## About

Recall is a local Retrieval-Augmented Generation (RAG) assistant built for students.

Instead of manually searching through hours of recorded lectures, users can ask questions in natural language and instantly receive grounded answers backed by timestamp citations from the original videos.

Everything runs locally using Ollama, ensuring privacy while eliminating dependency on external AI APIs.

## Features

-  Search across recorded lecture videos
-  Automatic transcription using Whisper
-  Semantic retrieval with BGE-M3 embeddings
-  Local LLM inference using Ollama
-  Real-time streaming responses
-  Timestamp-based source citations
-  Modern Streamlit interface
-  Fully local and privacy-friendly
-  Architecture prepared for multi-course support

## Chat Interface

Ask questions in natural language and receive grounded answers with timestamp-based citations from the original lecture.

![Chat Interface](assets/chat.png)

## Demo

Watch Recall answer a question in real time using semantic retrieval with timestamp-based citations.

<p align="center">
  <img src="assets/demo.gif" alt="Recall Demo" width="900">
</p>

## System Architecture

<p align="center">
  <img src="assets/recall-architecture.svg" width="100%">
</p>

## How Recall Works

Recall follows a Retrieval-Augmented Generation (RAG) pipeline to answer questions using your course content.

### 1. Index Course Videos
Recorded lecture videos are transcribed locally using **OpenAI Whisper**.

### 2. Create Searchable Knowledge
The transcripts are split into overlapping chunks and converted into semantic embeddings using **BGE-M3**. These embeddings are stored in a local vector database.

### 3. Ask Questions
Users can ask questions in natural language through the Streamlit interface.

### 4. Retrieve Relevant Context
Recall performs semantic similarity search to retrieve the most relevant lecture chunks for the user's query.

### 5. Generate Grounded Answers
The retrieved context is sent to **Ollama (Llama 3.2)**, which generates an answer grounded only in the retrieved lecture content.

### 6. Cite the Source
Every response includes the originating lecture and timestamp, allowing users to jump directly to the relevant point in the video.

## Tech Stack

| Category | Technology |
|-----------|------------|
| Frontend | Streamlit |
| Backend | Python |
| Speech-to-Text | OpenAI Whisper |
| Embedding Model | BGE-M3 |
| LLM | Ollama (Llama 3.2) |
| Retrieval | Cosine Similarity Search |
| Data Processing | NumPy, Pandas |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mananjain-17/Recall.git
cd Recall
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download and install Ollama from:

https://ollama.com/download

Pull the required model:

```bash
ollama pull llama3.2
```

Start Ollama:

```bash
ollama serve
```

### 5. Launch Recall

```bash
streamlit run app.py
```

Open your browser at:

```
http://localhost:8501
```




## Usage

### 1. Add your course videos

Place your lecture videos inside the `videos/` directory.

```
videos/
├── Lecture1.mp4
├── Lecture2.mp4
└── ...
```

### 2. Transcribe the lectures

Run:

```bash
python process_video.py
```

This will:
- Extract audio from the videos
- Generate lecture transcripts using OpenAI Whisper

### 3. Create semantic chunks

Run:

```bash
python re_createchunks.py
```

This will:
- Split transcripts into overlapping semantic chunks
- Generate embeddings
- Build the searchable knowledge base used during retrieval

### 4. Launch Recall

```bash
streamlit run app.py
```

Open the local Streamlit URL in your browser and start asking questions about your course lectures.

## Evaluation

Recall was evaluated on a benchmark of course-related questions to measure retrieval quality, grounded answer generation, timestamp accuracy, and safe refusal behavior.

| Metric | Result |
|--------|------:|
| Total Test Questions | 10 |
| Pass Rate | **80%** |
| Pass + Partial Pass Rate | **90%** |

The evaluation demonstrates that Recall reliably answers in-scope questions using retrieved lecture content, provides timestamp-based citations, and safely refuses out-of-scope queries instead of hallucinating.

A detailed evaluation report and raw results are available in the `evaluation/` directory.

## Project Structure

```text
Recall/
├── assets/                    # README images and diagrams
│   ├── logo.png
│   ├── home.png
│   ├── chat.png
│   └── recall-architecture.svg
│
├── audio/                     # Extracted lecture audio
├── videos/                    # Course videos
├── whisper/                   # Whisper model files
├── jsons/                     # Processed transcripts
├── new_jsons/                 # Chunked transcript data
│
├── app.py                     # Streamlit frontend
├── answer.py                  # LLM response generation
├── retrieve.py                # Semantic retrieval
├── process_video.py           # Video processing pipeline
├── re_createchunks.py           # Transcript chunking
├── main.py                    # Entry point
│
├── embeddings.pkl             # Vector embeddings
├── embeddings_overlap.pkl     # Overlapping chunk embeddings
│
├── requirements.txt
└── README.md
```

## Roadmap

The following features are planned for future releases:

- [x] Local RAG pipeline
- [x] Whisper transcription
- [x] Semantic search
- [x] Streaming responses
- [x] Timestamp-based source citations
- [x] Modern Streamlit interface
- [ ] Multi-course support
- [ ] Course import wizard
- [ ] PDF and notes ingestion
- [ ] YouTube lecture import
- [ ] Hybrid search (BM25 + Vector Search)
- [ ] Conversation memory
- [ ] Multiple LLM support
- [ ] Docker support

## License

This project is licensed under the MIT License.

## Acknowledgements

This project was built using several excellent open-source tools:

- Streamlit
- Ollama
- OpenAI Whisper
- BGE-M3
- NumPy
- Pandas

Special thanks to the open-source AI community for making local-first AI applications possible.
