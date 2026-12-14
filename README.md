<h1 align="center">📄 RAG Document Assistant</h1>

<p align="center">
  Chat with your own PDFs and notes. Answers come <b>only</b> from your documents, with numbered source citations.<br/>
  Built with Retrieval-Augmented Generation (RAG): LangChain · Hugging Face embeddings · FAISS · Llama 3 (Groq) / Claude · Streamlit
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Embeddings-FFD21E?style=flat-square&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-0467DF?style=flat-square" />
  <img src="https://img.shields.io/badge/LLM-Llama%203.3%20%7C%20Claude-F55036?style=flat-square" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white" />
</p>

<p align="center">
  <a href="https://sarfaraj-rag-assistant.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit" /></a><br/>
  <b>Live demo:</b> <a href="https://sarfaraj-rag-assistant.streamlit.app">sarfaraj-rag-assistant.streamlit.app</a>
</p>

---

## 📋 Table of Contents
- [How It Works](#-how-it-works)
  - [Why RAG?](#why-rag) · [Architecture](#architecture) · [Step by step](#step-by-step) · [Key concepts](#key-concepts)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Evaluation](#-evaluation)
- [Testing & CI](#-testing--ci)
- [Configuration](#-configuration)
- [Design Decisions](#-design-decisions)
- [Future Improvements](#-future-improvements)

---

## 🧠 How It Works

### Why RAG?
A language model only knows what it saw during training, so it cannot answer questions about *your* private documents and may invent an answer when it doesn't know. **Retrieval-Augmented Generation** fixes this in two stages: first **retrieve** the few passages of your documents that are relevant to the question, then **generate** an answer from those passages only. The model becomes a reader of your documents instead of a guesser, and every claim can be traced back to a source.

### Architecture

```mermaid
flowchart LR
    subgraph Indexing["① Indexing (once per document set)"]
        A[PDF / MD / TXT] --> B[Loader<br/>pypdf, page metadata]
        B --> C[Chunker<br/>300 chars, 50 overlap]
        C --> D[Embedding model<br/>all-MiniLM-L6-v2, 384-dim]
        D --> E[(FAISS index<br/>saved to disk)]
    end
    subgraph Querying["② Querying (every question)"]
        Q[User question] --> QE[Embed question]
        QE --> S[FAISS cosine search<br/>top 20 candidates]
        E --> S
        S --> M[MMR re-rank<br/>top 4, diverse]
        M --> F[Similarity filter<br/>score ≥ 0.25]
        F --> P[Prompt with numbered<br/>source blocks]
        P --> L[LLM, streaming]
        L --> R[Answer with<br/>citations 1, 2]
    end
```

### Step by step

**① Indexing: turning documents into searchable vectors**

| Step | What happens | Code |
|---|---|---|
| **Load** | PDFs are read page by page with `pypdf`; Markdown and text files are read whole. Each piece keeps its **file name and page number** as metadata, which is what makes citations possible later. | `rag/loaders.py` |
| **Chunk** | LangChain's `RecursiveCharacterTextSplitter` cuts the text into ~300-character chunks. It tries to split at headings first, then paragraphs, then sentences, so a chunk usually holds one complete idea. A 50-character **overlap** between neighbouring chunks stops a sentence from being cut in half and lost. | `rag/chunking.py` |
| **Embed** | Each chunk is converted into a **384-number vector** by the `all-MiniLM-L6-v2` sentence-transformers model from Hugging Face. Texts with similar meaning get vectors that point in similar directions, even when they use different words ("work from home" ≈ "remote work"). The model runs locally on CPU, so indexing is free and needs no API key. | `rag/embeddings.py` |
| **Index** | Vectors are **L2-normalized** and stored in a FAISS `IndexFlatIP`. For unit-length vectors, inner product equals **cosine similarity**, so FAISS returns the most similar chunks directly. The index and chunk texts are saved to disk and reloaded on the next start. | `rag/vector_store.py` |

**② Querying: answering one question**

Here is what happens for the question *"How many paid leave days do employees get?"*:

1. **Embed the question** with the same model, so it lives in the same vector space as the chunks.
2. **Search:** FAISS compares the question vector with every chunk vector and returns the 20 most similar. The *Leave Policy* section of `employee_handbook.md` scores highest (cosine ≈ 0.63).
3. **Re-rank with MMR (Maximal Marginal Relevance):** the top results often repeat each other. MMR picks chunks one at a time, scoring each as `0.6 × relevance to the question − 0.4 × similarity to chunks already picked`, so the final 4 chunks are relevant **and** cover different information.
4. **Filter:** chunks with similarity below 0.25 are dropped. If nothing is left, the app replies that the documents don't cover the question, without calling the LLM at all.
5. **Build the prompt:** the chunks are numbered and wrapped in tags, followed by the question:
   ```xml
   <sources>
   <source id="1" label="employee_handbook.md">
   ## Leave Policy
   Every full-time employee receives 24 days of paid annual leave per calendar year...
   </source>
   <source id="2" label="employee_handbook.md"> ... </source>
   </sources>

   Question: How many paid leave days do employees get?
   ```
   The system prompt tells the model to answer **only** from these sources, cite every claim as `[n]`, and say so when the answer isn't there.
6. **Generate:** the request is sent to the LLM with **streaming**, so the answer appears word by word, for example *"Full-time employees get 24 days of paid annual leave per year [1]..."*. The app shows the cited sources with their similarity scores underneath.

### Key concepts

| Concept | In one line |
|---|---|
| **Embedding** | A list of numbers representing the meaning of a text; similar meanings give nearby vectors. |
| **Cosine similarity** | How closely two vectors point in the same direction (1 = same meaning, 0 = unrelated). |
| **Vector index (FAISS)** | A data structure that finds the most similar vectors to a query quickly. |
| **Chunk overlap** | Repeating a few characters between neighbouring chunks so no sentence is split and lost. |
| **MMR** | Re-ranking that trades a little relevance for diversity, avoiding near-duplicate context. |
| **Grounding** | Forcing the answer to come from supplied sources, which reduces hallucination. |
| **Hit Rate@k / MRR** | How often the right document is in the top k results, and how high it is ranked. |

## ✨ Features
- 💬 **Chat UI** (Streamlit) with streaming answers, conversation memory and an expandable list of sources with similarity scores
- 📎 **Upload PDF, Markdown and text files** and build the index from the browser
- 🚀 **Ready-to-try demo:** sample documents are indexed automatically on first start, with a per-session question limit; the hosted demo runs at zero cost
- 🔖 **Grounded answers with citations** to file name and page number
- 🎯 **MMR re-ranking** for diverse, non-duplicate context, plus a **relevance threshold** that refuses off-topic questions
- 🔌 **Pluggable answer engine:** free Llama 3.3 70B on Groq, Claude, or a **no-LLM retrieval-only mode** that runs 100% free and offline
- 🔒 **Refusal fallback:** with Claude, uses the API's server-side fallback so a declined request is retried on a fallback model in the same call
- 📊 **Retrieval evaluation** script reporting **Hit Rate@k** and **MRR** on a labelled question set
- 🧪 **Unit tests** that run offline with deterministic fake embeddings (no GPU, no API key)
- 🐳 **Dockerfile** (CPU-only PyTorch, non-root user, health check) and **GitHub Actions CI** (lint, tests, Docker build)
- 🖥️ **CLI** for ingesting, asking and evaluating from the terminal

## 🛠️ Tech Stack
| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| LLM | Pluggable: Llama 3.3 70B via Groq (free tier), Claude via the Anthropic SDK, or retrieval-only (no LLM); all streaming |
| Orchestration | LangChain (`Document`, `RecursiveCharacterTextSplitter`, embeddings interface) |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (local, CPU) |
| Vector store | FAISS (`IndexFlatIP`, cosine similarity) with a custom MMR implementation |
| Document parsing | pypdf |
| UI | Streamlit |
| Quality | pytest, Ruff |
| DevOps | Docker, GitHub Actions |

## 📁 Project Structure
```
Rag-Doc-Assistant/
├── app.py                  # Streamlit chat UI
├── cli.py                  # ingest / ask / eval commands
├── rag/
│   ├── config.py           # settings from environment variables
│   ├── loaders.py          # PDF / Markdown / text loading with page metadata
│   ├── chunking.py         # recursive chunking with overlap
│   ├── embeddings.py       # Hugging Face embeddings (lazy import)
│   ├── vector_store.py     # FAISS store: cosine search, MMR, save/load
│   ├── prompt.py           # system prompt + numbered source context
│   ├── llm.py              # Answer generation: Groq / Claude / retrieval-only
│   ├── pipeline.py         # ingest → retrieve → generate
│   └── evaluate.py         # Hit Rate@k and MRR
├── data/sample/            # sample documents to try it out
├── eval/questions.jsonl    # labelled questions for retrieval evaluation
├── tests/                  # offline unit tests
├── Dockerfile
└── .github/workflows/ci.yml
```

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- Optional: a free [Groq API key](https://console.groq.com/keys) for generated answers. Without any key the app still works in retrieval-only mode.

### Install
```bash
git clone https://github.com/Sarfarajzkhan/Rag-Doc-Assistant.git
cd Rag-Doc-Assistant
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt   # pulls the small CPU-only PyTorch build
cp .env.example .env    # optional: put a free GROQ_API_KEY in .env
```

### Deploy free on Streamlit Community Cloud
1. Fork or push this repo to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
3. Choose this repo, branch `main`, main file `app.py`; under **Advanced settings** pick Python 3.12.
4. Optional: in **Secrets**, add `GROQ_API_KEY = "your-free-key"` for generated answers. With no secrets the app runs in free retrieval-only mode.
5. Deploy. The first start downloads the embedding model (about a minute), then the sample documents are ready to query.

No database is needed: the FAISS index is a file rebuilt from the documents, and uploaded files live only for the visitor's session.

### Run with Docker
```bash
docker build -t rag-document-assistant .
docker run -p 8501:8501 --env-file .env rag-document-assistant
```
Open http://localhost:8501.

## 💻 Usage

**Web app**
```bash
streamlit run app.py
```
Upload documents in the sidebar, click **Build index**, then ask questions.

**Command line**
```bash
python cli.py ingest data/sample                              # build and save the index
python cli.py ask "How many paid leave days do employees get?"
python cli.py ask "What does the Pro plan cost?" --retrieve-only   # show retrieved chunks, no LLM call
python cli.py eval eval/questions.jsonl                       # retrieval metrics
```

Answers cite their sources by number, and the CLI prints the source list after the answer:
```
Sources:
  [1] employee_handbook.md  (score 0.63)
```

## 📊 Evaluation
`cli.py eval` measures how well retrieval finds the right document for each labelled question:

- **Hit Rate@k:** share of questions where the expected document appears in the top k chunks
- **MRR (Mean Reciprocal Rank):** rewards putting the right document first (1st = 1.0, 2nd = 0.5, …)

Results on the bundled sample set (5 documents, 24 questions, several with overlapping topics such as "two-factor login" in both the IT policy and the product FAQ):

| Chunk size / overlap | Chunks | Hit Rate@1 | Hit Rate@3 | MRR |
|---|---|---|---|---|
| 800 / 120 | 6 | 91.7% | 91.7% | 0.917 |
| **300 / 50 (default)** | 18 | **100%** | **100%** | **1.000** |

Smaller chunks keep each section focused on one topic, so the right section is ranked first for every question. With 800-character chunks, two questions ranked the wrong document first or had their only match removed by the similarity threshold.

Add your own `{"question": ..., "expected_source": ...}` lines to `eval/questions.jsonl` to evaluate on your documents.

## 🧪 Testing & CI
```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```
Tests use LangChain's `DeterministicFakeEmbedding`, so they run in under a second with no GPU, model download or API key. GitHub Actions runs lint and tests on every push and pull request, then builds the Docker image.

## ⚙️ Configuration
All settings can be changed in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `RAG_LLM_PROVIDER` | `auto` | `auto`, `groq`, `claude` or `extractive` (auto picks Claude, then Groq, then retrieval-only by which key is set) |
| `GROQ_API_KEY` | – | Free Groq key for Llama answers |
| `RAG_GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `ANTHROPIC_API_KEY` | – | Optional Claude key |
| `RAG_LLM_MODEL` | `claude-opus-5-5` | Claude model used for answers |
| `RAG_LLM_EFFORT` | `medium` | Reasoning effort: `low`, `medium`, `high` |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `300` / `50` | Chunking |
| `RAG_TOP_K` | `4` | Chunks sent to the model |
| `RAG_MIN_SCORE` | `0.25` | Minimum cosine similarity to keep a chunk |
| `RAG_INDEX_DIR` | `index` | Where the FAISS index is saved |
| `RAG_MAX_QUESTIONS` | `10` | Questions per browser session in the web app (`0` = unlimited) |

## 🧩 Design Decisions
- **Local embeddings, hosted LLM:** embedding every chunk is the high-volume step, so it runs free on CPU; only the final answer calls an LLM, and that step is swappable (free Groq tier, Claude, or none).
- **FAISS used directly** instead of a wrapper, to keep full control of normalization, MMR and persistence (and to avoid the deprecated `langchain-community` package).
- **Numbered sources + "say you don't know" instruction** keep answers grounded and easy to verify.
- **Similarity threshold** stops the model from answering off-topic questions from weakly related text.
- **Lazy imports** keep tests and CI free of PyTorch, so the pipeline runs in seconds.

## 🔮 Future Improvements
- Hybrid search (BM25 keyword + vector) and a cross-encoder re-ranker
- Answer-quality evaluation (faithfulness / relevance) with an LLM judge
- Per-user collections and a persistent vector database (pgvector, Qdrant)
- FastAPI REST endpoint for integration with other apps

---
<p align="center">Developed by <a href="https://github.com/Sarfarajzkhan">Sarfaraj Khan</a> · MIT License</p>
