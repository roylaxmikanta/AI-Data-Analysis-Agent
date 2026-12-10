<div align="center">

# 📊 AI Data Analysis Agent

### Upload any dataset. Get instant insights, beautiful visualizations, and a Hybrid RAG AI chatbot — all for free.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Groq](https://img.shields.io/badge/Groq-gpt--oss--120b-FF6B35?style=for-the-badge)](https://groq.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-1C3C3C?style=for-the-badge)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-Dense_Search-0066CC?style=for-the-badge)](https://faiss.ai)
[![BM25](https://img.shields.io/badge/BM25-Sparse_Search-8B5CF6?style=for-the-badge)](https://github.com/dorianbrown/rank_bm25)
[![Tavily](https://img.shields.io/badge/Tavily-Web_Search-FF8C00?style=for-the-badge)](https://tavily.com)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

<br/>

> **Hybrid RAG with BM25 + FAISS → RRF → CRAG Grading → Auto-Retry → Natural Single-Sentence Generation. Lightning-fast via Groq.**

</div>

---

## 🌟 What Is This?

**AI Data Analysis Agent** is a fully local, free-to-use data exploration platform built with Streamlit. Upload a CSV or Excel file and get:

- 📋 **Instant dataset overview** with smart statistics
- 📈 **15+ interactive charts** auto-generated from your data
- 🤖 **Hybrid RAG chatbot** — clean, complete single-sentence answers powered by BM25 + FAISS Hybrid Retrieval, Reciprocal Rank Fusion, CRAG Document Grading, auto-retry, pandas code execution, and persistent memory

No OpenAI key. No monthly bill. Get a free Groq API key and start analyzing instantly.

---

## 🚀 Key Features & Response Formatting

### 💡 Natural Single-Sentence Answer Formatting
The chatbot answers questions directly in clean, complete natural sentences (e.g., *"Croatia lost the 2018 World Cup final match."*) without cluttering response text with raw internal bracket tags (like `[Pandas Result]` or `[1]`). Clean pill badges in the UI indicate the answer origin (e.g. 📊 **Computed from dataset**, 🗄️ **From dataset**, 🌐 **Web search result**).

---

## 💡 How Hybrid RAG Works & Storage Deep Dive

### 1. Document Chunking & Indexing Strategy
When a dataset (CSV/Excel) is loaded, `data/loader.py` computes an **MD5 checksum hash** of the raw file contents (`file_hash`). `data/chunker.py` transforms the DataFrame into 4 distinct text chunk types:

| Chunk Type | Purpose & Content | Example |
|---|---|---|
| **Row Chunks** | Serializes rows in batches of 50 as `col: val \| col: val` for record lookup. | `Year: 2018 \| Winner: France \| Runner-up: Croatia` |
| **Stats Chunk** | Textual summary of numeric columns via `describe()`. | `Age: mean=34.2, std=8.1, min=18, max=65` |
| **Column Info** | Data types, null cell counts, unique value counts per column. | `Age: dtype=int64, non_null=998, null=2 (0.2%), unique=47` |
| **Correlation** | Pearson correlation matrix serialized as text. | `Salary: Age=0.72, YearsExp=0.81` |

---

### 2. Hybrid Retrieval & Execution Workflow

```
                        ┌─────────────┐
                        │  User Query │
                        └──────┬──────┘
                               │
                               ▼
                      ┌─────────────────┐
                      │  Intent Router  │◄─── new_query / follow_up / comparison
                      └────────┬────────┘
                               │
               ┌───────────────┴───────────────┐
               │        Hybrid Retrieval        │
               │                               │
               ▼                               ▼
    ┌─────────────────────┐        ┌─────────────────────┐
    │  Keyword Search     │        │  Semantic Search    │
    │  BM25 Sparse Index  │        │  FAISS Vector Store │
    └──────────┬──────────┘        └──────────┬──────────┘
               │                               │
               └───────────────┬───────────────┘
                               │
                               ▼
                  ┌────────────────────────┐
                  │  Reciprocal Rank       │
                  │  Fusion (RRF)          │◄─── merges BM25 + FAISS rankings
                  └────────────┬───────────┘
                               │
                               ▼
                  ┌────────────────────────┐
                  │  Is Comparison Query?  │
                  └────────────┬───────────┘
                    No │       │ Yes
                       │       ▼
                       │  ┌─────────────────────┐
                       │  │ Pre-Rerank          │◄─── Round Robin Interleave
                       │  │ Round Robin         │
                       │  └──────────┬──────────┘
                       │             │
                       └──────┬──────┘
                              │
                              ▼
                  ┌────────────────────────┐
                  │  Cross-Encoder         │◄─── ms-marco-MiniLM-L-6-v2
                  │  Reranker              │     scores every (query, doc) pair
                  └────────────┬───────────┘
                               │
                               ▼
                  ┌────────────────────────┐
                  │  Quality Gate (2-stage)│◄─── rerank score decides
                   │  GOOD / borderline /   │     GOOD≥0.60 · grader · POOR<0.25
                  └────────────┬───────────┘
                               │
                               ▼
                  ┌────────────────────────┐
                  │  Context is good?      │◄─── quality_score ≥ QUALITY_THRESHOLD
                  └────────────┬───────────┘
              No │             │ Yes
              (rewrite)          │ (proceed)
                  │             ▼
                  │  ┌─────────────────────────────────┐
                  │  │  Pandas Direct Query            │◄─── LLM writes Python
                  │  │  + Tavily Web (news only)       │     executed on DataFrame
                  │  └──────────────┬──────────────────┘
                  │                 │
                  │                 ▼
                  │  ┌─────────────────────────────────┐
                  │  │  Groq LLM (GROQ_MODEL)          │◄─── Token streaming
                  │  │  (Natural single sentence)      │
                  │  └──────────────┬──────────────────┘
                  │                 │
                  │                 ▼
                  │  ┌─────────────────────────────────┐
                  │  │  Streamed Response + Trace      │
                  │  │  (Clean natural text + UI badge)│
                  │  └──────────────┬──────────────────┘
                  │
                  ▼
       ┌─────────────────────┐
       │  Query Rewrite      │──► retry 1: schema-aware keyword rewrite
       │  & Retry            │
       └─────────────────────┘
```

#### Step-by-Step Retrieval & Execution:
1. **Intent Routing**: Classifies the query as `new_query`, `follow_up`, or `comparison`. Follow-ups automatically enrich the prompt with prior turn context.
2. **Hybrid Retrieval**: Runs sparse BM25 keyword search and FAISS dense vector search (with real distances) for the original query **and** any rewrites, capturing both exact terminology and semantic intent.
3. **Reciprocal Rank Fusion (RRF)**: Merges *every* ranked list (original + rewrites) using rank-position scoring — the original query always stays in the mix.
4. **Comparison Interleaving**: For comparison queries, candidate chunks are round-robin interleaved per entity to ensure balanced entity coverage before reranking.
5. **Cross-Encoder Reranking**: Uses `ms-marco-MiniLM-L-6-v2` to score the **full** chunk (token-truncated, `batch_size=16`) and returns sigmoid-normalised 0–1 relevance scores.
6. **2-Stage Quality Gate** (cheap → expensive):
   - **Stage 1 (free, local)** — if the top-1 rerank score ≥ `RERANK_STRONG` (0.60) the context is GOOD, no LLM call.
   - **Stage 2 (borderline)** — if `RERANK_WEAK` (0.25) ≤ top-1 < `RERANK_STRONG`, a **single batched** CRAG grader call returns a JSON `[1,0,1,1,0]` verdict (one LLM call per attempt, fail-open).
   - If top-1 < `RERANK_WEAK` the context is POOR immediately (no LLM call).
7. **Query Rewrite & Retry**: Only on POOR quality. Retry 1 = schema-aware keyword rewrite (column names + sample values are injected into the prompt); Retry 2 = HyDE (or decomposition). Up to `MAX_RETRIES` (2). The **best attempt** (highest top rerank score) is always kept; only a best score below `RERANK_FLOOR` (0.10) yields no docs and triggers web search.
8. **Pandas Code Execution**: For exact aggregations, minimums/maximums, or filtering, the LLM generates a single-line pandas expression, evaluated in a restricted sandbox (`__builtins__` disabled, forbidden tokens rejected) on `df`.
9. **Automatic Web Search Fallback (Tavily)**: Runs when the dataset + pandas yield nothing, **or** the question contains live-info keywords (`needs_web_search`).
10. **Answer Not Found Fallback**: If web search also yields no results, the system explicitly responds: `"Answer not found in dataset or web search."`
11. **Single-Sentence Response Generation**: The Groq LLM (model from `GROQ_MODEL`) synthesizes context into a clean, complete single-sentence answer without bracketed tag noise.
12. **Retrieval Trace**: Every run emits a `RetrievalTrace` (intent, queries, hit counts, rerank scores, quality + source, retries, fallbacks, per-stage timings) shown in the UI's "How I found this" panel and stored with the message.

> **Tunables** (env vars, see `core/config.py`): `RERANK_STRONG` (0.60), `RERANK_WEAK` (0.25), `QUALITY_THRESHOLD` (0.40), `MAX_RETRIES` (2), `RERANK_FLOOR` (0.10), `FAISS_TOP_K` (6).

---

### 💾 Where & How Data, Indices, and History Are Stored

All storage operations occur **100% locally** within the project folder. No external database or cloud storage is required.

```
AI-Data-Analysis-Agent/
├── .faiss_cache/                 ← Local FAISS Vector Index Cache
│   └── <file_hash>/
│       ├── index.faiss            ← Serialized FAISS index
│       └── index.pkl              ← Docstore metadata & chunk mappings
│
├── .chat_history/                ← Persistent Session JSON Store
│   └── <file_hash>.json           ← Conversation history per dataset
│
└── logs/                         ← Rotating Application Logs
    └── app.log                    ← System execution logs (5MB rotating)
```

#### 1. FAISS Vector Cache (`.faiss_cache/<file_hash>/`)
- **Location**: `.faiss_cache/<MD5_HASH>/`
- **Files**: `index.faiss` and `index.pkl`
- **How it works**:
  When a file is loaded, its MD5 hash is calculated. If a folder matching `<file_hash>` exists in `.faiss_cache/`, FAISS loads the index instantly from disk, bypassing embedding re-computation. If not, HuggingFace `all-MiniLM-L6-v2` generates embeddings, builds the FAISS index, and saves it to `.faiss_cache/` for future instant loads.

#### 2. Persistent Chat History (`.chat_history/<file_hash>.json`)
- **Location**: `.chat_history/<MD5_HASH>.json`
- **Format**: JSON array of message objects containing:
  - `role`: `"user"` or `"assistant"`
  - `content`: Message text
  - `source_type`: `"dataset"`, `"pandas+dataset"`, `"web"`, etc.
  - `timestamp`: ISO-8601 UTC timestamp
- **How it works**:
  Every question and answer pair is appended and saved immediately to `.chat_history/<file_hash>.json`. When a user re-uploads or opens a previously analyzed dataset, the app detects `<file_hash>` and restores the full conversation history automatically.

#### 3. Application Logging (`logs/app.log`)
- **Location**: `logs/app.log`
- **How it works**:
  Uses a `RotatingFileHandler` with a maximum size of 5 MB and 3 backup log files. Logs capture pipeline execution details including intent routing, retrieved chunk counts, pandas expression evaluation, CRAG grading scores, and timing.

---

## 📁 Project Structure

```
AI-Data-Analysis-Agent/
├── app.py                         ← Streamlit entry point
├── ai_data_analyst.py             ← Original monolith (preserved, still works)
├── requirements.txt               ← All dependencies
├── .env                           ← API keys & configuration
├── verify_imports.py              ← Environment verification script
│
├── core/
│   ├── config.py                  ← Env vars: Groq model, Tavily, RAG, persistence config
│   └── logger.py                  ← Centralized get_logger() factory
│
├── data/
│   ├── loader.py                  ← CSV/Excel loading + preprocessing + file hashing
│   └── chunker.py                 ← DataFrame → 4 types of text chunks
│
├── rag/
│   ├── embedder.py                ← HuggingFace embeddings (cached via @st.cache_resource)
│   ├── vector_store.py            ← FAISS index build / disk-save / load (3-tier cache)
│   ├── bm25_index.py              ← BM25 sparse keyword index
│   ├── intent_router.py           ← Intent routing: new / follow-up / comparison
│   ├── rrf.py                     ← Reciprocal Rank Fusion + Round Robin interleaving
│   ├── crag_grader.py             ← CRAG document relevance grader
│   ├── retriever.py               ← Full hybrid RAG pipeline orchestrator
│   ├── reranker.py                ← Cross-encoder reranking (ms-marco-MiniLM)
│   ├── query_rewriter.py          ← Query rewriting + web trigger detection
│   └── persistence.py             ← Chat history save/load/clear per file hash
│
├── ui/
│   ├── styles.py                  ← Global CSS (glassmorphism dark theme)
│   ├── overview.py                ← Tab 1: Dataset Overview
│   ├── visualizations.py          ← Tab 2: 15+ Plotly charts
│   └── chatbot.py                 ← Tab 3: Hybrid RAG Chatbot UI
│
├── utils/
│   └── helpers.py                 ← Shared utilities
│
├── .faiss_cache/                  ← Local FAISS vector cache (auto-created, gitignored)
├── .chat_history/                 ← Persistent chat sessions (auto-created, gitignored)
└── logs/                          ← Rotating log files (auto-created, gitignored)
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **UI** | [Streamlit](https://streamlit.io) | Web interface & streaming (`st.write_stream`) |
| **LLM Engine** | [Groq API](https://groq.com) | Ultra-fast inference with `openai/gpt-oss-120b` |
| **RAG Orchestration** | [LangChain](https://langchain.com) | Prompt templates, hybrid chains, streaming |
| **Vector Store** | [FAISS](https://faiss.ai) | Dense vector similarity search |
| **Sparse Index** | [Rank-BM25](https://github.com/dorianbrown/rank_bm25) | BM25 keyword retrieval |
| **Embeddings** | [sentence-transformers](https://sbert.net) | `all-MiniLM-L6-v2` — free, 100% local |
| **Reranking** | [CrossEncoder](https://sbert.net) | `ms-marco-MiniLM-L-6-v2` precision scoring |
| **Web Search** | [Tavily](https://tavily.com) | Grounded web search fallback |
| **Visualization** | [Plotly](https://plotly.com/python) | 15+ interactive Plotly charts |
| **Data Engine** | [Pandas](https://pandas.pydata.org) | Dataset manipulation & Python pandas execution |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/roylaxmikanta/AI-Data-Analysis-Agent.git
cd AI-Data-Analysis-Agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure `.env`
Create or edit `.env` in the root folder:

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
ENABLE_WEB_SEARCH=true
GROQ_MODEL=openai/gpt-oss-120b
```

### 4. Run the application
```bash
python run.py
```

Open your browser at **[http://localhost:8000](http://localhost:8000)** 🎉

---

## 🐳 Docker

```bash
docker compose up -d --build      # then open http://localhost:7860
docker compose down
```
Uses `.env` for keys. Chats/uploads persist in the mounted `.chats/`, `.uploads/`, `.faiss_cache/` folders.

---

## ☁️ Free public deployment (Hugging Face Spaces)

Hugging Face Spaces (Docker) is free, has 16 GB RAM (needed for the embedding/reranker models) and gives you a public `https://<user>-ai-data-analysis-agent.hf.space` link.

1. Create a token with **Write** permission: https://huggingface.co/settings/tokens
2. Deploy (re-run the same command to publish updates):
   ```powershell
   $env:HF_TOKEN = "hf_xxx"
   python deploy_hf.py
   ```
   `deploy_hf.py` reads `GROQ_API_KEY` / `TAVILY_API_KEY` from `.env` and stores them as private Space secrets.

Notes: free Spaces sleep after ~48 h idle (they wake on the next visit) and storage is ephemeral — uploaded data/chats reset when the Space restarts. Each visitor only sees their own chats (cookie-based), and requests are rate-limited to protect your Groq quota.

---

## 🌐 Run the web app (FastAPI + custom UI)

The primary front-end is a hand-written HTML/CSS/JS UI served by FastAPI
(no Streamlit). The old Streamlit app is preserved in `legacy_streamlit/`.

```bash
# 1. Install deps (first time)
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Set keys in .env  (GROQ_API_KEY, GROQ_MODEL, optional TAVILY_API_KEY, APP_NAME, USER_NAME)

# 3. Run
python run.py
#    or: uvicorn server.main:app --reload --port 8000
```

Open **http://localhost:8000**.

- `APP_NAME` (default `AI Data Analyst`) sets the product name.
- Dark/light theme is persisted in `.app_state/prefs.json` (no flash on refresh).
- Chats live in `.chats/<id>.json`, uploads in `.uploads/`, all git-ignored.
- API docs: http://localhost:8000/api/docs

### Legacy Streamlit app (optional)
```bash
streamlit run legacy_streamlit/app.py
```

---

## 📄 License
This project is licensed under the [MIT License](LICENSE) — free to use, modify and distribute.
