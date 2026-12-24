# LexiSync — Multi-Modal RAG Study Reconciler

LexiSync is a full-stack Retrieval-Augmented Generation (RAG) web application that indexes **lecture slides (PDF), transcripts (JSON with timestamps), and reference specifications (Markdown)** to surface grounded answers and highlight convention discrepancies across sources.

**Live Demo:** [lexisync-rag.vercel.app](https://lexisync-rag.vercel.app)  
**Backend API Docs (Swagger UI):** [lexisync-backend.onrender.com/docs](https://lexisync-backend.onrender.com/docs)

> **Note for reviewers:** The backend runs on Render's free tier and spins down after inactivity. The first query after a pause may take ~30–50 seconds to wake up; subsequent queries respond quickly.

---

## Try It Out

Once the app loads, try asking questions against the pre-indexed signal processing corpus:
- *"How is Welch's PSD normalized and what overlap should I use?"*
- *"EEG Beta band frequency bounds"*
- *"How is the DFT forward transform scaled?"*

---

## Key Features

- **Multi-Modal Ingestion (`backend/src/ingest.py`):** Parses PDF slide decks page-by-page (`PyMuPDF`), timestamped JSON lecture transcripts, and Markdown specification docs split by `##` sections with subject tagging.
- **Hybrid Search + Reciprocal Rank Fusion (`backend/src/retriever.py`):** Combines dense semantic vector search (**ChromaDB**, cosine similarity) with sparse keyword search (**BM25Okapi**), fused via **Reciprocal Rank Fusion (RRF, `k=60`)**.
- **Grounded Answers with Inline Citations:** Enforces inline citation markers (`[1]`, `[2]`, …) tied to retrieved source chunks and supports LaTeX math formatting.
- **Graceful Degradation:** Wraps dense vector queries in a `try/except` fallback so the app silently falls back to BM25 retrieval instead of failing if the external embedding API is rate-limited or unreachable.
- **Production-Conscious Free-Tier Deployment:** Pre-built ChromaDB and BM25 indexes (`backend/storage/`) are committed to the repo to avoid heavy startup ingestion, and local `sentence-transformers`/`torch` dependencies were replaced with REST API calls to stay comfortably within Render's 512 MB RAM limit.

---

## Architecture & Tech Stack

| Layer | Technology | Hosting |
| :--- | :--- | :--- |
| **Frontend** | Next.js | Vercel (Hobby) |
| **Backend API** | FastAPI, Uvicorn, Pydantic | Render (Free Tier, 512 MB RAM) |
| **Vector Store** | ChromaDB (`PersistentClient`) | Disk-backed in repo |
| **Lexical Search** | `rank_bm25` (`BM25Okapi`) | Pickled index (`bm25_index.pkl`) |
| **Embeddings** | Gemini Embeddings (`gemini-embedding-001` via REST) | Google AI Studio API |
| **LLM Generation** | Groq | Groq API |
| **Document Parsing** | PyMuPDF (`pymupdf`) | Backend |

```text
Next.js (Vercel)
   │  HTTPS + CORS
   ▼
FastAPI (Render)
   ├── Dense Search ──► Gemini Embedding API ──► ChromaDB (cosine)
   ├── Sparse Search ──────────────────────────► BM25Okapi (fallback on API error)
   └── Reciprocal Rank Fusion (k=60) ──────────► Groq LLM ──► Cited Answer
```

---

## Project Structure

```text
lexisync-rag/
├── backend/
│   ├── api.py                 # FastAPI app, routes (/health, /subjects, /query), CORS
│   ├── requirements.txt       # Lightweight production dependencies (no PyTorch)
│   ├── data/                  # Source slides, transcripts, and Markdown specs
│   ├── storage/               # Pre-built ChromaDB store and bm25_index.pkl
│   └── src/
│       ├── ingest.py          # Multi-modal parser & indexer
│       ├── retriever.py       # HybridRetriever (dense + BM25 + RRF + fallback)
│       └── subjects.py        # Subject mapping helpers
└── frontend/                  # Next.js web client
```

---

## Local Setup

### 1. Backend
```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create `backend/.env` with your API keys:
```env
GEMINI_API_KEY=your_google_ai_studio_key
GROQ_API_KEY=your_groq_api_key
```

Run the backend server:
```bash
uvicorn api:app --reload --port 8000
```

### 2. Frontend
```bash
cd frontend
npm install
```

Create `frontend/.env.local`:
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

Start the dev server:
```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

---

## Engineering Challenges Solved

- **Eliminated Render OOM Crashes (512 MB RAM):** Removed local `torch` and `sentence-transformers` model loading in favor of lightweight REST calls to `gemini-embedding-001`.
- **Bypassed Cold-Start Ingestion & API Billing Gates:** Switched away from Hugging Face's router endpoint (which returned `402 Payment Required` on free credits) and committed the pre-built `backend/storage/` index for fast, predictable container boot.
- **Resolved Cross-Origin Deployment Issues:** Configured FastAPI `CORSMiddleware` for both the production domain (`https://lexisync-rag.vercel.app`) and Vercel preview URLs via `allow_origin_regex`.

---

## Author

**Srivani** — [GitHub](https://github.com/SrivaniEmandi07)