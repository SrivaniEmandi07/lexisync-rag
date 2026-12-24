# LexiSync — Multi-Modal RAG Study Reconciler

LexiSync is a full-stack Retrieval-Augmented Generation (RAG) web application that indexes **lecture slides (`.pdf`), reference specs and lab manuals (`.pdf`), and lecture recordings or subtitles (`.mp3`, `.mp4`, `.m4a`, `.srt`)** to return grounded, citation-backed answers and surface convention discrepancies across sources.

**Live Demo:** [lexisync-rag.vercel.app](https://lexisync-rag.vercel.app)  
**Backend API Docs (Swagger UI):** [lexisync-backend.onrender.com/docs](https://lexisync-backend.onrender.com/docs)

> **Note for reviewers:** The backend runs on Render's free tier and spins down after inactivity. The first request after a pause may take ~30–50 seconds to wake up; subsequent queries respond quickly.

---

## Screenshots

| Home & Query Interface | Grounded Answer & Citations |
| :---: | :---: |
| ![LexiSync Home](docs/empty-state.png) | ![LexiSync Answer](docs/chat-view.png) |

---

## Try It Out

Once the app loads, try these queries against the pre-indexed signal processing corpus:
- *"How is Welch's PSD normalized and what overlap should I use?"*
- *"EEG Beta band frequency bounds"*
- *"How is the DFT forward transform scaled?"*

---

## What Makes It Stand Out

- **Multi-Modal Upload & Indexing (`backend/src/ingest.py`):** Supports uploading and indexing course materials across multiple modalities directly from the UI:
  - **Lecture Slides** (`.pdf`)
  - **Reference Spec / Lab Manual** (`.pdf`)
  - **Lecture Recording / Subtitles** (`.mp3`, `.mp4`, `.m4a`, `.srt`)
- **Hybrid Search + Reciprocal Rank Fusion (`backend/src/retriever.py`):** Combines dense semantic vector search (**ChromaDB**, cosine similarity) with sparse keyword matching (**BM25Okapi**), merged with **Reciprocal Rank Fusion (`k=60`)** for stronger precision across both technical terms and natural-language questions.
- **Strict Grounding & Inline Citations:** Prompts enforce inline citation markers (`[1]`, `[2]`, …) mapped directly to retrieved chunks, with LaTeX math formatting support.
- **Resilient Fallback Design:** Wraps dense vector retrieval in a `try/except` fallback so queries gracefully fall back to BM25 instead of returning a `500` error if the external embedding API is rate-limited or unreachable.
- **Free-Tier Production Engineering:** Replaced memory-heavy local `sentence-transformers`/`torch` models with lightweight REST calls (`gemini-embedding-001`) to stay comfortably within Render's 512 MB RAM cap, and committed the pre-built `backend/storage/` index to avoid slow or fragile startup ingestion.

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
├── docs/                      # App screenshots for README
│   ├── empty-state.png
│   └── chat-view.png
├── backend/
│   ├── api.py                 # FastAPI app, routes (/health, /subjects, /query), CORS
│   ├── requirements.txt       # Lightweight production dependencies (no PyTorch)
│   ├── data/                  # Pre-indexed source course materials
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

Create `backend/.env`:
```env
GEMINI_API_KEY=your_google_ai_studio_key
GROQ_API_KEY=your_groq_api_key
```

Run the server:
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

## Deployment Challenges Solved

- **Render 512 MB OOM Crashes:** Removed local `torch` and `sentence-transformers` model loading in favor of lightweight REST calls to `gemini-embedding-001`.
- **Cold-Start Ingestion & Billing Gates:** Replaced the Hugging Face router endpoint (which returned `402 Payment Required` on free credits) and committed the pre-built `backend/storage/` index for fast, predictable container boot.
- **Cross-Origin Requests in Production:** Configured FastAPI `CORSMiddleware` for both `https://lexisync-rag.vercel.app` and Vercel preview deployments via `allow_origin_regex`.

---

## Author

**Srivani** — [GitHub](https://github.com/SrivaniEmandi07)