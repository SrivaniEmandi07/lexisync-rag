import json
import os
import re
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Optional

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel, Field

from src.ingest import DATA_DIR, run_ingestion
from src.reconciler import ConventionReconciler
from src.schemas import QueryResponse

from datetime import datetime, timezone

from src.subjects import (
    DEFAULT_SUBJECT,
    get_doc_subject,
    load_subject_map,
    normalize_subject,
    remove_doc_subject,
    set_doc_subject,
)

reconciler: Optional[ConventionReconciler] = None

ALLOWED_EXT = {
    "slide": {".pdf"},
    "spec": {".md", ".txt", ".pdf"},
    "transcript": {".json", ".srt", ".vtt", ".mp3", ".mp4", ".m4a", ".wav"},
}

AUDIO_EXT = {".mp3", ".mp4", ".m4a", ".wav"}
SUBTITLE_EXT = {".srt", ".vtt"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global reconciler
    # Load ChromaDB, BM25, embedding model, and cross-encoder once at startup
    reconciler = ConventionReconciler()
    yield
    reconciler = None


app = FastAPI(
    title="LexiSync RAG API",
    description="Multi-modal hybrid RAG API with convention conflict detection for STEM coursework.",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
extra_origin = os.getenv("FRONTEND_ORIGIN")
if extra_origin:
    allowed_origins.append(extra_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://lexisync-rag.vercel.app",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    subject: Optional[str] = None

def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _convert_spec_to_md(raw: bytes, ext: str, stem: str) -> str:
    if ext == ".pdf":
        doc = pymupdf.open(stream=raw, filetype="pdf")
        sections = []
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                sections.append(f"## Page {idx}\n{text}")
        doc.close()
        return "\n\n".join(sections)

    text = raw.decode("utf-8", errors="ignore").strip()
    if ext == ".txt" and not text.startswith("#"):
        return f"## {stem.replace('_', ' ')}\n{text}"
    return text


def _parse_subtitles_to_segments(raw_text: str, lecture_title: str) -> list[dict]:
    # Strip optional WEBVTT header and split on blank lines
    cleaned = re.sub(r"^WEBVTT.*?\n\s*\n", "", raw_text.strip(), flags=re.DOTALL)
    blocks = re.split(r"\n\s*\n", cleaned)
    segments = []
    time_pattern = re.compile(
        r"(\d{1,2}:)?(\d{2}:\d{2})[.,]\d{3}\s*-->\s*(\d{1,2}:)?(\d{2}:\d{2})[.,]\d{3}"
    )

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        match = None
        time_idx = -1
        for i, line in enumerate(lines):
            match = time_pattern.search(line)
            if match:
                time_idx = i
                break
        if not match:
            continue

        start = (match.group(1) or "") + match.group(2)
        end = (match.group(3) or "") + match.group(4)
        text = " ".join(lines[time_idx + 1 :]).strip()
        if text:
            segments.append(
                {
                    "start_time": start,
                    "end_time": end,
                    "lecture_title": lecture_title,
                    "text": text,
                }
            )
    return segments


def _transcribe_audio_to_segments(
    raw: bytes, filename: str, lecture_title: str
) -> list[dict]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not set in the backend environment.",
        )

    client = Groq(api_key=api_key)
    transcription = client.audio.transcriptions.create(
        file=(filename, BytesIO(raw)),
        model="whisper-large-v3-turbo",
        response_format="verbose_json",
    )

    raw_segments = getattr(transcription, "segments", None) or []
    segments = []
    for seg in raw_segments:
        text = (seg.get("text") if isinstance(seg, dict) else getattr(seg, "text", "")).strip()
        if not text:
            continue
        start = seg.get("start") if isinstance(seg, dict) else getattr(seg, "start", 0.0)
        end = seg.get("end") if isinstance(seg, dict) else getattr(seg, "end", start)
        segments.append(
            {
                "start_time": _format_mmss(float(start)),
                "end_time": _format_mmss(float(end)),
                "lecture_title": lecture_title,
                "text": text,
            }
        )

    if not segments:
        full_text = (getattr(transcription, "text", "") or "").strip()
        if full_text:
            segments.append(
                {
                    "start_time": "00:00",
                    "end_time": "",
                    "lecture_title": lecture_title,
                    "text": full_text,
                }
            )
    return segments

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "reconciler_ready": reconciler is not None,
        "model": reconciler.model if reconciler else None,
    }


@app.post("/query", response_model=QueryResponse)
def run_query(payload: QueryRequest):
    if reconciler is None:
        raise HTTPException(status_code=503, detail="Reconciler is not initialized.")

    try:
        active_subject = (
            normalize_subject(payload.subject)
            if payload.subject and payload.subject.lower() != "all"
            else None
        )
        return reconciler.query(
            payload.question,
            top_k=payload.top_k,
            subject=active_subject,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM reconciliation failed: {exc}")


@app.post("/ingest")
async def ingest_file(
    file: UploadFile = File(...),
    modality: str = Form("slide"),
    subject: str = Form(DEFAULT_SUBJECT),
):
    if reconciler is None:
        raise HTTPException(status_code=503, detail="Reconciler is not initialized.")

    if modality not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail="Modality must be slide, transcript, or spec.",
        )

    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem
    allowed = sorted(ALLOWED_EXT[modality])

    if ext not in ALLOWED_EXT[modality]:
        raise HTTPException(
            status_code=400,
            detail=f"{modality} uploads must be one of: {', '.join(allowed)}",
        )

    raw = await file.read()
    target_dir = DATA_DIR / f"{modality}s"
    target_dir.mkdir(parents=True, exist_ok=True)

    if modality == "slide":
        saved_name = filename
        (target_dir / saved_name).write_bytes(raw)

    elif modality == "spec":
        md_text = _convert_spec_to_md(raw, ext, stem)
        if not md_text.strip():
            raise HTTPException(status_code=400, detail="No readable text found in spec.")
        saved_name = f"{stem}.md"
        (target_dir / saved_name).write_text(md_text, encoding="utf-8")

    else:  # transcript
        lecture_title = stem.replace("_", " ")
        if ext == ".json":
            segments = json.loads(raw.decode("utf-8"))
            if not isinstance(segments, list):
                raise HTTPException(
                    status_code=400,
                    detail="Transcript JSON must be a list of segment objects.",
                )
        elif ext in SUBTITLE_EXT:
            segments = _parse_subtitles_to_segments(
                raw.decode("utf-8", errors="ignore"), lecture_title
            )
        elif ext in AUDIO_EXT:
            try:
                segments = _transcribe_audio_to_segments(raw, filename, lecture_title)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Groq Whisper transcription failed: {exc}",
                )
        else:
            raise HTTPException(status_code=400, detail="Unsupported transcript format.")

        if not segments:
            raise HTTPException(status_code=400, detail="No transcript segments extracted.")

        saved_name = f"{stem}.json"
        (target_dir / saved_name).write_text(
            json.dumps(segments, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    assigned_subject = set_doc_subject(modality, saved_name, subject)
    total_chunks = run_ingestion()
    reconciler.retriever.reload()

    return {
        "source_id": saved_name,
        "modality": modality,
        "chunks_indexed": total_chunks,
        "subject": assigned_subject,
    }

@app.get("/subjects")
async def list_subjects():
    subject_map = load_subject_map()
    subjects = {DEFAULT_SUBJECT}
    for subj in subject_map.values():
        subjects.add(subj)
    return {"subjects": sorted(subjects)}

@app.get("/documents")
async def list_documents(subject: Optional[str] = None):
    subject_map = load_subject_map()
    filter_subj = (
        normalize_subject(subject)
        if subject and subject.lower() != "all"
        else None
    )
    docs = []
    for modality in ("slide", "spec", "transcript"):
        folder = DATA_DIR / f"{modality}s"
        if not folder.exists():
            continue
        for file_path in sorted(folder.iterdir()):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            doc_subject = get_doc_subject(modality, file_path.name, subject_map)
            if filter_subj and doc_subject != filter_subj:
                continue
            stat = file_path.stat()
            docs.append(
                {
                    "source_id": file_path.name,
                    "modality": modality,
                    "subject": doc_subject,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
    return {"documents": docs, "total": len(docs)}

@app.delete("/documents/{modality}/{source_id}")
async def delete_document(modality: str, source_id: str):
    if reconciler is None:
        raise HTTPException(status_code=503, detail="Reconciler is not initialized.")

    if modality not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail="Modality must be slide, transcript, or spec.",
        )

    safe_name = Path(source_id).name
    target_path = DATA_DIR / f"{modality}s" / safe_name

    if not target_path.exists() or not target_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {safe_name}")

    target_path.unlink()
    remove_doc_subject(modality, safe_name)

    total_chunks = run_ingestion()
    reconciler.retriever.reload()

    return {
        "deleted": safe_name,
        "modality": modality,
        "chunks_indexed": total_chunks,
    }