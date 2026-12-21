import json
import pickle
import re
from pathlib import Path
from typing import Dict, List

import chromadb
import pymupdf
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from src.subjects import get_doc_subject, load_subject_map

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_DIR / "data"
STORAGE_DIR = BACKEND_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
BM25_PATH = STORAGE_DIR / "bm25_index.pkl"

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "lexisync_chunks"


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_./^+-]+", text.lower())


def parse_slides(slides_dir: Path) -> List[Dict]:
    chunks = []
    if not slides_dir.exists():
        return chunks

    for pdf_path in sorted(slides_dir.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue
            chunks.append(
                {
                    "chunk_id": f"{pdf_path.stem}_p{page_idx}",
                    "source_id": pdf_path.name,
                    "modality": "slide",
                    "title": pdf_path.stem.replace("_", " "),
                    "location": f"{pdf_path.name}, p. {page_idx}",
                    "text": text,
                }
            )
        doc.close()
    return chunks


def parse_transcripts(transcripts_dir: Path) -> List[Dict]:
    chunks = []
    if not transcripts_dir.exists():
        return chunks

    for json_path in sorted(transcripts_dir.glob("*.json")):
        segments = json.loads(json_path.read_text(encoding="utf-8"))
        for idx, seg in enumerate(segments, start=1):
            text = seg.get("text", "").strip()
            if not text:
                continue
            start_time = seg.get("start_time", "00:00")
            end_time = seg.get("end_time", "")
            title = seg.get("lecture_title", json_path.stem.replace("_", " "))
            stamp = f"{start_time}-{end_time}" if end_time else start_time
            chunks.append(
                {
                    "chunk_id": f"{json_path.stem}_seg{idx}",
                    "source_id": json_path.name,
                    "modality": "transcript",
                    "title": title,
                    "location": f"{json_path.stem} @ {stamp}",
                    "text": text,
                }
            )
    return chunks


def parse_specs(specs_dir: Path) -> List[Dict]:
    chunks = []
    if not specs_dir.exists():
        return chunks

    for spec_path in sorted(specs_dir.glob("*.md")):
        raw = spec_path.read_text(encoding="utf-8").strip()
        sections = re.split(r"\n(?=##\s+)", raw)
        for idx, section in enumerate(sections, start=1):
            text = section.strip()
            if not text:
                continue
            first_line = text.splitlines()[0].lstrip("#").strip()
            chunks.append(
                {
                    "chunk_id": f"{spec_path.stem}_sec{idx}",
                    "source_id": spec_path.name,
                    "modality": "spec",
                    "title": first_line or spec_path.stem,
                    "location": f"{spec_path.name} ({first_line})",
                    "text": text,
                }
            )
    return chunks


def run_ingestion(embedder: SentenceTransformer | None = None) -> int:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    chunks = (
        parse_slides(DATA_DIR / "slides")
        + parse_transcripts(DATA_DIR / "transcripts")
        + parse_specs(DATA_DIR / "specs")
    )

    if not chunks:
        raise RuntimeError(f"No documents found inside {DATA_DIR}")

    subject_map = load_subject_map()
    for c in chunks:
        c["subject"] = get_doc_subject(c["modality"], c["source_id"], subject_map)

    if embedder is None:
        embedder = SentenceTransformer(EMBED_MODEL_NAME)

    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "source_id": c["source_id"],
                "modality": c["modality"],
                "title": c["title"],
                "location": c["location"],
                "subject": c["subject"],
            }
            for c in chunks
        ],
    )

    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)

    print(f"Indexed {len(chunks)} chunks into ChromaDB and BM25.")
    return len(chunks)


if __name__ == "__main__":
    run_ingestion()