import os
import pickle
from typing import Dict, List, Optional

import chromadb
import numpy as np
import requests

try:
    from ingest import (
        BM25_PATH,
        CHROMA_DIR,
        COLLECTION_NAME,
        EMBED_MODEL_NAME,
        run_ingestion,
        tokenize,
    )
except ImportError:
    from src.ingest import (
        BM25_PATH,
        CHROMA_DIR,
        COLLECTION_NAME,
        EMBED_MODEL_NAME,
        run_ingestion,
        tokenize,
    )



def get_embeddings(
    texts: List[str], normalize: bool = True, batch_size: int = 32
) -> List[List[float]]:
    """Fetch dense embeddings via Gemini API (no local PyTorch, no 402)."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable")

    model = "gemini-embedding-001"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents?key={api_key}"

    all_embeddings: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = {
            "requests": [
                {"model": f"models/{model}", "content": {"parts": [{"text": t}]}}
                for t in batch
            ]
        }
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        batch_vecs = [item["values"] for item in data["embeddings"]]
        arr = np.array(batch_vecs, dtype=np.float32)

        if normalize:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms

        all_embeddings.extend(arr.tolist())

    return all_embeddings


class HybridRetriever:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            self.collection = self.client.get_collection(COLLECTION_NAME)
        except Exception:
            run_ingestion()
            self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            self.collection = self.client.get_collection(COLLECTION_NAME)

        if not BM25_PATH.exists():
            run_ingestion()

        with open(BM25_PATH, "rb") as f:
            payload = pickle.load(f)
        self.bm25 = payload["bm25"]
        self.chunks: List[Dict] = payload["chunks"]
        self.chunk_map: Dict[str, Dict] = {c["chunk_id"]: c for c in self.chunks}

    def reload(self) -> None:
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection(COLLECTION_NAME)

        with open(BM25_PATH, "rb") as f:
            payload = pickle.load(f)
        self.bm25 = payload["bm25"]
        self.chunks = payload["chunks"]
        self.chunk_map = {c["chunk_id"]: c for c in self.chunks}

    def _dense_search(
        self, query: str, n_results: int = 15, subject: Optional[str] = None
    ) -> List[str]:
        if subject and subject != "all":
            matching_count = sum(
                1 for c in self.chunks if c.get("subject", "general") == subject
            )
            if matching_count == 0:
                return []
            k = min(n_results, matching_count)
            where_filter = {"subject": subject}
        else:
            if not self.chunks:
                return []
            k = min(n_results, len(self.chunks))
            where_filter = None

        try:
            query_emb = get_embeddings([query], normalize=True)
            res = self.collection.query(
                query_embeddings=query_emb,
                n_results=k,
                where=where_filter,
            )
            return res["ids"][0] if res["ids"] else []
        except Exception as e:
            print(f"[WARN] Dense search unavailable, falling back to BM25: {e}")
            return []

    def _bm25_search(
        self, query: str, n_results: int = 15, subject: Optional[str] = None
    ) -> List[str]:
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        sorted_indices = np.argsort(scores)[::-1]

        results: List[str] = []
        for idx in sorted_indices:
            if scores[idx] <= 0:
                break
            chunk = self.chunks[idx]
            if subject and subject != "all":
                if chunk.get("subject", "general") != subject:
                    continue
            results.append(chunk["chunk_id"])
            if len(results) >= n_results:
                break
        return results

    @staticmethod
    def _reciprocal_rank_fusion(
        dense_ids: List[str], bm25_ids: List[str], k: int = 60
    ) -> Dict[str, float]:
        rrf_scores: Dict[str, float] = {}
        for rank, cid in enumerate(dense_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
        for rank, cid in enumerate(bm25_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
        return rrf_scores

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        subject: Optional[str] = None,
    ) -> List[Dict]:
        active_subject = subject if (subject and subject != "all") else None
        dense_ids = self._dense_search(query, n_results=15, subject=active_subject)

        if mode == "dense_only":
            return [self.chunk_map[cid] for cid in dense_ids[:top_k]]

        bm25_ids = self._bm25_search(query, n_results=15, subject=active_subject)
        rrf_scores = self._reciprocal_rank_fusion(dense_ids, bm25_ids)
        ranked_ids = sorted(
            rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
        )[:top_k]

        results = []
        for cid in ranked_ids:
            enriched = dict(self.chunk_map[cid])
            enriched["rerank_score"] = round(float(rrf_scores[cid]), 4)
            results.append(enriched)
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    test_query = "How is Welch's PSD normalized and what overlap should I use?"
    hits = retriever.retrieve(test_query, top_k=4)
    for h in hits:
        print(
            f"[{h['modality'].upper()}] {h['location']} "
            f"(subject={h.get('subject', 'general')}, score={h.get('rerank_score')})"
        )
        print(f"  {h['text'][:110]}...\n")