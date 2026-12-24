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

HF_API_URL = f"https://router.huggingface.co/hf-inference/models/{EMBED_MODEL_NAME}/pipeline/feature-extraction"


def get_embeddings(texts: List[str], normalize: bool = True) -> List[List[float]]:
    """Fetch dense embeddings via Hugging Face Inference API (no local PyTorch)."""
    token = os.getenv("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    resp = requests.post(
        HF_API_URL,
        headers=headers,
        json={"inputs": texts, "options": {"wait_for_model": True}},
        timeout=30,
    )
    resp.raise_for_status()
    arr = np.array(resp.json(), dtype=np.float32)

    if normalize:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms

    return arr.tolist()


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

        query_emb = get_embeddings([query], normalize=True)
        res = self.collection.query(
            query_embeddings=query_emb,
            n_results=k,
            where=where_filter,
        )
        return res["ids"][0] if res["ids"] else []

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