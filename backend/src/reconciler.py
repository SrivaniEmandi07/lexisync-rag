import os
import time
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from openai import APIError, OpenAI
from pydantic import BaseModel

try:
    from retriever import HybridRetriever
    from schemas import (
        Citation,
        ConventionConflict,
        PrerequisiteItem,
        QueryResponse,
    )
except ImportError:
    from src.retriever import HybridRetriever
    from src.schemas import (
        Citation,
        ConventionConflict,
        PrerequisiteItem,
        QueryResponse,
    )

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")


class ReconcilerLLMOutput(BaseModel):
    grounded_answer: str
    citations: List[Citation]
    conflicts: List[ConventionConflict]
    prerequisites: List[PrerequisiteItem]


SYSTEM_PROMPT = """You are LexiSync, a technical STEM study reconciler for AI, Machine Learning, and Signal Processing coursework.
You will be given a student question and retrieved context chunks from three modalities: lecture slides (slide), video lecture transcripts (transcript), and reference specifications (spec).

Your task:
1. grounded_answer: Synthesize a clear, technically accurate answer combining video intuition and formal equations. Every factual or mathematical claim must cite its source inline using [location]. Rely strictly on the provided chunks.
2. citations: List every source chunk you referenced with its exact source_id, modality, title, location, and a short verbatim quote.
3. conflicts: Carefully audit all retrieved chunks for contradictions or convention differences (e.g., formula scaling like 1/N vs 1/sqrt(N), default parameters like 50% vs 75% overlap, frequency band boundaries like 13-30 Hz vs 12-30 Hz, or regularization denominators). For each mismatch, populate source_a and source_b with exact verbatim quotes and explain why the difference matters in practice. If no conflict exists in the context, return an empty list.
4. prerequisites: Identify 1 to 2 foundational concepts mentioned or required to understand the answer and point to the exact source chunk where they appear.
"""


class ConventionReconciler:
    def __init__(self):
        api_key = os.getenv("LLM_API_KEY")
        base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

        if not api_key:
            raise RuntimeError("LLM_API_KEY is missing in backend/.env")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.retriever = HybridRetriever()

    @staticmethod
    def _format_context(chunks: List[dict]) -> str:
        blocks = []
        for idx, c in enumerate(chunks, start=1):
            blocks.append(
                f"--- CHUNK {idx} ---\n"
                f"source_id: {c['source_id']}\n"
                f"modality: {c['modality']}\n"
                f"title: {c['title']}\n"
                f"location: {c['location']}\n"
                f"content:\n{c['text']}"
            )
        return "\n\n".join(blocks)

    def query(self, question: str, top_k: int = 5) -> QueryResponse:
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(question, top_k=top_k, mode="hybrid_rerank")
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

        context_block = self._format_context(chunks)
        user_prompt = (
            f"Student Question:\n{question}\n\n"
            f"Retrieved Multi-Modal Context:\n{context_block}"
        )

        completion = None
        last_err = None
        for attempt in range(3):
            try:
                completion = self.client.beta.chat.completions.parse(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=ReconcilerLLMOutput,
                    temperature=0.1,
                )
                break
            except APIError as err:
                last_err = err
                time.sleep(2 * (attempt + 1))

        if completion is None:
            raise last_err

        parsed: ReconcilerLLMOutput = completion.choices[0].message.parsed
        return QueryResponse(
            question=question,
            grounded_answer=parsed.grounded_answer,
            citations=parsed.citations,
            conflicts=parsed.conflicts,
            prerequisites=parsed.prerequisites,
            retrieval_latency_ms=retrieval_ms,
        )


if __name__ == "__main__":
    reconciler = ConventionReconciler()
    res = reconciler.query("How is Welch's PSD normalized and what overlap should I use?")
    print(res.model_dump_json(indent=2))