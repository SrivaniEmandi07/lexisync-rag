import os
import re
import time
from pathlib import Path
from typing import List, Optional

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
1. grounded_answer: Synthesize a single, clear, concise technical answer combining video intuition and formal equations. Do NOT repeat paragraphs or restate the same point. Format all math expressions using standard LaTeX—use $...$ for inline math (e.g., $\frac{1}{\sqrt{N}}$) and $$...$$ for display equations. Do NOT mix Unicode math symbols like Σ, π, or √ with raw ^{} or _{} braces. Every factual claim and equation MUST include an inline citation like [1] or [2] matching the 1-based order of your citations list (for example: "...includes a $1/N$ factor [1].")—do NOT write filenames, source_id values, or timestamps inside the brackets. Rely strictly on the provided chunks.
2. citations: List every source chunk you referenced with its exact source_id, modality, title, location (including section heading or timestamp), and a short verbatim quote.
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

    @staticmethod
    def _dedupe_answer(text: str) -> str:
        if not text:
            return text

        # Normalize missing spaces after periods (e.g. "metrics.The" -> "metrics. The")
        cleaned = re.sub(r"\.([A-Z])", r". \1", text.strip())

        # Split into sentences and drop repeated ones (ignoring [1]/[2] citation differences)
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        seen = set()
        unique = []
        for s in sentences:
            fingerprint = re.sub(r"\[\d+\]|[^a-z0-9]", "", s.lower())
            if not fingerprint or fingerprint in seen:
                continue
            seen.add(fingerprint)
            unique.append(s)

        return " ".join(unique)

    def query(
        self, question: str, top_k: int = 5, subject: Optional[str] = None
    ) -> QueryResponse:
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(
            question, top_k=top_k, mode="hybrid_rerank", subject=subject
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

        if not chunks:
            scope = f"the '{subject}' subject" if subject and subject != "all" else "your library"
            return QueryResponse(
                question=question,
                grounded_answer=(
                    f"No matching documents were found in {scope}. "
                    "Upload slides, specs, or transcripts to this subject and try again."
                ),
                citations=[],
                conflicts=[],
                prerequisites=[],
                retrieval_latency_ms=retrieval_ms,
            )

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
            grounded_answer=self._dedupe_answer(parsed.grounded_answer),
            citations=parsed.citations,
            conflicts=parsed.conflicts,
            prerequisites=parsed.prerequisites,
            retrieval_latency_ms=retrieval_ms,
        )


if __name__ == "__main__":
    reconciler = ConventionReconciler()
    res = reconciler.query("How is Welch's PSD normalized and what overlap should I use?")
    print(res.model_dump_json(indent=2))