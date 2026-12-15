from typing import List, Literal
from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_id: str
    modality: Literal["slide", "transcript", "spec"]
    title: str
    location: str
    quote: str


class ConventionConflict(BaseModel):
    topic: str
    conflict_type: Literal[
        "formula_scaling",
        "parameter_default",
        "frequency_bound",
        "notation",
        "assumption",
    ]
    source_a: Citation
    source_b: Citation
    explanation: str


class PrerequisiteItem(BaseModel):
    concept: str
    why_needed: str
    reference: Citation


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)


class QueryResponse(BaseModel):
    question: str
    grounded_answer: str
    citations: List[Citation]
    conflicts: List[ConventionConflict]
    prerequisites: List[PrerequisiteItem]
    retrieval_latency_ms: float