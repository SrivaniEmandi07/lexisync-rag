import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.reconciler import ConventionReconciler
from src.schemas import QueryResponse

reconciler: Optional[ConventionReconciler] = None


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
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)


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
        return reconciler.query(payload.question, top_k=payload.top_k)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM reconciliation failed: {exc}")