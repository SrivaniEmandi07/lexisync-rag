import time
from typing import Dict, List

try:
    from retriever import HybridRetriever
except ImportError:
    from src.retriever import HybridRetriever

BENCHMARK_QUERIES = [
    {
        "question": "How is Welch's PSD normalized and what overlap percentage is recommended?",
        "expected_ids": ["DSP_ML_Lecture04_p2", "scipy_mne_reference_spec_sec3"],
    },
    {
        "question": "What is the scaling factor in the forward Discrete Fourier Transform X[k]?",
        "expected_ids": ["DSP_ML_Lecture04_p1", "scipy_mne_reference_spec_sec2"],
    },
    {
        "question": "What are the exact frequency bounds in Hz for the EEG Beta band?",
        "expected_ids": ["NPTEL_Biomedical_DSP_L04_seg1", "scipy_mne_reference_spec_sec4"],
    },
    {
        "question": "How does Ridge regression scale the L2 regularization penalty term?",
        "expected_ids": ["DSP_ML_Lecture04_p3", "scipy_mne_reference_spec_sec5"],
    },
    {
        "question": "Why does Welch's method reduce variance compared to a single FFT periodogram?",
        "expected_ids": ["NPTEL_Biomedical_DSP_L04_seg2", "DSP_ML_Lecture04_p2"],
    },
    {
        "question": "What prerequisites are needed before computing Welch PSD on EEG with 50 Hz mains noise?",
        "expected_ids": ["NPTEL_Biomedical_DSP_L04_seg3", "DSP_ML_Lecture04_p2"],
    },
]


def evaluate_mode(retriever: HybridRetriever, mode: str) -> Dict[str, float]:
    recall_at_3 = []
    recall_at_5 = []
    reciprocal_ranks = []
    latencies = []

    for item in BENCHMARK_QUERIES:
        t0 = time.perf_counter()
        hits = retriever.retrieve(item["question"], top_k=5, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000)

        retrieved_ids = [h["chunk_id"] for h in hits]
        expected = set(item["expected_ids"])

        hits_3 = len(expected.intersection(retrieved_ids[:3])) / len(expected)
        hits_5 = len(expected.intersection(retrieved_ids[:5])) / len(expected)
        recall_at_3.append(hits_3)
        recall_at_5.append(hits_5)

        rr = 0.0
        for rank, cid in enumerate(retrieved_ids, start=1):
            if cid in expected:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    n = len(BENCHMARK_QUERIES)
    return {
        "Recall@3": round(sum(recall_at_3) / n, 4),
        "Recall@5": round(sum(recall_at_5) / n, 4),
        "MRR": round(sum(reciprocal_ranks) / n, 4),
        "Avg_Latency_ms": round(sum(latencies) / n, 2),
    }


if __name__ == "__main__":
    retriever = HybridRetriever()
    print("Mode                | Recall@3 | Recall@5 | MRR    | Avg Latency (ms)")
    print("-" * 73)
    for mode in ["dense_only", "hybrid_only", "hybrid_rerank"]:
        metrics = evaluate_mode(retriever, mode)
        print(
            f"{mode:<19} | {metrics['Recall@3']:<8.4f} | {metrics['Recall@5']:<8.4f} "
            f"| {metrics['MRR']:<6.4f} | {metrics['Avg_Latency_ms']:.2f}"
        )