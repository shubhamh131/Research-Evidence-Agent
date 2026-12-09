import numpy as np
import httpx
from app.models import Paper, ResearchPlan
import os
from dotenv import load_dotenv

load_dotenv()
JINA_API_KEY = os.getenv("JINA_API_KEY")
JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"


def embed_text(texts: list[str]) -> np.ndarray:
    response = httpx.post(
        JINA_EMBED_URL,
        headers={
            "Authorization": f"Bearer {JINA_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "jina-embeddings-v3",
            "task": "retrieval.passage",
            "dimensions": 256,
            "input": texts,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    vecs = np.array(
        [item["embedding"] for item in response.json()["data"]],
        dtype=np.float32,
    )
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def embed_filter(
    plan: ResearchPlan, papers: list[Paper], keep: int = 30
) -> list[Paper]:
    if not papers:
        return []

    query_text = [plan.original_question] + [sq.question for sq in plan.sub_questions]
    papers_texts = [f"{p.title}. {p.abstract}" for p in papers]

    # Combine queries + papers into 1 API call instead of 2 (cuts latency & RPM in half)
    all_vecs = embed_text(query_text + papers_texts)

    num_queries = len(query_text)
    query_vecs = all_vecs[:num_queries]
    doc_vecs = all_vecs[num_queries:]

    scores = doc_vecs @ query_vecs.T
    best = scores.max(axis=1)

    order = np.argsort(best)[::-1][:keep]
    return [papers[i] for i in order]
