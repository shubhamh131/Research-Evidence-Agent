import numpy as np
import httpx
import logging
from app.models import Paper, ResearchPlan
import os
from dotenv import load_dotenv

load_dotenv()
JINA_API_KEY = os.getenv("JINA_API_KEY")
JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
logger = logging.getLogger(__name__)


def embed_text(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 256), dtype=np.float32)
    if not JINA_API_KEY:
        raise RuntimeError("JINA_API_KEY is missing from the environment.")

    try:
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
        data = response.json()["data"]
        vecs = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape != (len(texts), 256):
            raise ValueError("Embedding API returned an unexpected vector shape")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        logger.exception("Jina embedding request failed")
        raise RuntimeError("The embedding service failed. Please try again.") from exc


def embed_filter(
    plan: ResearchPlan, papers: list[Paper], keep: int = 30
) -> list[Paper]:
    if not papers:
        return []

    query_text = [plan.original_question] + [sq.question for sq in plan.sub_questions]
    papers_texts = [f"{p.title}. {p.abstract}" for p in papers]

    # Combine queries + papers ino 1 API call instead of 2 (cuts latency & RPM in half)
    all_vecs = embed_text(query_text + papers_texts)

    num_queries = len(query_text)
    query_vecs = all_vecs[:num_queries]
    doc_vecs = all_vecs[num_queries:]

    scores = doc_vecs @ query_vecs.T
    best = scores.max(axis=1)

    order = np.argsort(best)[::-1][:keep]
    return [papers[i] for i in order]
