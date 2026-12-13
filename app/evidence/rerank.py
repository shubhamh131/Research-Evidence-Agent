import os
import logging
import httpx
from dotenv import load_dotenv
from app.models import Chunk

load_dotenv()
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
logger = logging.getLogger(__name__)


def rerank(queries: list[str], chunks: list[Chunk], per_paper: int = 3) -> list[Chunk]:
    if not chunks or not queries:
        return []

    api_key = os.getenv("JINA_API_KEY")
    if not api_key:
        raise RuntimeError("JINA_API_KEY is missing from the environment.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    doc_texts = [c.text for c in chunks]

    # Track the highest score across all queries for each chunk (same as your max() logic)
    best = [float("-inf")] * len(chunks)

    for q in queries:
        try:
            response = httpx.post(
                JINA_RERANK_URL,
                headers=headers,
                json={
                    "model": "jina-reranker-v2-base-multilingual",
                    "query": q,
                    "documents": doc_texts,
                    "top_n": len(doc_texts),
                    "return_documents": False,
                },
                timeout=30.0,
            )
            response.raise_for_status()
            items = response.json()["results"]
            for item in items:
                idx = int(item["index"])
                score = float(item["relevance_score"])
                if not 0 <= idx < len(best):
                    raise ValueError("Reranker returned an invalid chunk index")
                if score > best[idx]:
                    best[idx] = score
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.exception("Jina reranking request failed")
            raise RuntimeError("The passage reranking service failed. Please retry.") from exc

    # Your exact sorting and per_paper filtering logic (untouched)
    ranked = sorted(zip(best, chunks), key=lambda x: x[0], reverse=True)

    count = {}
    result = []
    for score, c in ranked:
        if count.get(c.arxiv_id, 0) < per_paper:
            result.append(c)
            count[c.arxiv_id] = count.get(c.arxiv_id, 0) + 1

    return result
