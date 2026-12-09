import os
import httpx
from dotenv import load_dotenv
from app.models import Chunk

load_dotenv()
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"


def rerank(queries: list[str], chunks: list[Chunk], per_paper: int = 3) -> list[Chunk]:
    if not chunks or not queries:
        return []

    headers = {
        "Authorization": f"Bearer {os.getenv('JINA_API_KEY')}",
        "Content-Type": "application/json",
    }
    doc_texts = [c.text for c in chunks]

    # Track the highest score across all queries for each chunk (same as your max() logic)
    best = [float("-inf")] * len(chunks)

    for q in queries:
        response = httpx.post(
            JINA_RERANK_URL,
            headers=headers,
            json={
                "model": "jina-reranker-v2-base-multilingual",
                "query": q,
                "documents": doc_texts,
                "top_n": len(
                    doc_texts
                ),  # Score every chunk so we can take the max across queries
                "return_documents": False,  # Saves bandwidth & tokens
            },
            timeout=30.0,
        )
        response.raise_for_status()

        for item in response.json()["results"]:
            idx = item["index"]
            score = item["relevance_score"]
            if score > best[idx]:
                best[idx] = score

    # Your exact sorting and per_paper filtering logic (untouched)
    ranked = sorted(zip(best, chunks), key=lambda x: x[0], reverse=True)

    count = {}
    result = []
    for score, c in ranked:
        if count.get(c.arxiv_id, 0) < per_paper:
            result.append(c)
            count[c.arxiv_id] = count.get(c.arxiv_id, 0) + 1

    return result
