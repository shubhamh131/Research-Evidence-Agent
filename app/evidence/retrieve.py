import heapq
from pathlib import Path

import numpy as np
from app.models import Chunk
from app.evidence.chunk import iter_chunks
from app.screening.prefilter import embed_text


def retrieve(queries: list[str], chunks: list[Chunk], keep: int = 20) -> list[Chunk]:
    chunk_vecs = embed_text(([c.text for c in chunks]))
    query_vecs = embed_text((queries))

    scores = chunk_vecs @ query_vecs.T
    best = scores.max(axis=1)

    order = np.argsort(best)[::-1][:keep]
    return [chunks[i] for i in order]


def retrieve_top_k_for_paper(
    arxiv_id: str,
    txt_path: Path,
    query_vecs: np.ndarray,
    k: int = 8,
    batch_size: int = 32,
) -> list[Chunk]:
    """Embed chunks in bounded batches and retain only the best k for one paper."""
    if k <= 0 or batch_size <= 0:
        return []

    query_vecs = np.asarray(query_vecs, dtype=np.float32)
    if query_vecs.ndim == 1:
        query_vecs = query_vecs.reshape(1, -1)
    if query_vecs.size == 0:
        return []

    # embed_text returns unit-normalized vectors, so this is cosine similarity.
    query_norms = np.linalg.norm(query_vecs, axis=1, keepdims=True)
    query_vecs = query_vecs / np.maximum(query_norms, 1e-12)

    top_heap: list[tuple[float, int, Chunk]] = []
    batch: list[Chunk] = []
    counter = 0

    def score_batch() -> None:
        nonlocal counter
        if not batch:
            return

        embeddings = np.asarray(
            embed_text([chunk.text for chunk in batch]), dtype=np.float32
        )
        if embeddings.ndim != 2 or embeddings.shape[0] != len(batch):
            raise ValueError("Embedding API returned an unexpected number of vectors")

        # One chunk can match any of the original question's subquestions.
        scores = (embeddings @ query_vecs.T).max(axis=1)
        for offset, (score, chunk) in enumerate(zip(scores, batch)):
            entry = (float(score), counter + offset, chunk)
            if len(top_heap) < k:
                heapq.heappush(top_heap, entry)
            elif entry[0] > top_heap[0][0]:
                heapq.heapreplace(top_heap, entry)

        counter += len(batch)
        batch.clear()

    for chunk in iter_chunks(arxiv_id, txt_path):
        batch.append(chunk)
        if len(batch) >= batch_size:
            score_batch()
    score_batch()

    top_heap.sort(key=lambda item: item[0], reverse=True)
    return [item[2] for item in top_heap]
