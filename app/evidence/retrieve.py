import numpy as np
import httpx
from app.models import Chunk
from app.screening.prefilter import embed_text


def retrieve(queries: list[str], chunks: list[Chunk], keep: int = 20) -> list[Chunk]:
    chunk_vecs = embed_text(([c.text for c in chunks]))
    query_vecs = embed_text((queries))

    scores = chunk_vecs @ query_vecs.T
    best = scores.max(axis=1)

    order = np.argsort(best)[::-1][:keep]
    return [chunks[i] for i in order]
