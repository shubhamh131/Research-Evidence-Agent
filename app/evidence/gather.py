import logging
import time

from app.models import Chunk, Paper, ResearchPlan
from app.evidence.pdf import fetch_paper_text
from app.evidence.rerank import rerank
from app.evidence.retrieve import retrieve_top_k_for_paper
from app.screening.prefilter import embed_text

logger = logging.getLogger(__name__)


def gather_evidence(
    plan: ResearchPlan, papers: list[Paper], per_paper: int = 3
) -> list[Chunk]:
    queries = [plan.original_question] + [sq.question for sq in plan.sub_questions]
    if not papers:
        return []

    # Encode the research questions once; reuse them for every paper.
    query_vecs = embed_text(queries)

    candidates = []
    for p in papers:
        if not p.arxiv_id:
            logger.warning("Skipping paper without an arXiv ID: %s", p.title)
            continue
        start = time.perf_counter()
        text_path = fetch_paper_text(p.arxiv_id)
        candidates.extend(
            retrieve_top_k_for_paper(
                p.arxiv_id,
                text_path,
                query_vecs,
                k=8,
                batch_size=32,
            )
        )
        if time.perf_counter() - start > 1:
            time.sleep(3)

    return rerank(queries, candidates, per_paper)
