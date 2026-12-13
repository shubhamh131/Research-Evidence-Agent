import logging

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.models import BatchScores, Paper, ScreenedPaper

load_dotenv()
logger = logging.getLogger(__name__)

SYSTEM_TEXT = """
You are screening research papers for relevance to a question.
Score each paper from 0 to 5 using only its title and abstract:
- 5: the paper's own experiments directly compare both sides of the question (for example RNN vs transformer on the same task) and report results. Use 5 rarely.
- 3-4: related evidence, but indirect, partial or one-sided (for example a paper that uses a transformer without comparing it to an RNN).
- 1-2: same general topic, but no evidence for the claim.
- 0: unrelated.
Also set direction relative to the question's claim, based only on what the abstract reports.
Give exactly one score for every paper. Copy its paper_id exactly; never use its position
or another paper's ID. Be strict. Keep each reason under 12 words.
"""

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_retries=5,
    max_tokens=4096,
    reasoning_effort="low",
)
prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_TEXT), ("human", "Question: {question}\n\nPapers:\n{papers}")]
)
screener = (prompt | llm.with_structured_output(BatchScores)).with_retry(
    stop_after_attempt=3
)


def screen_papers(
    question: str, papers: list[Paper], top_k: int = 5, batch_size: int = 10
) -> list[ScreenedPaper]:
    if not papers or top_k <= 0:
        return []
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    paper_ids = make_paper_ids(papers)
    batches = [
        (papers[i : i + batch_size], paper_ids[i : i + batch_size])
        for i in range(0, len(papers), batch_size)
    ]

    inputs = [
        make_screening_input(question, batch, batch_ids)
        for batch, batch_ids in batches
    ]

    results = screener.batch(
        inputs,
        config={"max_concurrency": 4},
        return_exceptions=True,
    )
    if len(results) != len(batches):
        raise RuntimeError(
            "Screening provider returned an unexpected number of batch results."
        )

    scored = []
    paper_by_id = dict(zip(paper_ids, papers))
    for batch_number, ((batch, batch_ids), result) in enumerate(
        zip(batches, results), start=1
    ):
        if isinstance(result, Exception):
            raise RuntimeError(
                f"Paper screening failed for batch {batch_number}. Please retry."
            ) from result
        scores_by_id = score_batch_by_id(
            screener,
            question,
            batch,
            batch_ids,
            initial_result=result,
        )
        for paper_id, score in scores_by_id.items():
            scored.append(
                ScreenedPaper(
                    paper=paper_by_id[paper_id],
                    relevance=score.relevance,
                    direction=score.direction,
                    reason=score.reason,
                )
            )

    # 5. best first, but keep room for the opposing side
    scored.sort(key=lambda x: x.relevance, reverse=True)
    scored = [s for s in scored if s.relevance >= 3]
    n_against = max(1, top_k // 3)
    against = [s for s in scored if s.direction in ("contradicts", "mixed")][:n_against]
    against_ids = {id(s) for s in against}
    rest = [s for s in scored if id(s) not in against_ids]
    final = against + rest[: top_k - len(against)]
    final.sort(key=lambda x: x.relevance, reverse=True)
    return final


def make_paper_ids(papers: list[Paper]) -> list[str]:
    """Return unique IDs for matching model scores back to their papers."""
    counts: dict[str, int] = {}
    result = []
    for index, paper in enumerate(papers, start=1):
        base_id = (paper.arxiv_id or "").strip() or f"paper-{index}"
        counts[base_id] = counts.get(base_id, 0) + 1
        result.append(base_id if counts[base_id] == 1 else f"{base_id}#{counts[base_id]}")
    return result


def make_screening_input(
    question: str, papers: list[Paper], paper_ids: list[str]
) -> dict[str, str]:
    if len(papers) != len(paper_ids):
        raise ValueError("Each screening paper must have exactly one paper ID")
    formatted = "\n\n".join(
        f"[paper_id: {paper_id}]\nTitle: {paper.title}\nAbstract: {paper.abstract[:900]}"
        for paper_id, paper in zip(paper_ids, papers)
    )
    return {"question": question, "papers": formatted}


def score_batch_by_id(
    model_chain,
    question: str,
    papers: list[Paper],
    paper_ids: list[str],
    *,
    initial_result=None,
    max_attempts: int = 3,
):
    """Match scores by paper ID and retry only papers with missing/duplicate IDs."""
    if len(papers) != len(paper_ids):
        raise ValueError("Each screening paper must have exactly one paper ID")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be greater than zero")

    pending = dict(zip(paper_ids, papers))
    accepted = {}
    result = initial_result

    for attempt in range(max_attempts):
        if result is None:
            retry_ids = list(pending)
            retry_papers = [pending[paper_id] for paper_id in retry_ids]
            try:
                result = model_chain.invoke(
                    make_screening_input(question, retry_papers, retry_ids)
                )
            except Exception as exc:
                logger.exception("Screening retry %d failed", attempt + 1)
                raise RuntimeError(
                    f"Paper screening retry {attempt + 1} failed. Please retry."
                ) from exc

        if isinstance(result, Exception):
            raise RuntimeError("Paper screening model call failed. Please retry.") from result

        returned: dict[str, list] = {}
        for score in result.scores:
            paper_id = score.paper_id.strip()
            returned.setdefault(paper_id, []).append(score)

        for paper_id in list(pending):
            matches = returned.get(paper_id, [])
            if len(matches) == 1:
                accepted[paper_id] = matches[0]
                del pending[paper_id]

        unknown_ids = set(returned) - set(paper_ids)
        if unknown_ids:
            logger.warning("Screening model returned unknown paper IDs: %s", unknown_ids)

        if not pending:
            return accepted

        logger.warning(
            "Screening attempt %d returned missing or duplicate scores for %s paper(s); retrying only those papers",
            attempt + 1,
            len(pending),
        )
        result = None

    missing_ids = ", ".join(pending)
    raise RuntimeError(
        f"Screening model did not return exactly one score for paper IDs: {missing_ids}"
    )
