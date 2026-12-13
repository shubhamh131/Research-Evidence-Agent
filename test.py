"""Compare Groq and NVIDIA on the same frozen paper shortlist.

Run `python test.py --prepare` once to collect and freeze a benchmark case.
Then run `python test.py` to compare both screeners on those exact papers.
"""

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from app.collection.collect import collect_papers
from app.models import BatchScores, Paper, PaperScore, ResearchPlan
from app.planner import make_plan
from app.screening.prefilter import embed_filter
from app.screening.score import (
    SYSTEM_TEXT,
    make_paper_ids,
    make_screening_input,
    score_batch_by_id,
)

load_dotenv()

ROOT = Path(__file__).resolve().parent
BENCHMARK_PATH = ROOT / "cache" / "screening_benchmark.json"
RESULTS_PATH = ROOT / "cache" / "screening_comparison.json"
QUESTION = "Are RNNs replaced by transformers?"
BATCH_SIZE = 10
REPEATS = 3
TOP_K = 5

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_TEXT),
        ("human", "Question: {question}\n\nPapers:\n{papers}"),
    ]
)


def prepare_benchmark() -> None:
    """Collect and save one shortlist so both models see identical papers."""
    plan: ResearchPlan = make_plan(QUESTION)
    papers = collect_papers(plan)
    shortlist = embed_filter(plan, papers, keep=30)
    if not shortlist:
        raise RuntimeError("No papers were collected for the benchmark.")

    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_PATH.write_text(
        json.dumps(
            {
                "question": QUESTION,
                "papers": [paper.model_dump(mode="json") for paper in shortlist],
                # Fill these labels by hand before evaluating quality.
                "labels": {
                    paper.arxiv_id or paper.title: {
                        "relevance": None,
                        "direction": None,
                    }
                    for paper in shortlist
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {len(shortlist)} papers to {BENCHMARK_PATH}")


def load_benchmark() -> tuple[str, list[Paper], dict]:
    if not BENCHMARK_PATH.exists():
        raise SystemExit("Run `python test.py --prepare` first to freeze the paper list.")

    data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    return (
        data["question"],
        [Paper(**paper) for paper in data["papers"]],
        data.get("labels", {}),
    )


def build_screeners():
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("Set GROQ_API_KEY in .env to run the Groq comparison.")
    if not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY in .env to run the NVIDIA comparison.")

    groq_model = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_retries=2,
        max_tokens=4096,
        reasoning_effort="low",
    )
    nvidia_model = ChatOpenAI(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        temperature=0,
        max_retries=2,
        max_tokens=4096,
        extra_body={"reasoning": {"effort": "low"}},
    )
    return {
        "groq": prompt | groq_model.with_structured_output(BatchScores),
        "nvidia": prompt
        | nvidia_model.with_structured_output(
            BatchScores, method="function_calling"
        ),
    }


def score_with_model(chain, question: str, papers: list[Paper]) -> dict:
    paper_ids = make_paper_ids(papers)
    batches = [
        (papers[i : i + BATCH_SIZE], paper_ids[i : i + BATCH_SIZE])
        for i in range(0, len(papers), BATCH_SIZE)
    ]
    inputs = [make_screening_input(question, batch, ids) for batch, ids in batches]
    started = time.perf_counter()
    outputs = chain.batch(
        inputs,
        config={"max_concurrency": 4},
        return_exceptions=True,
    )
    elapsed = time.perf_counter() - started

    scores: dict[str, PaperScore] = {}
    batch_errors = []
    for batch_number, ((batch, ids), output) in enumerate(zip(batches, outputs), start=1):
        if isinstance(output, Exception):
            batch_errors.append(
                {
                    "batch": batch_number,
                    "error": f"{type(output).__name__}: {output}",
                }
            )
            continue
        try:
            scores.update(
                score_batch_by_id(
                    chain,
                    question,
                    batch,
                    ids,
                    initial_result=output,
                )
            )
        except Exception as exc:
            batch_errors.append(
                {
                    "batch": batch_number,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    ranked = sorted(
        [paper_id for paper_id in paper_ids if paper_id in scores],
        key=lambda paper_id: scores[paper_id].relevance,
        reverse=True,
    )
    qualified = [paper_id for paper_id in ranked if scores[paper_id].relevance >= 3]
    against = [
        paper_id
        for paper_id in qualified
        if scores[paper_id].direction in ("contradicts", "mixed")
    ][: max(1, TOP_K // 3)]
    against_ids = set(against)
    rest = [paper_id for paper_id in qualified if paper_id not in against_ids]
    top = sorted(
        against + rest[: TOP_K - len(against)],
        key=lambda paper_id: scores[paper_id].relevance,
        reverse=True,
    )

    missing_ids = [paper_id for paper_id in paper_ids if paper_id not in scores]
    return {
        "elapsed_seconds": round(elapsed, 2),
        "scores": {key: score.model_dump() for key, score in scores.items()},
        "top_papers": top,
        "score_count": len(scores),
        "expected_score_count": len(papers),
        "missing_ids": missing_ids,
        "batch_errors": batch_errors,
        "complete": len(scores) == len(papers) and not missing_ids and not batch_errors,
    }


def compare() -> None:
    question, papers, labels = load_benchmark()
    screeners = build_screeners()
    results = {}

    for name, chain in screeners.items():
        print(f"Scoring with {name} ({REPEATS} runs)...")
        runs = []
        for run_number in range(1, REPEATS + 1):
            try:
                run = score_with_model(chain, question, papers)
            except Exception as exc:
                run = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "scores": {},
                    "top_papers": [],
                    "score_count": 0,
                    "expected_score_count": len(papers),
                    "missing_ids": make_paper_ids(papers),
                    "batch_errors": [],
                    "complete": False,
                }
            run["run"] = run_number
            runs.append(run)
            results[name] = {"runs": runs}
            RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for run_number in range(REPEATS):
        groq_run = results["groq"]["runs"][run_number]
        nvidia_run = results["nvidia"]["runs"][run_number]
        complete = all(
            run.get("complete", False)
            for run in (groq_run, nvidia_run)
        )
        results.setdefault("top_five_overlap_by_run", []).append(
            len(set(groq_run["top_papers"]) & set(nvidia_run["top_papers"]))
            if complete
            else None
        )

    labeled = {
        paper.arxiv_id or paper.title: labels.get(paper.arxiv_id or paper.title, {})
        for paper in papers
    }
    labeled = {
        key: value
        for key, value in labeled.items()
        if value.get("relevance") in range(6)
        and value.get("direction") in {"supports", "contradicts", "mixed", "unclear"}
    }
    results["human_labeled_count"] = len(labeled)
    if labeled:
        for name in ("groq", "nvidia"):
            for run in results[name]["runs"]:
                model_scores = run["scores"]
                valid = [key for key in labeled if key in model_scores]
                if valid:
                    run["human_label_metrics"] = {
                        "relevance_mae": round(
                            sum(
                                abs(model_scores[key]["relevance"] - labeled[key]["relevance"])
                                for key in valid
                            )
                            / len(valid),
                            3,
                        ),
                        "direction_accuracy": round(
                            sum(
                                model_scores[key]["direction"] == labeled[key]["direction"]
                                for key in valid
                            )
                            / len(valid),
                            3,
                        ),
                        "labeled_papers_scored": len(valid),
                    }
    else:
        results["note"] = (
            "Top-five overlap measures agreement, not correctness. Fill the labels "
            "in screening_benchmark.json, then rerun to compare against human judgments."
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name in ("groq", "nvidia"):
        for run in results[name]["runs"]:
            print(
                f"{name} run {run['run']}: {run['score_count']}/"
                f"{run['expected_score_count']} scores, "
                f"{run.get('elapsed_seconds', 0)}s"
            )
            for error in run.get("batch_errors", []):
                print(f"  batch {error['batch']} failed: {error['error']}")
            if run.get("error"):
                print(f"  run failed: {run['error']}")
    print(f"Top-five overlap per run: {results['top_five_overlap_by_run']}")
    print(f"Full scores saved to {RESULTS_PATH}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        prepare_benchmark()
    else:
        compare()
