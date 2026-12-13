import unittest
from unittest.mock import patch

from app.models import BatchScores, Paper, PaperScore
from app.screening.score import make_paper_ids, score_batch_by_id, screen_papers


def make_paper(arxiv_id: str, title: str) -> Paper:
    return Paper(
        title=title,
        abstract=f"Abstract for {title}",
        authors=["Test Author"],
        year=2025,
        url=f"https://arxiv.org/abs/{arxiv_id}",
        source="arxiv",
        arxiv_id=arxiv_id,
    )


def make_score(paper_id: str, relevance: int, direction: str, reason: str) -> PaperScore:
    return PaperScore(
        paper_id=paper_id,
        relevance=relevance,
        direction=direction,
        reason=reason,
    )


class ScreeningIdTests(unittest.TestCase):
    def setUp(self):
        self.papers = [
            make_paper("2301.00001", "Paper A"),
            make_paper("2301.00002", "Paper B"),
            make_paper("2301.00003", "Paper C"),
        ]
        self.paper_ids = make_paper_ids(self.papers)

    def test_scores_match_ids_even_when_returned_in_reverse_order(self):
        result = BatchScores(
            scores=[
                make_score(self.paper_ids[2], 4, "supports", "C score"),
                make_score(self.paper_ids[1], 3, "mixed", "B score"),
                make_score(self.paper_ids[0], 5, "contradicts", "A score"),
            ]
        )

        scores = score_batch_by_id(
            model_chain=None,
            question="Q?",
            papers=self.papers,
            paper_ids=self.paper_ids,
            initial_result=result,
        )

        self.assertEqual(scores[self.paper_ids[0]].reason, "A score")
        self.assertEqual(scores[self.paper_ids[1]].reason, "B score")
        self.assertEqual(scores[self.paper_ids[2]].reason, "C score")

    def test_retries_only_the_missing_paper(self):
        initial = BatchScores(
            scores=[make_score(self.paper_ids[1], 3, "mixed", "B score")]
        )
        paper_ids = self.paper_ids

        class RetryChain:
            def __init__(self):
                self.inputs = []

            def invoke(self, value):
                self.inputs.append(value)
                return BatchScores(
                    scores=[make_score(paper_ids[0], 5, "supports", "A score")]
                )

        chain = RetryChain()
        scores = score_batch_by_id(
            chain,
            "Q?",
            self.papers[:2],
            self.paper_ids[:2],
            initial_result=initial,
        )

        self.assertEqual(set(scores), set(self.paper_ids[:2]))
        self.assertEqual(len(chain.inputs), 1)
        self.assertIn(self.paper_ids[0], chain.inputs[0]["papers"])
        self.assertNotIn(self.paper_ids[1], chain.inputs[0]["papers"])

    def test_duplicate_score_id_is_retried(self):
        initial = BatchScores(
            scores=[
                make_score(self.paper_ids[0], 4, "supports", "first A score"),
                make_score(self.paper_ids[0], 5, "supports", "duplicate A score"),
                make_score(self.paper_ids[1], 3, "mixed", "B score"),
            ]
        )
        paper_ids = self.paper_ids

        class RetryChain:
            def __init__(self):
                self.inputs = []

            def invoke(self, value):
                self.inputs.append(value)
                return BatchScores(
                    scores=[make_score(paper_ids[0], 4, "supports", "retry A score")]
                )

        chain = RetryChain()
        scores = score_batch_by_id(
            chain,
            "Q?",
            self.papers[:2],
            self.paper_ids[:2],
            initial_result=initial,
        )

        self.assertEqual(scores[self.paper_ids[0]].reason, "retry A score")
        self.assertEqual(scores[self.paper_ids[1]].reason, "B score")
        self.assertEqual(len(chain.inputs), 1)
        self.assertIn(self.paper_ids[0], chain.inputs[0]["papers"])
        self.assertNotIn(self.paper_ids[1], chain.inputs[0]["papers"])

    def test_unresolved_missing_id_raises_instead_of_silently_dropping(self):
        initial = BatchScores(
            scores=[make_score(self.paper_ids[1], 3, "mixed", "B score")]
        )

        class EmptyRetryChain:
            def invoke(self, _value):
                return BatchScores(scores=[])

        with self.assertRaisesRegex(RuntimeError, self.paper_ids[0]):
            score_batch_by_id(
                EmptyRetryChain(),
                "Q?",
                self.papers[:2],
                self.paper_ids[:2],
                initial_result=initial,
                max_attempts=2,
            )

    @patch("app.screening.score.screener")
    def test_screen_papers_returns_the_paper_named_by_each_score_id(self, mock_screener):
        mock_screener.batch.return_value = [
            BatchScores(
                scores=[
                    make_score(self.paper_ids[1], 5, "supports", "B is strongest"),
                    make_score(self.paper_ids[2], 4, "mixed", "C is mixed"),
                    make_score(self.paper_ids[0], 3, "contradicts", "A opposes"),
                ]
            )
        ]

        screened = screen_papers("Q?", self.papers, top_k=3, batch_size=10)

        by_id = {item.paper.arxiv_id: item for item in screened}
        self.assertEqual(by_id["2301.00001"].reason, "A opposes")
        self.assertEqual(by_id["2301.00002"].reason, "B is strongest")
        self.assertEqual(by_id["2301.00003"].reason, "C is mixed")


if __name__ == "__main__":
    unittest.main()
