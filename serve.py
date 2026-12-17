import json
import os
from pathlib import Path
from dotenv import load_dotenv
import groq

load_dotenv()

from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent

app = Flask(__name__)


# Limit incoming request size
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
limiter = Limiter(get_remote_address, app=app, default_limits=[])


def clear_old_report():
    """Deletes any previous report file so the app starts fresh."""
    file_path = ROOT / "cache" / "card_eval_results.json"
    if os.path.exists(file_path):
        os.remove(file_path)


# Run during application startup, including when Gunicorn imports ``serve:app``.
clear_old_report()


@app.route("/", methods=["GET"])
def home():
    return send_from_directory(ROOT, "index.html")


@app.route("/api/research", methods=["POST"])
@limiter.limit("5 per minute")
def research():
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON request."}), 400

    question = str(payload.get("question", "")).strip()

    if not question:
        return jsonify({"error": "Enter a research question first."}), 400

    if len(question) > 1000:
        return jsonify({"error": "Questions must be 1,000 characters or fewer."}), 400

    try:
        from app.gatekeeper import check_query

        decision = check_query(question)
        if decision.intent != "research":
            return jsonify(
                {
                    "type": decision.intent,
                    "reply": decision.quick_reply,
                }
            ), 200

        from app.chain import run

        result, timings = run(question)

        cards_by_id = {card.arxiv_id: card for card in result["cards"]}

        evidence_by_id = {}

        for chunk in result["evidence"]:
            evidence_by_id.setdefault(chunk.arxiv_id, []).append(
                {
                    "section": chunk.section,
                    "text": chunk.text,
                }
            )

        papers = []

        for screened in result["top"]:
            paper = screened.paper
            paper_card = cards_by_id.get(paper.arxiv_id)

            if paper_card is None:
                continue

            papers.append(
                {
                    "arxiv_id": paper.arxiv_id,
                    "title": paper.title,
                    "url": str(paper.url),
                    "year": paper.year,
                    "authors": paper.authors,
                    "relevance": screened.relevance,
                    "screen_direction": screened.direction,
                    "screen_reason": screened.reason,
                    "quote_verified": paper_card.quote_verified,
                    "card": paper_card.card.model_dump(mode="json"),
                    "evidence": evidence_by_id.get(paper.arxiv_id, []),
                }
            )

        return jsonify(
            {
                "question": question,
                "plan": result["plan"].model_dump(mode="json"),
                "papers": papers,
                "conflict": result["conflict"].model_dump(mode="json"),
                "timings": timings,
                "total_seconds": sum(timings.values()),
            }
        )
    except groq.AuthenticationError:
        app.logger.exception("Groq authentication failed")
        return jsonify(
            {"error": "The AI service authentication failed. Please try again later."}
        ), 503

    except groq.RateLimitError:
        app.logger.exception("Groq rate limit exceeded")
        return jsonify(
            {
                "error": "The AI service is receiving too many requests. Please try again shortly."
            }
        ), 503

    except (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError):
        app.logger.exception("Groq service unavailable")
        return jsonify(
            {
                "error": "The AI service is temporarily unavailable. Please try again later."
            }
        ), 503

    except groq.APIStatusError:
        app.logger.exception("Groq API request failed")
        return jsonify(
            {
                "error": "The AI service could not process this request. Please try again."
            }
        ), 502

    except RuntimeError as exc:
        app.logger.exception("External research service failed")
        return jsonify({"error": str(exc)}), 503

    except Exception:
        app.logger.exception("Research run failed")
        return jsonify(
            {"error": "An unexpected error occurred during research. Please try again."}
        ), 500


@app.route("/api/evals/latest", methods=["GET"])
def evaluation():
    file_path = ROOT / "cache" / "card_eval_results.json"

    try:
        with file_path.open("r", encoding="utf-8") as f:
            file_data = json.load(f)
    except FileNotFoundError:
        return jsonify({"error": "No evaluation report found."}), 404
    except json.JSONDecodeError:
        return jsonify({"error": "card_eval_results.json contains invalid JSON"}), 500

    return jsonify(file_data), 200


if __name__ == "__main__":
    host = "0.0.0.0"
    port = int(os.environ.get("PORT", 8000))

    print(f"Research Evidence Agent running on {host}:{port}")

    app.run(host=host, port=port, debug=False)
