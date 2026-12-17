# Research Evidence Agent

A Flask application that searches arXiv for machine-learning and AI papers, screens papers for relevance, retrieves evidence passages, and creates study cards and a conflict summary.

## Requirements

- Python 3.11 or newer
- API keys for Groq, Jina AI, and OpenRouter

## Install

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For running the available pytest suite, install the development requirements:

```bash
pip install -r requirements-dev.txt
```

## Configure API keys

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
```

The app uses Groq for query routing, research planning, screening, and study cards; Jina for embeddings and passage reranking; and OpenRouter for conflict explanations. Keep `.env` private and configure the same variables in your deployment environment.

## Run locally

The Flask server serves both the frontend and API, so start one process from the project root:

```bash
source .venv/bin/activate
python serve.py
```

Open <http://localhost:8000>. The server binds to `0.0.0.0` and uses the `PORT` environment variable when set (Render sets it automatically).

For a production WSGI server:

```bash
gunicorn serve:app
```

## API

### `POST /api/research`

Request JSON:

```json
{"question": "Does LoRA match full fine-tuning quality?"}
```

Questions must be 1,000 characters or fewer. The endpoint allows five requests per minute per client IP. Chitchat and out-of-scope requests receive a quick JSON reply; research questions run the paper-research pipeline.

### `GET /api/evals/latest`

Returns the saved card evaluation report from `cache/card_eval_results.json`. It returns JSON `404` if the report file is missing and JSON `500` if it contains invalid JSON.

## Evaluation status

The project currently contains a saved evaluation report in `cache/card_eval_results.json` and frontend code to display it. The evaluation runner and benchmark source data are not included, so the report cannot currently be regenerated from this repository. The Evaluations navigation button is also commented out in `index.html`.

## Tests

Run the current tests with:

```bash
python -m pytest
```

## Deployment

Deploy as a Python web service with:

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn serve:app`
- Environment variables: `GROQ_API_KEY`, `JINA_API_KEY`, and `OPENROUTER_API_KEY`

The app creates cache directories as needed. Local cache contents are not a durable deployment store; generated reports and caches may disappear when the service restarts or redeploys unless persistent storage is configured.
