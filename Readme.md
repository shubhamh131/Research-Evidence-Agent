# Research Evidence Agent

## Run the frontend and backend

The Flask backend also serves the frontend, so start one server and open the app in your browser.

```bash
# Terminal 1: start the backend (which serves the frontend too)
python serve.py
```

Open [http://localhost:8000](http://localhost:8000). To run on a different port:

```bash
PORT=8001 python serve.py
```

## Required setup

### 1. Python environment and packages

Use Python 3.10 or newer. From the project root, create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate       # Windows PowerShell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file contains the app's direct dependencies. Embedding and reranking use Jina AI's hosted API; FastEmbed and Sentence Transformers are not needed by the current code.

### 2. API keys

The planner, paper screening, and conflict analysis call Groq. Embedding and reranking call Jina AI. Create a `.env` file in the project root and add both keys:

```dotenv
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
```

Keep `.env` private; do not commit it or share its contents. The app loads this file at startup.

### 3. Model downloads

Embedding and reranking use Jina AI's hosted API, so the deployment needs internet access and a valid `JINA_API_KEY`. FastEmbed is not used for these steps in the current implementation.

### 4. Start the app

```bash
python serve.py
```

The frontend is `index.html`, served by Flask. The browser sends research requests to the Flask API at `/api/research`; no separate frontend server is needed.

For a production server, run the Flask app through Gunicorn:

```bash
gunicorn --workers 1 --bind 0.0.0.0:${PORT:-8000} serve:app
```

Start with one worker because each worker may load its own copy of the embedding and reranking models.

## Research pipeline

The app plans a question with Groq, searches arXiv and Semantic Scholar, ranks papers with Jina embeddings, screens papers with Groq, retrieves evidence from paper PDFs, reranks passages with Jina, and returns paper cards with supporting quotes.

The API accepts a JSON request at `POST /api/research`:

```json
{"question": "Are recurrent neural networks replaced by transformers?"}
```

The frontend uses this endpoint. `GET /api/evals/latest` serves the latest card evaluation report when `cache/card_eval_results.json` exists.

## Memory guidance

For a small deployment, start with 2 GB RAM and one worker. Use 4 GB if you expect larger paper batches or substantial PDF processing. Measure peak memory with representative requests before choosing a final instance size; actual use depends on concurrency and document sizes.

## Command-line runner

The standalone `run.py` script runs the example research question by default:

```bash
python run.py
```

It also supports `ids`, `evidence`, and `cards` modes for a previously saved run.
