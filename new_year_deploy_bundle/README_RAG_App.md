# New Year of Hope + RAG Lab

The FastAPI app serves a React New Year celebration page at `/`, with a Jesus centered reflection, a live countdown, and a personal intention saved in the browser. The document RAG evaluation app remains available at `/rag`.

## App routes

- `/` serves the React New Year of Hope page with a Jesus centered scripture, live countdown, and a browser saved intention.
- `/rag` opens the existing document RAG and evaluation interface.
- `/api/new-year` supplies the New Year theme content from FastAPI.

## Run locally

From this folder, start the development server with the project helper:

```powershell
.\run.ps1
```

The helper uses the project virtual environment and does not depend on the `python` command being in PATH. To run the steps manually, use the installed interpreter at `%LOCALAPPDATA%\Programs\Python\Python312\python.exe`, create `.venv`, install `requirements.txt`, and then run `.venv\Scripts\python.exe -m uvicorn app:app --reload`.

Open `http://127.0.0.1:8000` for the New Year app, `/rag` for the RAG lab, and `/docs` for the FastAPI docs.

The New Year page uses React 18 from unpkg, so the browser needs internet access to load React. FastAPI serves the app shell and `/api/new-year` returns its scripture, reflection, and upcoming year.

For generated answers, install and run Ollama with `ollama pull llama3.2`; the app uses this local open-source model by default. Set `OLLAMA_MODEL` or `OLLAMA_BASE_URL` to change the model or endpoint. Without Ollama, the app still retrieves passages and returns cited excerpts.

## Add documents

Put `.md`, `.txt`, `.csv`, `.docx`, or `.pdf` files in `Documents/` and click **Re-index folder**, or upload one in the UI. CSV rows are converted into labeled text records. PDF support requires optional PyMuPDF (`pip install pymupdf`).

## LangGraph and local model

The question flow is a LangGraph `StateGraph`: retrieve relevant chunks, assemble cited context, then answer from that context. A `MemorySaver` checkpointer stores recent conversation turns by browser session thread ID (in process memory; restarting the server clears it). The answer node calls a local Ollama model, default `llama3.2`:

```powershell
ollama pull llama3.2
ollama serve
```

Set `OLLAMA_MODEL` and `OLLAMA_BASE_URL` to choose a different Ollama model or endpoint. Without Ollama, the graph returns an extractive answer with source citations. Install Python dependencies with `pip install -r requirements.txt`.

The evaluation labels are in `Documents/evaluation_dataset.json`. Each example needs a `query` plus either `relevant_chunk_ids` or `relevant_phrases`. Phrase labels automatically mark chunks containing those phrases as relevant. Prefer explicit chunk IDs for a carefully curated benchmark; IDs change when chunking changes. You may also provide `reference_answer` and `predicted_answer` fields to calculate answer text metrics during evaluation.

## Scores in the app

Retrieval metrics:

- Precision@k, Recall@k, F1@k, Context Precision, and Context Recall
- Hit Rate, Mean Reciprocal Rank (MRR), Mean Average Precision (MAP), and nDCG

Reference answer metrics, when both prediction and reference are supplied:

- Exact Match, token Precision / Recall / F1, ROUGE-L, and BLEU-1

Text overlap scores do not establish factual correctness. Review answers and citations for groundedness, completeness, and relevance. For high-impact applications, add human review or a calibrated LLM judge for faithfulness and answer relevance.

Context Precision is rank-aware: it averages precision at each retrieved relevant passage, so relevant passages near the top improve the score. Context Recall is the share of all labeled relevant passages found in the retrieved context. Labels come from `relevant_chunk_ids` or `relevant_phrases`; without suitable labels, these scores are not meaningful.

## Retrieval tuning

**Run tuning grid** searches top-k, BM25 `k1`, and BM25 `b` on the evaluation set; it activates the combination with the best macro F1, using nDCG as a tie-breaker. Chunk size and overlap can be changed separately and reindex the corpus.

This is retrieval-parameter tuning (sometimes casually called retrieval fine-tuning). It does not fine-tune neural model weights. Training or fine-tuning an embedding/generative model needs a prepared training set, a selected model, and a separate training workflow.

The **Download fine-tuning JSONL** action prepares supervised examples from evaluation entries that contain `reference_answer`. Each example includes the question, currently retrieved evidence, and expected answer. It only downloads the dataset; it does not submit a training job or incur model-training charges.

## Main files

- `app.py` — API routes, upload, optional generation, and grid search
- `rag_engine.py` — document loading, chunking, BM25 retrieval, and metrics
- `static/index.html` — browser UI
- `Documents/` — starter knowledge corpus and evaluation examples

This starter app has no authentication or multi-user permission layer. Add those controls before exposing it to users or indexing restricted documents.
