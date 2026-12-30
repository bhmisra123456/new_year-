from __future__ import annotations
import json
import os
import re
from datetime import date


from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_engine import RagEngine, Settings, load_eval_dataset, score_answer
from advanced_rag import compare_strategies
from rag_graph import create_rag_graph


ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIR = Path(os.getenv("RAG_DOCUMENTS_DIR", ROOT / "Documents"))
EVAL_PATH = DOCUMENTS_DIR / "evaluation_dataset.json"
engine = RagEngine(DOCUMENTS_DIR)
rag_graph = create_rag_graph(engine)

app = FastAPI(title="A New Year of Hope", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=30)
    thread_id: str = Field(default="default", min_length=1, max_length=100)


class CompareRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


class SettingsRequest(BaseModel):
    chunk_size: int | None = Field(default=None, ge=40, le=2000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1999)
    top_k: int | None = Field(default=None, ge=1, le=30)
    bm25_k1: float | None = Field(default=None, ge=0.2, le=3.0)
    bm25_b: float | None = Field(default=None, ge=0.0, le=1.0)
    min_score: float | None = Field(default=None, ge=0.0)


class EvaluateRequest(BaseModel):
    dataset: list[dict[str, Any]] | None = None
    top_k: int | None = Field(default=None, ge=1, le=30)


class TuneRequest(BaseModel):
    dataset: list[dict[str, Any]] | None = None
    top_k_values: list[int] = Field(default=[2, 3, 5, 8], min_length=1, max_length=10)
    k1_values: list[float] = Field(default=[0.8, 1.2, 1.5, 2.0], min_length=1, max_length=10)
    b_values: list[float] = Field(default=[0.25, 0.5, 0.75], min_length=1, max_length=10)


class AnswerScoreRequest(BaseModel):
    prediction: str = Field(min_length=1, max_length=20000)
    reference: str = Field(min_length=1, max_length=20000)


def get_dataset(override: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    dataset = override if override is not None else load_eval_dataset(EVAL_PATH)
    if not dataset:
        raise HTTPException(status_code=400, detail="No evaluation examples found. Add examples in Documents/evaluation_dataset.json.")
    return dataset


def public_settings() -> dict[str, Any]:
    return engine.settings.__dict__.copy()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "document_count": len(engine.documents), "chunk_count": len(engine.chunks)}


@app.get("/api/new-year")
def new_year_content() -> dict[str, Any]:
    return {
        "year": date.today().year + 1,
        "theme": "A New Year of Hope",
        "scripture": "Behold, I will do a new thing; now it shall spring forth.",
        "reference": "Isaiah 43:19 (KJV)",
        "reflection": "Step into the year with faith. Let the past teach you, let grace meet you here, and let hope lead you forward with Jesus.",
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    return {"documents": engine.documents, "chunks": len(engine.chunks), "settings": public_settings()}


@app.post("/api/ingest")
def ingest_documents() -> dict[str, Any]:
    return engine.reload()


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    name = Path(file.filename or "").name
    suffix = Path(name).suffix.lower()
    if not name or suffix not in engine.SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported extensions: {', '.join(sorted(engine.SUPPORTED))}")
    data = await file.read(25 * 1024 * 1024 + 1)
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds the 25 MB limit.")
    destination = DOCUMENTS_DIR / name
    if destination.exists():
        raise HTTPException(status_code=409, detail="A document with this name already exists.")
    destination.write_bytes(data)
    result = engine.reload()
    return {"uploaded": name, **result}


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return public_settings()


@app.put("/api/settings")
def update_settings(request: SettingsRequest) -> dict[str, Any]:
    changes = request.model_dump(exclude_none=True)
    try:
        settings = engine.update_settings(changes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"settings": settings.__dict__, "chunk_count": len(engine.chunks)}


@app.get("/api/evaluation-dataset")
def read_evaluation_dataset() -> dict[str, Any]:
    return {"dataset": load_eval_dataset(EVAL_PATH)}


@app.put("/api/evaluation-dataset")
def save_evaluation_dataset(request: EvaluateRequest) -> dict[str, Any]:
    if request.dataset is None:
        raise HTTPException(status_code=400, detail="Provide a dataset array.")
    for index, row in enumerate(request.dataset):
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise HTTPException(status_code=422, detail=f"Example {index + 1} needs a non-empty query.")
        if not row.get("relevant_chunk_ids") and not row.get("relevant_phrases"):
            raise HTTPException(status_code=422, detail=f"Example {index + 1} needs relevant_chunk_ids or relevant_phrases.")
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text(json.dumps(request.dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"saved": len(request.dataset), "path": str(EVAL_PATH)}


@app.post("/api/evaluate")
def evaluate(request: EvaluateRequest) -> dict[str, Any]:
    return engine.evaluate(get_dataset(request.dataset), request.top_k)


@app.post("/api/score-answer")
def score_generated_answer(request: AnswerScoreRequest) -> dict[str, Any]:
    return {"metrics": score_answer(request.prediction, request.reference)}


@app.post("/api/fine-tuning/export")
def export_fine_tuning_data() -> Response:
    """Export labeled examples as JSONL; this prepares data but does not start paid training."""
    dataset = load_eval_dataset(EVAL_PATH)
    rows = []
    for example in dataset:
        reference = str(example.get("reference_answer", "")).strip()
        question = str(example.get("query", "")).strip()
        if not question or not reference:
            continue
        evidence = engine.search(question, top_k=engine.settings.top_k)
        evidence_text = "\n\n".join(f"[{item['id']}] {item['text']}" for item in evidence)
        user_content = f"Question: {question}\n\nRetrieved evidence:\n{evidence_text}"
        rows.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "Answer from the retrieved evidence, cite chunk IDs, and abstain if the evidence is insufficient."},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": reference},
                    ]
                },
                ensure_ascii=False,
            )
        )
    if not rows:
        raise HTTPException(status_code=400, detail="No reference_answer entries found in the evaluation dataset.")
    return Response(
        content="\n".join(rows) + "\n",
        media_type="application/jsonl",
        headers={"Content-Disposition": "attachment; filename=rag_fine_tuning.jsonl"},
    )


@app.post("/api/tune")
def tune_retrieval(request: TuneRequest) -> dict[str, Any]:
    dataset = get_dataset(request.dataset)
    original = engine.settings.__dict__.copy()
    trials = []
    try:
        for top_k in sorted(set(request.top_k_values)):
            for k1 in sorted(set(request.k1_values)):
                for b in sorted(set(request.b_values)):
                    if not 1 <= top_k <= 30 or not 0.2 <= k1 <= 3.0 or not 0 <= b <= 1:
                        raise HTTPException(status_code=422, detail="Tuning values are outside supported ranges.")
                    engine.update_settings({"top_k": top_k, "bm25_k1": k1, "bm25_b": b})
                    result = engine.evaluate(dataset, top_k)
                    trials.append({"settings": public_settings(), "metrics": result["metrics"], "evaluated_queries": result["count"]})
    finally:
        engine.update_settings(original)
    trials.sort(key=lambda trial: (trial["metrics"].get("f1", 0), trial["metrics"].get("ndcg", 0)), reverse=True)
    best = trials[0] if trials else None
    if best:
        engine.update_settings({key: best["settings"][key] for key in ("top_k", "bm25_k1", "bm25_b")})
    return {
        "method": "grid search over retrieval parameters; this does not fine-tune model weights",
        "objective": "macro F1@k, tie-broken by nDCG@k",
        "best": best,
        "trials": trials,
        "active_settings": public_settings(),
    }


@app.post("/api/ask")
async def ask(request: AskRequest) -> dict[str, Any]:
    result = rag_graph.invoke(
        {"messages": [{"role": "user", "content": request.question}], "top_k": request.top_k or engine.settings.top_k},
        config={"configurable": {"thread_id": request.thread_id}},
    )
    results = result.get("retrieved", [])
    answer = result.get("answer", "")
    generation = result.get("generation", "extractive-fallback")
    allowed_ids = {item["id"] for item in results}
    model_ids = set(re.findall(r"\[([\w.:-]+)\]", answer))
    citation_ids = sorted(model_ids & allowed_ids) if model_ids else [item["id"] for item in results]
    return {"answer": answer, "generation": generation, "citations": citation_ids, "retrieved": results, "thread_id": request.thread_id}


@app.post("/api/compare-rag")
def compare_rag(request: CompareRequest) -> dict[str, Any]:
    return compare_strategies(engine, request.question, request.top_k)


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse((ROOT / "static" / "new_year.html").read_text(encoding="utf-8"))


@app.get("/rag", response_class=HTMLResponse)
def rag_home() -> HTMLResponse:
    return HTMLResponse((ROOT / "static" / "index.html").read_text(encoding="utf-8"))


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
