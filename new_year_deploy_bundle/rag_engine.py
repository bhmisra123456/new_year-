"""Small, explainable document RAG engine with BM25 retrieval and evaluation metrics."""

from __future__ import annotations

import hashlib
import csv
import io
import math
import os
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree


TOKEN_RE = re.compile(r"[\w'-]+", re.UNICODE)
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass
class Settings:
    chunk_size: int = 220  # words
    chunk_overlap: int = 40  # words
    top_k: int = 5
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    min_score: float = 0.0


@dataclass
class Chunk:
    id: str
    document: str
    text: str
    index: int
    word_count: int


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def extract_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    paragraphs: list[str] = []
    for paragraph in root.iter(f"{WORD_NS}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{WORD_NS}t"))
        if text.strip():
            paragraphs.append(text)
    return "\n".join(paragraphs)


def extract_pdf(path: Path) -> str:
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("PDF support needs PyMuPDF. Install it with: pip install pymupdf") from exc
    with fitz.open(path) as document:
        return "\n".join(page.get_text("text") for page in document)


def extract_csv(path: Path) -> str:
    """Convert CSV records into labeled text for chunking and retrieval."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(raw))
    if not reader.fieldnames:
        return raw
    rows = []
    for number, row in enumerate(reader, 1):
        fields = [f"{key}: {value}" for key, value in row.items() if key and value]
        if fields:
            rows.append(f"Row {number}. " + "; ".join(fields))
    return "\n".join(rows)


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return extract_docx(path)
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix == ".csv":
        return extract_csv(path)
    return path.read_text(encoding="utf-8", errors="replace")


def split_into_chunks(text: str, source: str, size: int, overlap: int) -> list[Chunk]:
    words = text.split()
    if not words:
        return []
    result: list[Chunk] = []
    start = 0
    index = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunk_text = " ".join(words[start:end])
        digest = hashlib.sha1(f"{source}\0{index}\0{chunk_text}".encode("utf-8")).hexdigest()[:12]
        result.append(
            Chunk(
                id=f"{Path(source).stem}-{index + 1}-{digest}",
                document=source,
                text=chunk_text,
                index=index,
                word_count=end - start,
            )
        )
        if end == len(words):
            break
        start = end - overlap
        index += 1
    return result


def score_answer(prediction: str, reference: str) -> dict[str, float]:
    """Reference-based text metrics; these do not establish factual faithfulness."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    pred_norm = " ".join(pred_tokens)
    ref_norm = " ".join(ref_tokens)
    common: dict[str, int] = {}
    for token in pred_tokens:
        common[token] = min(common.get(token, 0) + 1, ref_tokens.count(token))
    overlap = sum(common.values())
    precision = overlap / max(1, len(pred_tokens))
    recall = overlap / max(1, len(ref_tokens))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    previous = [0] * (len(ref_tokens) + 1)
    for pred_token in pred_tokens:
        current = [0]
        for index, ref_token in enumerate(ref_tokens, 1):
            current.append(previous[index - 1] + 1 if pred_token == ref_token else max(previous[index], current[-1]))
        previous = current
    rouge_l = previous[-1] / max(1, len(ref_tokens))
    brevity_penalty = min(1.0, math.exp(1 - len(ref_tokens) / max(1, len(pred_tokens))))
    bleu_1 = brevity_penalty * precision
    return {
        "exact_match": float(pred_norm == ref_norm),
        "answer_precision": precision,
        "answer_recall": recall,
        "answer_f1": f1,
        "rouge_l": rouge_l,
        "bleu_1": bleu_1,
    }


class RagEngine:
    SUPPORTED = {".md", ".txt", ".docx", ".pdf", ".csv"}

    def __init__(self, documents_dir: Path, settings: Settings | None = None):
        self.documents_dir = documents_dir
        self.settings = settings or Settings()
        self.chunks: list[Chunk] = []
        self.documents: list[dict[str, Any]] = []
        self._tokens: list[list[str]] = []
        self._lengths: list[int] = []
        self._document_frequency: dict[str, int] = {}
        self._average_length = 0.0
        self.reload()

    def reload(self) -> dict[str, Any]:
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        chunks: list[Chunk] = []
        documents: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for path in sorted(self.documents_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in self.SUPPORTED:
                continue
            relative = path.relative_to(self.documents_dir).as_posix()
            try:
                text = read_document(path)
                document_chunks = split_into_chunks(
                    text, relative, self.settings.chunk_size, self.settings.chunk_overlap
                )
                chunks.extend(document_chunks)
                documents.append(
                    {"name": relative, "chunks": len(document_chunks), "characters": len(text)}
                )
            except Exception as exc:  # surface one bad file without blocking the rest
                errors.append({"name": relative, "error": str(exc)})
        self.chunks = chunks
        self.documents = documents
        self._build_index()
        return {"documents": documents, "chunks": len(chunks), "errors": errors}

    def _build_index(self) -> None:
        self._tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._average_length = sum(self._lengths) / max(1, len(self._lengths))
        frequencies: dict[str, int] = {}
        for tokens in self._tokens:
            for term in set(tokens):
                frequencies[term] = frequencies.get(term, 0) + 1
        self._document_frequency = frequencies

    def update_settings(self, changes: dict[str, Any]) -> Settings:
        values = asdict(self.settings)
        values.update(changes)
        candidate = Settings(**values)
        if not 40 <= candidate.chunk_size <= 2000:
            raise ValueError("chunk_size must be between 40 and 2000 words")
        if not 0 <= candidate.chunk_overlap < candidate.chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
        if not 1 <= candidate.top_k <= 30:
            raise ValueError("top_k must be between 1 and 30")
        if not 0.2 <= candidate.bm25_k1 <= 3.0:
            raise ValueError("bm25_k1 must be between 0.2 and 3.0")
        if not 0 <= candidate.bm25_b <= 1:
            raise ValueError("bm25_b must be between 0 and 1")
        if candidate.min_score < 0:
            raise ValueError("min_score cannot be negative")
        reindex = candidate.chunk_size != self.settings.chunk_size or candidate.chunk_overlap != self.settings.chunk_overlap
        self.settings = candidate
        if reindex:
            self.reload()
        return self.settings

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        query_terms = set(tokenize(query))
        if not query_terms or not self.chunks:
            return []
        limit = top_k or self.settings.top_k
        count = len(self.chunks)
        scored: list[tuple[float, int]] = []
        for index, document_terms in enumerate(self._tokens):
            term_counts: dict[str, int] = {}
            for term in document_terms:
                term_counts[term] = term_counts.get(term, 0) + 1
            score = 0.0
            length = self._lengths[index]
            for term in query_terms:
                frequency = term_counts.get(term, 0)
                if not frequency:
                    continue
                df = self._document_frequency.get(term, 0)
                inverse_frequency = math.log(1 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + self.settings.bm25_k1 * (
                    1 - self.settings.bm25_b + self.settings.bm25_b * length / max(1, self._average_length)
                )
                score += inverse_frequency * frequency * (self.settings.bm25_k1 + 1) / denominator
            if score >= self.settings.min_score and score > 0:
                scored.append((score, index))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {**asdict(self.chunks[index]), "score": round(score, 6)}
            for score, index in scored[:limit]
        ]

    def evaluate(self, dataset: list[dict[str, Any]], top_k: int | None = None) -> dict[str, Any]:
        limit = top_k or self.settings.top_k
        per_query: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        totals = {key: 0.0 for key in ("precision", "recall", "f1", "reciprocal_rank", "average_precision", "ndcg", "hit_rate", "context_precision", "context_recall")}
        micro_tp = micro_fp = micro_fn = 0

        for row in dataset:
            query = str(row.get("query", "")).strip()
            relevant_ids = set(row.get("relevant_chunk_ids", []))
            phrases = [str(value).lower() for value in row.get("relevant_phrases", []) if str(value).strip()]
            if not relevant_ids and phrases:
                relevant_ids = {chunk.id for chunk in self.chunks if any(phrase in chunk.text.lower() for phrase in phrases)}
            if not relevant_ids:
                skipped.append({"query": query, "reason": "No matching relevant chunks; check relevance phrases or chunking."})
                continue

            results = self.search(query, limit)
            retrieved = [item["id"] for item in results]
            hits = [index + 1 for index, chunk_id in enumerate(retrieved) if chunk_id in relevant_ids]
            true_positive = len(hits)
            false_positive = max(0, len(retrieved) - true_positive)
            false_negative = max(0, len(relevant_ids) - true_positive)
            precision = true_positive / max(1, limit)
            recall = true_positive / max(1, len(relevant_ids))
            context_precision = sum(
                sum(1 for chunk_id in retrieved[:rank] if chunk_id in relevant_ids) / rank
                for rank, chunk_id in enumerate(retrieved, 1) if chunk_id in relevant_ids
            ) / max(1, true_positive)
            context_recall = recall
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            reciprocal_rank = 1 / hits[0] if hits else 0.0
            average_precision = sum((rank_index + 1) / rank for rank_index, rank in enumerate(hits)) / min(len(relevant_ids), limit)
            dcg = sum(1 / math.log2(rank + 1) for rank in hits)
            ideal_hits = min(len(relevant_ids), limit)
            ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
            ndcg = dcg / ideal_dcg if ideal_dcg else 0.0
            values = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "reciprocal_rank": reciprocal_rank,
                "average_precision": average_precision,
                "ndcg": ndcg,
                "hit_rate": float(bool(hits)),
                "context_precision": context_precision,
                "context_recall": context_recall,
            }
            for key, value in values.items():
                totals[key] += value
            micro_tp += true_positive
            micro_fp += false_positive
            micro_fn += false_negative
            per_query.append({"query": query, **{key: round(value, 4) for key, value in values.items()}, "retrieved": results, "relevant_count": len(relevant_ids)})

        count = len(per_query)
        macro = {key: round(value / max(1, count), 4) for key, value in totals.items()}
        micro_precision = micro_tp / max(1, micro_tp + micro_fp)
        micro_recall = micro_tp / max(1, micro_tp + micro_fn)
        macro["micro_precision"] = round(micro_precision, 4)
        macro["micro_recall"] = round(micro_recall, 4)
        macro["micro_f1"] = round(2 * micro_precision * micro_recall / max(1e-12, micro_precision + micro_recall), 4)
        answer_rows = []
        for row in dataset:
            if row.get("predicted_answer") is not None and row.get("reference_answer"):
                answer_rows.append(score_answer(str(row["predicted_answer"]), str(row["reference_answer"])))
        if answer_rows:
            for metric in answer_rows[0]:
                macro[metric] = round(sum(row[metric] for row in answer_rows) / len(answer_rows), 4)
        else:
            for metric in ("exact_match", "answer_precision", "answer_recall", "answer_f1", "rouge_l", "bleu_1"):
                macro[metric] = None
        return {"count": count, "top_k": limit, "metrics": macro, "per_query": per_query, "skipped": skipped}


def load_eval_dataset(path: Path) -> list[dict[str, Any]]:
    import json

    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("evaluation dataset must be a JSON array")
    return data


def get_generation_settings() -> tuple[str | None, str, str]:
    return (
        os.getenv("OPENAI_API_KEY"),
        os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )

    4
