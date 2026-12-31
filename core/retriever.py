"""Retrieval over witness-statement chunks, plus the benchmark baselines.

Section 3.1.1 (step 3) of the paper retrieves the top-K most similar chunks by
cosine similarity. Section 5.1.2 benchmarks that against BM25 (sparse) and DPR
(dense). All three are implemented here:

* :class:`EmbeddingRetriever` - the proposed method (cosine similarity over the
  configured embedding model).
* :class:`BM25Retriever`      - ``rank_bm25.BM25Okapi``.
* :class:`DPRRetriever`       - Facebook DPR question/context encoders via
  HuggingFace transformers. Requires a one-off model download (~800 MB); the
  class reports cleanly when the models are not present instead of pretending.

Only the verbatim witness statement is embedded, preserving the integrity of
the evidence exactly as the paper requires.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np

from core.embeddings import BaseEmbedder, TfidfEmbedder
from core.semantic_chunker import WitnessChunk
from core.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """A retrieved witness statement with full provenance."""

    rank: int
    score: float
    chunk: WitnessChunk

    @property
    def citation(self) -> str:
        return self.chunk.citation

    def to_row(self) -> dict:
        return {
            "Rank": self.rank,
            "Score": round(self.score, 4),
            "Witness": self.chunk.witness_number,
            "Identity": self.chunk.witness_identity,
            "Page": self.chunk.page_number,
            "Statement": self.chunk.statement,
            "Source": self.chunk.source_document,
        }


# --------------------------------------------------------------------------- #
# Proposed method: embedding + cosine similarity
# --------------------------------------------------------------------------- #
class EmbeddingRetriever:
    name = "Embedding + cosine similarity"

    def __init__(self, chunks: list[WitnessChunk], embedder: BaseEmbedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        statements = [c.statement for c in chunks]

        # The TF-IDF fallback must see the whole corpus before transforming.
        if isinstance(embedder, TfidfEmbedder) and statements:
            embedder.fit(statements)

        self.matrix = embedder.embed(statements)
        dim = self.matrix.shape[1] if self.matrix.size else embedder.info().dimension
        self.store = VectorStore(dim)
        if self.matrix.size:
            self.store.add(self.matrix, [{"chunk_id": c.chunk_id} for c in chunks])

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        if not self.chunks:
            return []
        qv = self.embedder.embed_query(query)
        hits = self.store.search(qv, top_k=top_k)
        return [
            RetrievalResult(rank=i + 1, score=h.score, chunk=self.chunks[h.index])
            for i, h in enumerate(hits)
        ]

    def score_all(self, query: str) -> np.ndarray:
        """Similarity of every chunk to the query (the paper's 'test retriever')."""
        if not self.chunks:
            return np.zeros(0)
        return self.store.score_all(self.embedder.embed_query(query))


# --------------------------------------------------------------------------- #
# Baseline 1: BM25 (sparse, keyword-based)
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenise(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    name = "BM25 (sparse keyword)"

    def __init__(self, chunks: list[WitnessChunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        corpus = [_tokenise(c.statement) for c in chunks] or [[""]]
        self.model = BM25Okapi(corpus)

    def score_all(self, query: str) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0)
        return np.asarray(self.model.get_scores(_tokenise(query)), dtype=np.float32)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        scores = self.score_all(query)
        if scores.size == 0:
            return []
        order = np.argsort(-scores)[: min(top_k, len(scores))]
        return [
            RetrievalResult(rank=i + 1, score=float(scores[j]), chunk=self.chunks[j])
            for i, j in enumerate(order)
        ]


# --------------------------------------------------------------------------- #
# Baseline 2: Dense Passage Retrieval
# --------------------------------------------------------------------------- #
@dataclass
class DPRStatus:
    available: bool
    detail: str


class DPRRetriever:
    name = "DPR (dense passage retrieval)"

    QUESTION_MODEL = "facebook/dpr-question_encoder-single-nq-base"
    CONTEXT_MODEL = "facebook/dpr-ctx_encoder-single-nq-base"

    def __init__(self, chunks: list[WitnessChunk]) -> None:
        import torch
        from transformers import (
            DPRContextEncoder,
            DPRContextEncoderTokenizerFast,
            DPRQuestionEncoder,
            DPRQuestionEncoderTokenizerFast,
        )

        self.chunks = chunks
        self._torch = torch
        self._q_tok = DPRQuestionEncoderTokenizerFast.from_pretrained(self.QUESTION_MODEL)
        self._q_enc = DPRQuestionEncoder.from_pretrained(self.QUESTION_MODEL).eval()
        self._c_tok = DPRContextEncoderTokenizerFast.from_pretrained(self.CONTEXT_MODEL)
        self._c_enc = DPRContextEncoder.from_pretrained(self.CONTEXT_MODEL).eval()
        self.matrix = self._encode_contexts([c.statement for c in chunks])

    def _encode_contexts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        out: list[np.ndarray] = []
        with self._torch.no_grad():
            for i in range(0, len(texts), 16):
                batch = self._c_tok(
                    texts[i : i + 16], padding=True, truncation=True,
                    max_length=256, return_tensors="pt",
                )
                out.append(self._c_enc(**batch).pooler_output.cpu().numpy())
        from core.embeddings import l2_normalise

        return l2_normalise(np.vstack(out).astype(np.float32))

    def score_all(self, query: str) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0)
        from core.embeddings import l2_normalise

        with self._torch.no_grad():
            batch = self._q_tok(query, truncation=True, max_length=256, return_tensors="pt")
            qv = self._q_enc(**batch).pooler_output.cpu().numpy()
        qv = l2_normalise(qv)[0]
        return (self.matrix @ qv).astype(np.float32)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        scores = self.score_all(query)
        if scores.size == 0:
            return []
        order = np.argsort(-scores)[: min(top_k, len(scores))]
        return [
            RetrievalResult(rank=i + 1, score=float(scores[j]), chunk=self.chunks[j])
            for i, j in enumerate(order)
        ]

    @classmethod
    def status(cls) -> DPRStatus:
        """Check whether DPR weights are already cached locally."""
        try:
            from huggingface_hub import try_to_load_from_cache
        except Exception as exc:  # noqa: BLE001
            return DPRStatus(False, f"huggingface_hub unavailable: {exc}")
        for repo in (cls.QUESTION_MODEL, cls.CONTEXT_MODEL):
            cached = any(
                try_to_load_from_cache(repo, fname) not in (None, "_CACHED_NO_EXIST")
                for fname in ("pytorch_model.bin", "model.safetensors")
            )
            if not cached:
                return DPRStatus(
                    False,
                    "DPR weights are not cached. They are ~800 MB and will be "
                    "downloaded from HuggingFace on first use.",
                )
        return DPRStatus(True, "DPR weights are cached locally.")


# --------------------------------------------------------------------------- #
# Benchmark harness (paper Section 5.1.2)
# --------------------------------------------------------------------------- #
@dataclass
class BenchmarkOutcome:
    method: str
    scores: np.ndarray
    top_chunk_ids: list[int]
    note: str = ""
    available: bool = True
    stats: dict = field(default_factory=dict)


def benchmark_retrievers(
    chunks: list[WitnessChunk],
    query: str,
    embedder: BaseEmbedder,
    *,
    top_k: int = 10,
    include_dpr: bool = False,
) -> list[BenchmarkOutcome]:
    """Compare BM25, DPR and the proposed embedding retrieval on one query."""
    outcomes: list[BenchmarkOutcome] = []

    def summarise(scores: np.ndarray) -> dict:
        if scores.size == 0:
            return {}
        return {
            "min": float(scores.min()),
            "max": float(scores.max()),
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "spread": float(scores.max() - scores.min()),
            "zero_fraction": float((scores <= 1e-9).mean()),
        }

    # Proposed method
    emb = EmbeddingRetriever(chunks, embedder)
    emb_scores = emb.score_all(query)
    outcomes.append(
        BenchmarkOutcome(
            method=f"Embedding ({embedder.info().model})",
            scores=emb_scores,
            top_chunk_ids=[r.chunk.chunk_id for r in emb.retrieve(query, top_k)],
            note="Proposed method in the paper (cosine similarity).",
            stats=summarise(emb_scores),
        )
    )

    # BM25
    try:
        bm = BM25Retriever(chunks)
        bm_scores = bm.score_all(query)
        outcomes.append(
            BenchmarkOutcome(
                method="BM25",
                scores=bm_scores,
                top_chunk_ids=[r.chunk.chunk_id for r in bm.retrieve(query, top_k)],
                note="Sparse keyword baseline; scores are not comparable in magnitude to cosine similarity.",
                stats=summarise(bm_scores),
            )
        )
    except Exception as exc:  # noqa: BLE001
        outcomes.append(
            BenchmarkOutcome("BM25", np.zeros(0), [], f"unavailable: {exc}", available=False)
        )

    # DPR
    if include_dpr:
        try:
            dpr = DPRRetriever(chunks)
            dpr_scores = dpr.score_all(query)
            outcomes.append(
                BenchmarkOutcome(
                    method="DPR",
                    scores=dpr_scores,
                    top_chunk_ids=[r.chunk.chunk_id for r in dpr.retrieve(query, top_k)],
                    note="Dense passage retrieval baseline (cosine similarity).",
                    stats=summarise(dpr_scores),
                )
            )
        except Exception as exc:  # noqa: BLE001
            outcomes.append(
                BenchmarkOutcome("DPR", np.zeros(0), [], f"unavailable: {exc}", available=False)
            )
    else:
        outcomes.append(
            BenchmarkOutcome(
                "DPR", np.zeros(0), [],
                DPRRetriever.status().detail + " Enable the DPR checkbox to run it.",
                available=False,
            )
        )

    return outcomes


# --------------------------------------------------------------------------- #
# 2D Embedding Projection (paper Section 5.1.1, Fig. 8)
# --------------------------------------------------------------------------- #
@dataclass
class EmbeddingProjection:
    """2D projection of witness chunk embeddings plus an anchor query point."""

    method: str  # "UMAP" | "PCA"
    x: list[float]
    y: list[float]
    similarities: list[float]
    categories: list[str]
    labels: list[str]
    snippets: list[str]
    anchor_x: float
    anchor_y: float
    anchor_phrase: str
    note: str = ""


def _dominant_category(categories: list[str]) -> str:
    if not categories:
        return "irrelevant / uncategorised"
    if len(categories) > 1:
        return "multiple features"
    return categories[0].replace("_", " ")


def project_embeddings_2d(
    retriever: EmbeddingRetriever,
    anchor_phrase: str = "landslide failure features",
    *,
    n_neighbors: int = 5,
    min_dist: float = 0.2,
) -> EmbeddingProjection:
    """Project chunk embeddings + anchor phrase into 2D (UMAP with PCA fallback)."""
    if not retriever.chunks or retriever.matrix.size == 0:
        raise ValueError("No chunk embeddings available to project.")

    anchor_vec = retriever.embedder.embed_query(anchor_phrase).reshape(1, -1)
    combined = np.vstack([retriever.matrix, anchor_vec]).astype(np.float32)
    sims = retriever.score_all(anchor_phrase)

    method = "PCA"
    note = ""
    n_pts = combined.shape[0]
    if n_pts >= 4:
        try:
            import umap

            nn = max(2, min(int(n_neighbors), n_pts - 1))
            reducer = umap.UMAP(
                n_neighbors=nn,
                min_dist=min_dist,
                metric="cosine",
                random_state=42,
            )
            coords = reducer.fit_transform(combined)
            method = "UMAP"
            note = f"UMAP (n_neighbors={nn}, min_dist={min_dist}, cosine metric; Paper Fig. 8)."
        except Exception as exc:  # noqa: BLE001
            from sklearn.decomposition import PCA

            coords = PCA(n_components=2, random_state=42).fit_transform(combined)
            method = "PCA"
            note = (
                f"PCA 2D fallback (umap-learn unavailable: {exc}). "
                "Install umap-learn for exact Paper Fig. 8 UMAP projection."
            )
    else:
        from sklearn.decomposition import PCA

        coords = PCA(n_components=2, random_state=42).fit_transform(combined)
        note = "PCA 2D projection (too few chunks for UMAP)."

    chunk_coords = coords[:-1]
    anchor_coord = coords[-1]

    return EmbeddingProjection(
        method=method,
        x=[float(v) for v in chunk_coords[:, 0]],
        y=[float(v) for v in chunk_coords[:, 1]],
        similarities=[float(s) for s in sims],
        categories=[_dominant_category(c.categories) for c in retriever.chunks],
        labels=[f"Chunk {c.chunk_id} (W{c.witness_number}, p.{c.page_number})" for c in retriever.chunks],
        snippets=[c.statement[:140] + ("…" if len(c.statement) > 140 else "") for c in retriever.chunks],
        anchor_x=float(anchor_coord[0]),
        anchor_y=float(anchor_coord[1]),
        anchor_phrase=anchor_phrase,
        note=note,
    )


def filter_chunks_by_keyword(chunks: list[WitnessChunk], query: str) -> list[WitnessChunk]:
    """Filter witness chunks by a simple case-insensitive keyword or witness number."""
    needle = (query or "").strip().lower()
    if not needle:
        return list(chunks)
    out: list[WitnessChunk] = []
    for chunk in chunks:
        haystack = " ".join(
            [
                chunk.statement or "",
                chunk.witness_identity or "",
                chunk.source_document or "",
                f"w{chunk.witness_number}",
                f"witness {chunk.witness_number}",
            ]
        ).lower()
        if needle in haystack:
            out.append(chunk)
    return out


def chunk_word_counts(chunks: list[WitnessChunk]) -> dict[str, float]:
    """Return total, min, max, and average word counts across witness statements."""
    if not chunks:
        return {"total_words": 0, "min_words": 0, "max_words": 0, "avg_words": 0.0}
    counts = [len((c.statement or "").split()) for c in chunks]
    return {
        "total_words": sum(counts),
        "min_words": min(counts),
        "max_words": max(counts),
        "avg_words": round(sum(counts) / len(counts), 1),
    }


_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "were", "was", "are",
    "have", "has", "had", "not", "but", "they", "their", "there", "then", "than",
    "into", "about", "after", "before", "when", "where", "which", "while", "also",
    "could", "would", "should", "been", "being", "said", "heard", "saw", "seen",
    "near", "around", "over", "under", "very", "more", "some", "such", "only",
    "each", "other", "both", "through", "during", "until", "against", "between",
})


def top_keywords(chunks: list[WitnessChunk], top_n: int = 8) -> list[tuple[str, int]]:
    """Return the most frequent content words across witness statements."""
    import re
    from collections import Counter

    if top_n <= 0 or not chunks:
        return []
    counts: Counter[str] = Counter()
    for c in chunks:
        for word in re.findall(r"[a-zA-Z]{4,}", (c.statement or "").lower()):
            if word not in _STOPWORDS:
                counts[word] += 1
    return counts.most_common(top_n)


def filter_chunks_by_category(chunks: list[WitnessChunk], category: str) -> list[WitnessChunk]:
    """Keep only witness chunks that carry the given category tag."""
    target = (category or "").strip().lower()
    if not target or target == "all":
        return list(chunks)
    return [c for c in chunks if any(cat.lower() == target for cat in c.categories)]


def retrieval_results_to_csv(results: list[RetrievalResult]) -> str:
    """Export retrieved witness statements as a CSV string."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["rank", "score", "witness", "identity", "page", "source", "statement"])
    for r in results:
        writer.writerow([
            r.rank,
            f"{r.score:.4f}",
            r.chunk.witness_number,
            r.chunk.witness_identity,
            r.chunk.page_number,
            r.chunk.source_document,
            r.chunk.statement,
        ])
    return buf.getvalue()


def filter_results_by_min_score(
    results: list[RetrievalResult], min_score: float = 0.0
) -> list[RetrievalResult]:
    """Keep only retrieved statements with score at or above ``min_score``."""
    return [r for r in results if r.score >= min_score]


def average_retrieval_score(results: list[RetrievalResult]) -> float:
    """Return the mean similarity score for a list of retrieved results."""
    if not results:
        return 0.0
    return round(float(sum(r.score for r in results) / len(results)), 4)


def distinct_witnesses_in_results(results: list[RetrievalResult]) -> int:
    """Count how many different witnesses appear in the retrieved statements."""
    return len({str(r.chunk.witness_number) for r in results})


def benchmark_to_csv(outcomes: list[BenchmarkOutcome]) -> str:
    """Export retrieval benchmark comparison stats as a CSV string."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["method", "available", "min", "max", "mean", "std", "spread", "zero_fraction", "note"])
    for o in outcomes:
        st_d = o.stats or {}
        writer.writerow([
            o.method,
            "yes" if o.available else "no",
            f"{st_d['min']:.4f}" if "min" in st_d else "",
            f"{st_d['max']:.4f}" if "max" in st_d else "",
            f"{st_d['mean']:.4f}" if "mean" in st_d else "",
            f"{st_d['std']:.4f}" if "std" in st_d else "",
            f"{st_d['spread']:.4f}" if "spread" in st_d else "",
            f"{st_d['zero_fraction']:.4f}" if "zero_fraction" in st_d else "",
            o.note,
        ])
    return buf.getvalue()
