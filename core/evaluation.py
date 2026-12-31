"""Summary evaluation (paper Section 3.1.3).

Three families of metric:

* **ROUGE-1 / ROUGE-2 / ROUGE-L** - lexical overlap against a reference
  summary (Eqs. 1-6 in the paper), via ``rouge_score``.
* **BERTScore** - contextual-embedding semantic similarity (Eqs. 7-9), via
  ``bert_score``. The scoring model is configurable; a distil-sized model is
  the default so the app stays light, which shifts the absolute values
  relative to the paper's defaults and is reported alongside the score.
* **LLM-as-a-judge** - rule-augmented rubric scoring on the paper's five
  dimensions, 1-5 scale, judge temperature 0, reference-free. Requires an LLM
  API; when none is configured the UI says so instead of inventing scores.

Nothing here fabricates a number. Every result carries ``available`` and a
``detail`` string explaining what ran.
"""
from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass, field

from core.llm_client import LLMClient

logger = logging.getLogger(__name__)

JUDGE_DIMENSIONS = [
    ("chronological_accuracy", "Chronological accuracy and consistency"),
    ("detail_and_focus", "Level of detail and focus"),
    ("use_of_evidence", "Use of witness accounts and evidence"),
    ("completeness", "Completeness of events and contributing factors"),
    ("clarity", "Clarity and readability"),
]


@dataclass
class MetricResult:
    name: str
    value: float | None
    available: bool
    detail: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class EvaluationReport:
    rouge: list[MetricResult] = field(default_factory=list)
    bertscore: MetricResult | None = None
    judge_scores: dict[str, int] = field(default_factory=dict)
    judge_rationales: dict[str, str] = field(default_factory=dict)
    judge_available: bool = False
    judge_detail: str = ""
    judge_model: str = ""
    reference_used: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def judge_mean(self) -> float | None:
        if not self.judge_scores:
            return None
        return statistics.mean(self.judge_scores.values())


# --------------------------------------------------------------------------- #
# ROUGE
# --------------------------------------------------------------------------- #
def compute_rouge(generated: str, reference: str) -> list[MetricResult]:
    """ROUGE-1/2/L F1 against a reference summary."""
    try:
        from rouge_score import rouge_scorer
    except Exception as exc:  # noqa: BLE001
        return [
            MetricResult(n, None, False, f"rouge-score not installed ({exc})")
            for n in ("ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1")
        ]

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, generated)
    out: list[MetricResult] = []
    for key, label in (("rouge1", "ROUGE-1 F1"), ("rouge2", "ROUGE-2 F1"), ("rougeL", "ROUGE-L F1")):
        s = scores[key]
        out.append(
            MetricResult(
                label,
                float(s.fmeasure),
                True,
                "Lexical overlap with the reference summary (stemmed).",
                {"precision": float(s.precision), "recall": float(s.recall)},
            )
        )
    return out


# --------------------------------------------------------------------------- #
# BERTScore
# --------------------------------------------------------------------------- #
def compute_bertscore(generated: str, reference: str, model: str) -> MetricResult:
    """BERTScore F1 using contextual embeddings."""
    try:
        from bert_score import score as bert_score_fn
    except Exception as exc:  # noqa: BLE001
        return MetricResult("BERTScore F1", None, False, f"bert-score not installed ({exc})")
    try:
        P, R, F1 = bert_score_fn(
            [generated], [reference], model_type=model, num_layers=None,
            verbose=False, rescale_with_baseline=False, lang="en",
        )
        return MetricResult(
            "BERTScore F1",
            float(F1[0]),
            True,
            f"Scoring model: {model}. Absolute values are model-dependent and are not "
            f"directly comparable to the paper, which used the bert-score default for English.",
            {"precision": float(P[0]), "recall": float(R[0]), "model": model},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("BERTScore failed: %s", exc)
        return MetricResult("BERTScore F1", None, False, f"BERTScore failed: {exc}")


# --------------------------------------------------------------------------- #
# LLM-as-a-judge
# --------------------------------------------------------------------------- #
JUDGE_SYSTEM = (
    "You are an impartial evaluator of forensic landslide investigation summaries. "
    "You judge ONLY against the source document supplied to you. You must not use "
    "outside knowledge, and you must penalise any unsupported or fabricated content. "
    "You return strict JSON."
)

JUDGE_USER_TEMPLATE = """Score the SUMMARY against the SOURCE DOCUMENT on five dimensions.

Scale (apply strictly; do not inflate):
5 = excellent, no defects of this kind
4 = good, one minor defect
3 = adequate, several minor defects or one notable defect
2 = weak, important defects
1 = poor, fails this dimension

Dimensions:
1. chronological_accuracy - events ordered correctly and times consistent with the source.
2. detail_and_focus - technically relevant detail retained, irrelevant content excluded.
3. use_of_evidence - claims attributed to the correct witness; no cross-witness conflation.
4. completeness - precursory signs, triggering conditions and the failure sequence all covered.
5. clarity - clear, readable, well-structured engineering prose.

Return JSON exactly in this shape:
{{"chronological_accuracy": {{"score": 4, "reason": "..."}},
  "detail_and_focus": {{"score": 4, "reason": "..."}},
  "use_of_evidence": {{"score": 4, "reason": "..."}},
  "completeness": {{"score": 4, "reason": "..."}},
  "clarity": {{"score": 5, "reason": "..."}}}}

SOURCE DOCUMENT (witness statements):
{source}

SUMMARY:
{summary}
"""


def llm_as_judge(
    generated: str, source_statements: str, client: LLMClient
) -> tuple[dict[str, int], dict[str, str], str]:
    """Run the rule-augmented LLM judge. Raises if the LLM is unavailable."""
    if not client.available:
        raise RuntimeError("no LLM configured")
    data, resp = client.chat_json(
        JUDGE_SYSTEM,
        JUDGE_USER_TEMPLATE.format(source=source_statements[:40000], summary=generated[:20000]),
        temperature=client.settings.judge_temperature,
        model=client.settings.judge_model,
    )
    if data is None:
        raise RuntimeError(resp.error or "judge returned no JSON")

    scores: dict[str, int] = {}
    reasons: dict[str, str] = {}
    for key, label in JUDGE_DIMENSIONS:
        entry = data.get(key)
        if isinstance(entry, dict):
            raw = entry.get("score")
            reasons[label] = str(entry.get("reason", "")).strip()
        else:
            raw = entry
            reasons[label] = ""
        if isinstance(raw, bool):
            continue
        try:
            num = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        scores[label] = max(1, min(5, int(round(num))))
    if not scores:
        raise RuntimeError("judge response contained no usable scores")
    return scores, reasons, resp.model


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def evaluate_summary(
    generated: str,
    *,
    reference: str | None = None,
    source_statements: str = "",
    client: LLMClient | None = None,
    bertscore_model: str = "distilbert-base-uncased",
    enable_bertscore: bool = True,
) -> EvaluationReport:
    """Run every evaluation that the current environment supports."""
    report = EvaluationReport()

    if reference and reference.strip():
        report.reference_used = True
        report.rouge = compute_rouge(generated, reference)
        if enable_bertscore:
            report.bertscore = compute_bertscore(generated, reference, bertscore_model)
        else:
            report.bertscore = MetricResult(
                "BERTScore F1", None, False, "BERTScore disabled in configuration."
            )
    else:
        msg = (
            "No reference summary supplied. ROUGE and BERTScore are reference-based and "
            "cannot be computed; the LLM judge is reference-free and still applies."
        )
        report.notes.append(msg)
        report.rouge = [
            MetricResult(n, None, False, msg)
            for n in ("ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1")
        ]
        report.bertscore = MetricResult("BERTScore F1", None, False, msg)

    if client is not None and client.available:
        try:
            scores, reasons, model = llm_as_judge(generated, source_statements, client)
            report.judge_scores = scores
            report.judge_rationales = reasons
            report.judge_available = True
            report.judge_model = model
            report.judge_detail = "Rule-augmented LLM-as-a-judge, temperature 0."
        except Exception as exc:  # noqa: BLE001
            report.judge_detail = f"LLM judge did not run: {exc}"
    else:
        report.judge_detail = (
            "LLM-as-a-judge requires an OpenAI-compatible API key. No scores are shown "
            "because none were computed."
        )

    return report


# --------------------------------------------------------------------------- #
# Multi-run stochastic evaluation (paper Section 5.1.3, Tables 2 & 3)
# --------------------------------------------------------------------------- #
@dataclass
class AggregatedMetric:
    name: str
    mean: float | None
    std: float | None
    n_runs: int
    available: bool
    detail: str = ""

    def format_mean_sd(self, decimals: int = 2) -> str:
        if not self.available or self.mean is None:
            return "—"
        sd = 0.0 if self.std is None else self.std
        return f"{self.mean:.{decimals}f} ± {sd:.{decimals}f}"


@dataclass
class MultiRunEvaluationReport:
    n_runs: int
    method_label: str
    nlp_metrics: list[AggregatedMetric] = field(default_factory=list)
    judge_metrics: list[AggregatedMetric] = field(default_factory=list)
    judge_available: bool = False
    judge_detail: str = ""
    runs: list[EvaluationReport] = field(default_factory=list)


def aggregate_evaluations(
    reports: list[EvaluationReport], method_label: str
) -> MultiRunEvaluationReport:
    """Aggregate multiple EvaluationReport runs into mean ± SD (Paper Tables 2–3)."""
    if not reports:
        return MultiRunEvaluationReport(n_runs=0, method_label=method_label)

    def _agg(values: list[float], name: str, detail: str = "") -> AggregatedMetric:
        if not values:
            return AggregatedMetric(name, None, None, len(reports), False, detail)
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        return AggregatedMetric(name, mean, sd, len(values), True, detail)

    nlp: list[AggregatedMetric] = []
    metric_names = [m.name for m in reports[0].rouge] + (
        [reports[0].bertscore.name] if reports[0].bertscore else []
    )
    for mname in metric_names:
        vals: list[float] = []
        detail = ""
        for rep in reports:
            candidates = list(rep.rouge) + ([rep.bertscore] if rep.bertscore else [])
            match = next((m for m in candidates if m.name == mname), None)
            if match and match.available and match.value is not None:
                vals.append(match.value)
                detail = match.detail
        nlp.append(_agg(vals, mname, detail))

    judge_metrics: list[AggregatedMetric] = []
    any_judge = any(r.judge_available for r in reports)
    if any_judge:
        for _, label in JUDGE_DIMENSIONS:
            vals = [float(r.judge_scores[label]) for r in reports if label in r.judge_scores]
            judge_metrics.append(_agg(vals, label, "Rule-augmented LLM-as-a-judge (1–5 scale)."))
    judge_detail = (
        f"Aggregated over {len(reports)} run(s)."
        if any_judge
        else reports[0].judge_detail
    )

    return MultiRunEvaluationReport(
        n_runs=len(reports),
        method_label=method_label,
        nlp_metrics=nlp,
        judge_metrics=judge_metrics,
        judge_available=any_judge,
        judge_detail=judge_detail,
        runs=reports,
    )


def evaluate_multi_run(
    generator_fn,
    *,
    n_runs: int = 5,
    method_label: str = "RAG",
    reference: str | None = None,
    source_statements: str = "",
    client: LLMClient | None = None,
    bertscore_model: str = "distilbert-base-uncased",
    enable_bertscore: bool = True,
    progress=None,
) -> MultiRunEvaluationReport:
    """Generate and evaluate ``n_runs`` summaries, reporting mean ± SD (Paper §5.1.3)."""
    runs: list[EvaluationReport] = []
    effective_runs = max(1, int(n_runs))
    for i in range(effective_runs):
        summary = generator_fn()
        rep = evaluate_summary(
            summary.markdown,
            reference=reference,
            source_statements=source_statements,
            client=client,
            bertscore_model=bertscore_model,
            enable_bertscore=enable_bertscore,
        )
        runs.append(rep)
        if progress is not None:
            progress((i + 1) / effective_runs)
    return aggregate_evaluations(runs, method_label)


def evaluation_to_csv(report: EvaluationReport) -> str:
    """Export evaluation metric scores and judge feedback as a CSV string."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["kind", "metric", "score", "available", "detail"])
    for m in list(report.rouge) + ([report.bertscore] if report.bertscore else []):
        writer.writerow([
            "metric",
            m.name,
            f"{m.value:.4f}" if m.available and m.value is not None else "",
            "yes" if m.available else "no",
            m.detail,
        ])
    for dim, score in report.judge_scores.items():
        writer.writerow([
            "judge",
            dim,
            score,
            "yes",
            report.judge_rationales.get(dim, ""),
        ])
    return buf.getvalue()


def rouge_summary_line(report: EvaluationReport) -> str:
    """Return one short readable line listing available ROUGE scores."""
    parts = [
        f"{m.name.replace(' F1', '')}: {m.value:.3f}"
        for m in report.rouge
        if m.available and m.value is not None
    ]
    if not parts:
        return "No ROUGE scores were computed."
    return " · ".join(parts)
