from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.evaluation import (
    AggregatedMetric,
    EvaluationReport,
    MetricResult,
    aggregate_evaluations,
    evaluate_summary,
    llm_as_judge,
)
from core.llm_client import LLMResponse


def test_evaluate_summary_without_reference_marks_metrics_unavailable():
    rep = evaluate_summary("Heavy rain preceded the slope failure.")
    assert not rep.reference_used
    assert len(rep.rouge) == 3
    assert all(not m.available and m.value is None for m in rep.rouge)
    assert rep.bertscore is not None and not rep.bertscore.available
    assert not rep.judge_available


def test_evaluate_summary_computes_rouge_when_bertscore_disabled():
    rep = evaluate_summary(
        "Heavy rainfall triggered a landslide behind the retaining wall.",
        reference="Intense rainfall triggered the landslide behind the wall.",
        enable_bertscore=False,
    )
    assert rep.reference_used
    assert all(m.available and 0.0 < (m.value or 0.0) <= 1.0 for m in rep.rouge)
    assert rep.bertscore is not None and not rep.bertscore.available


def test_llm_as_judge_clamps_and_filters_invalid_scores():
    payload = {
        "chronological_accuracy": {"score": 7, "reason": "Ordered well."},
        "detail_and_focus": {"score": 0, "reason": "Too brief."},
        "use_of_evidence": {"score": True, "reason": "Bad bool."},
        "completeness": {"score": 4, "reason": "Good coverage."},
        "clarity": {"score": "bad", "reason": "NaN."},
    }
    client = SimpleNamespace(
        available=True,
        settings=SimpleNamespace(judge_temperature=0.0, judge_model="mock-judge"),
        chat_json=lambda *args, **kwargs: (
            payload,
            LLMResponse(text="{}", model="mock-judge", ok=True),
        ),
    )
    scores, reasons, model = llm_as_judge("summary", "source", client)  # type: ignore[arg-type]
    assert model == "mock-judge"
    assert scores["Chronological accuracy and consistency"] == 5
    assert scores["Level of detail and focus"] == 1
    assert scores["Completeness of events and contributing factors"] == 4
    assert "Use of witness accounts and evidence" not in scores
    assert "Clarity and readability" not in scores
    assert reasons["Chronological accuracy and consistency"] == "Ordered well."

    empty_client = SimpleNamespace(
        available=True,
        settings=SimpleNamespace(judge_temperature=0.0, judge_model="mock-judge"),
        chat_json=lambda *args, **kwargs: (
            {"clarity": {"score": False}},
            LLMResponse(text="{}", model="mock-judge", ok=True),
        ),
    )
    with pytest.raises(RuntimeError, match="no usable scores"):
        llm_as_judge("summary", "source", empty_client)  # type: ignore[arg-type]


def test_aggregate_evaluations_and_formatting():
    r1 = EvaluationReport(
        rouge=[MetricResult("ROUGE-1 F1", 0.40, True, "ok")],
        bertscore=MetricResult("BERTScore F1", None, False, "disabled"),
        judge_scores={"Clarity and readability": 4},
        judge_available=True,
    )
    r2 = EvaluationReport(
        rouge=[MetricResult("ROUGE-1 F1", 0.60, True, "ok")],
        bertscore=MetricResult("BERTScore F1", None, False, "disabled"),
        judge_scores={"Clarity and readability": 5},
        judge_available=True,
    )
    agg = aggregate_evaluations([r1, r2], "RAG")
    assert agg.n_runs == 2
    assert agg.nlp_metrics[0].format_mean_sd() == "0.50 ± 0.14"
    assert AggregatedMetric("BERTScore F1", None, None, 2, False).format_mean_sd() == "—"
    assert agg.judge_available
    clarity = next(m for m in agg.judge_metrics if m.name == "Clarity and readability")
    assert clarity.mean == 4.5


def test_evaluation_to_csv_exports_metrics_and_judge():
    from core.evaluation import evaluation_to_csv

    rep = EvaluationReport(
        rouge=[MetricResult("ROUGE-1 F1", 0.42, True, "ok")],
        bertscore=MetricResult("BERTScore F1", None, False, "disabled"),
        judge_scores={"Clarity and readability": 4},
        judge_rationales={"Clarity and readability": "Clear notes."},
        judge_available=True,
    )
    lines = evaluation_to_csv(rep).strip().splitlines()
    assert lines[0] == "kind,metric,score,available,detail"
    assert any("ROUGE-1 F1,0.4200,yes" in line for line in lines)
    assert any("judge,Clarity and readability,4,yes,Clear notes." in line for line in lines)
