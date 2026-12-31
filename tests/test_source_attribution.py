from __future__ import annotations

from core.retriever import RetrievalResult
from core.semantic_chunker import WitnessChunk
from core.source_attribution import (
    is_absence_statement,
    lexical_support,
    strip_unsupported,
    verify_summary,
)
from core.summarizer import GeneratedSummary, SummaryClaim


def _chunk(cid: int, statement: str, tech: str = "") -> RetrievalResult:
    return RetrievalResult(
        rank=cid,
        score=0.9,
        chunk=WitnessChunk(
            chunk_id=cid,
            witness_number=str(cid),
            witness_name=f"Witness {cid}",
            witness_identity="Resident",
            statement=statement,
            technical_observation=tech,
            page_number=cid,
        ),
    )


def test_lexical_support_and_absence_detection():
    score = lexical_support(
        "Muddy water discharged from the retaining wall weepholes [Witness 1, Page 1].",
        ["I saw muddy water pouring from the retaining wall weepholes."],
    )
    assert score > 0.7
    assert is_absence_statement("Information not found in the uploaded documents.")
    assert not is_absence_statement("Cracks widened before midnight.")


def test_verify_summary_classifies_supported_unsupported_and_absence():
    ev = [_chunk(1, "Muddy water gushed from the retaining wall drainage weepholes.")]
    claims = [
        SummaryClaim(
            text="Muddy water gushed from the retaining wall weepholes.",
            section="seepage",
            citations=["[Witness 1, Page 1]"],
            chunk_ids=[1],
        ),
        SummaryClaim(
            text="Steel anchors snapped inside the borehole.",
            section="cracks_and_damage",
            citations=["[Witness 1, Page 1]"],
            chunk_ids=[1],
        ),
        SummaryClaim(
            text="Unattributed claim without citations.",
            section="impact_and_damage",
        ),
        SummaryClaim(
            text="Rainfall duration was not stated in the testimony.",
            section="rainfall",
        ),
    ]
    summary = GeneratedSummary(
        markdown="\n".join(f"- {c.text}" for c in claims),
        claims=claims,
        engine="deterministic",
        model="test",
        query="q",
        evidence=ev,
    )

    report = verify_summary(summary, threshold=0.45)
    assert report.supported == 1
    assert report.unsupported == 2
    assert report.absence_statements == 1
    assert abs(report.support_rate - (1 / 3)) < 1e-9

    annotated = strip_unsupported(summary, report)
    assert annotated.count("Unverified against retrieved evidence") == 2


def test_section_counts_unique_citations_weakest_claims_and_csv():
    from core.source_attribution import lowest_support_claims, verification_to_csv
    from core.summarizer import section_claim_counts, unique_citations

    ev = [_chunk(1, "Heavy rain and muddy seepage were seen on the slope.")]
    claims = [
        SummaryClaim(
            text="Heavy rain hit the slope.",
            section="rainfall",
            citations=["[Witness 1, Page 1]", "[Witness 2, Page 2]"],
            chunk_ids=[1],
        ),
        SummaryClaim(
            text="Muddy seepage appeared near the drain.",
            section="seepage",
            citations=["[Witness 1, Page 1]"],
            chunk_ids=[1],
        ),
        SummaryClaim(
            text="A distant train passed quietly.",
            section="impact_and_damage",
            citations=["[Witness 1, Page 1]"],
            chunk_ids=[1],
        ),
        SummaryClaim(
            text="Not found in the uploaded documents.",
            section="mechanism",
        ),
    ]
    summary = GeneratedSummary(
        markdown="\n".join(f"- {c.text}" for c in claims),
        claims=claims,
        engine="deterministic",
        model="test",
        query="q",
        evidence=ev,
    )
    verify_summary(summary, threshold=0.45)

    assert section_claim_counts(summary) == {
        "rainfall": 1,
        "seepage": 1,
        "impact_and_damage": 1,
        "mechanism": 1,
    }
    assert unique_citations(summary) == ["[Witness 1, Page 1]", "[Witness 2, Page 2]"]

    weakest = lowest_support_claims(summary, limit=2)
    assert len(weakest) == 2
    assert weakest[0].text == "A distant train passed quietly."

    csv_lines = verification_to_csv(summary).strip().splitlines()
    assert csv_lines[0] == "section,supported,support_score,citations,note,claim"
    assert len(csv_lines) == 5


def test_support_labels_section_status_word_count_citations_and_rouge_line():
    from core.evaluation import EvaluationReport, MetricResult, rouge_summary_line
    from core.source_attribution import claims_by_section_status, support_rate_label
    from core.summarizer import (
        format_citations_list,
        sections_with_no_evidence,
        summary_word_count,
    )

    assert support_rate_label(0.95) == "Strong"
    assert support_rate_label(0.80) == "Good"
    assert support_rate_label(0.60) == "Needs review"
    assert support_rate_label(0.20) == "Weak"

    ev = [_chunk(1, "Heavy rain fell near the wall.")]
    claims = [
        SummaryClaim(text="Heavy rain fell near the wall.", section="rainfall", citations=["[Witness 1, Page 1]"], chunk_ids=[1]),
        SummaryClaim(text="A rocket landed nearby.", section="impact_and_damage", citations=["[Witness 1, Page 1]"], chunk_ids=[1]),
        SummaryClaim(text="Not found in the uploaded documents.", section="seepage"),
    ]
    summary = GeneratedSummary(
        markdown="- Heavy rain fell near the wall.\n- A rocket landed nearby.",
        claims=claims, engine="deterministic", model="test", query="q", evidence=ev,
    )
    verify_summary(summary, threshold=0.45)

    assert summary_word_count(summary) == 12
    assert sections_with_no_evidence(summary) == ["seepage"]
    assert format_citations_list(summary) == "- [Witness 1, Page 1]"

    sec = claims_by_section_status(summary)
    assert sec["rainfall"]["supported"] == 1
    assert sec["impact_and_damage"]["flagged"] == 1

    ev_rep = EvaluationReport(rouge=[MetricResult("ROUGE-1 F1", 0.42, True), MetricResult("ROUGE-L F1", 0.31, True)])
    assert "ROUGE-1: 0.420" in rouge_summary_line(ev_rep)
    assert rouge_summary_line(EvaluationReport()) == "No ROUGE scores were computed."
